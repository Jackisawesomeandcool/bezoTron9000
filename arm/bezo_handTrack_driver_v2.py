#!/usr/bin/env python3
"""Drive the arm with two hands in front of a webcam (MediaPipe hand tracking).

    python arm/bezo_handTrack_driver_v2.py                                  simulator
    python arm/bezo_handTrack_driver_v2.py --port /dev/cu.usbmodemXXXX      USB
    python arm/bezo_handTrack_driver_v2.py --host 100.x.y.z                 via the Pi

Left half of the picture:  hand position -> base and shoulder, pinch -> elbow
Right half of the picture: hand height -> wrist, pinch -> suction on,
                           open hand wide -> release
Make a fist to pause that hand. r record, c resting pose, q or Esc quit.

Needs one extra package:  python -m pip install mediapipe
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import urllib.request
from dataclasses import astuple, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "control"))

import arm_config as config  # noqa: E402
from arm_link import ArmLink, ArmLinkError, command_limits, open_link  # noqa: E402
from robot_inverse_kinematics import (  # noqa: E402
    JOINT_NAMES, PARK, ArmCommand, forward_kinematics, from_command, to_command,
)

MODEL_PATH = HERE / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
LOG_DIR = HERE / "demonstrations"
STARTUP_COOLDOWN_S = 3.0  # time to get your hands in place before the arm moves

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]
FIST_FINGER_TIPS = [8, 12, 16, 20]
FIST_FINGER_PIPS = [6, 10, 14, 18]
FIST_FINGERS_REQUIRED = 4

SMOOTHING = 0.25
# Pinch distance divided by hand size.
PINCH_CLOSED = 0.15
PINCH_OPEN = 2.0
SUCTION_ON_PINCH = 0.35   # right hand pinched tighter than this -> pump on
SUCTION_OFF_PINCH = 1.2   # opened wider than this -> release

HAND_SPLIT_X = 0.5
ARM_HAND_X_RANGE = (0.05, 0.45)
VERTICAL_RANGE = (0.2, 0.8)
# Values the hands can command: servo degrees, except shoulder elevation.
# They are further limited by the joint limits in arm_config.
HAND_RANGES = {"base": (0, 180), "shoulder": (20, 100), "elbow": (0, 180), "wrist": (0, 180)}
INVERT = {"base": True, "shoulder": True, "elbow": False, "wrist": False}

ARM_COLOR = (0, 255, 0)
SUCTION_COLOR = (0, 200, 255)
PAUSE_COLOR = (0, 0, 255)


def command_range(name: str) -> tuple[float, float]:
    """The overlap of the hand range, the servo range and the joint limits."""

    index = JOINT_NAMES.index(name)
    lows, highs = zip(HAND_RANGES[name], command_limits()[index])
    low, high = max(lows), min(highs)
    if name != "shoulder":
        servo = getattr(config, f"{name.upper()}_SERVO")
        a, b = sorted(servo.to_servo(j) for j in config.JOINT_LIMITS_DEG[name])
        low, high = max(low, a), min(high, b)
    return low, high


def remap(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    value = max(in_min, min(in_max, value))
    return out_min + (value - in_min) / (in_max - in_min) * (out_max - out_min)


def _joint_from_hand(name: str, value: float, in_range: tuple[float, float]) -> float:
    low, high = command_range(name)
    if INVERT[name]:
        low, high = high, low
    return remap(value, *in_range, low, high)


def landmark_dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def pinch_amount(landmarks) -> float:
    hand_size = landmark_dist(landmarks[0], landmarks[9]) or 1e-6
    return landmark_dist(landmarks[4], landmarks[8]) / hand_size


def is_fist(landmarks) -> bool:
    wrist = landmarks[0]
    curled = sum(
        landmark_dist(landmarks[tip], wrist) < landmark_dist(landmarks[pip], wrist)
        for tip, pip in zip(FIST_FINGER_TIPS, FIST_FINGER_PIPS)
    )
    return curled >= FIST_FINGERS_REQUIRED


def arm_hand_targets(landmarks) -> dict[str, float]:
    wrist = landmarks[0]
    return {
        "base": _joint_from_hand("base", wrist.x, ARM_HAND_X_RANGE),
        "shoulder": _joint_from_hand("shoulder", wrist.y, VERTICAL_RANGE),
        "elbow": _joint_from_hand("elbow", pinch_amount(landmarks), (PINCH_CLOSED, PINCH_OPEN)),
    }


def suction_hand_targets(landmarks) -> tuple[dict[str, float], bool | None]:
    """Wrist target, and True (grab), False (release) or None (no change)."""

    pinch = pinch_amount(landmarks)
    wanted = True if pinch < SUCTION_ON_PINCH else False if pinch > SUCTION_OFF_PINCH else None
    return {"wrist": _joint_from_hand("wrist", landmarks[0].y, VERTICAL_RANGE)}, wanted


def _too_low(command: ArmCommand) -> float:
    """How far (mm) the pose is into forbidden space; 0 when it is fine."""

    points = forward_kinematics(from_command(command))
    cup_height = float(points.tcp[2])
    depth = max(0.0, config.FLOOR_Z_MM - cup_height, -float(points.wrist[2]))
    if cup_height < config.MIN_TRAVEL_Z_MM:
        depth = max(depth, config.MIN_REACH_MM - math.hypot(points.tcp[0], points.tcp[1]))
    return depth


class Teleop:
    """Turns hand targets into smooth, speed-limited arm commands. No camera code."""

    def __init__(self, link: ArmLink):
        self.link = link
        state = link.state()  # start from where the arm is, so nothing jumps
        self.command = state.command
        self.pump = state.pump
        self.vent_until: float | None = None
        self.gliding: ArmCommand | None = None
        self.blocked = False

    def glide_to_park(self) -> None:
        self.gliding = to_command(PARK)

    def update(self, targets: dict[str, float], grab: bool | None, dt: float) -> None:
        """Advance one camera frame lasting dt seconds."""

        dt = min(max(dt, 0.0), 0.1)  # a stalled camera must not cause a big step
        if self.gliding:
            targets = dict(zip(JOINT_NAMES, astuple(self.gliding)))
        changes = {}
        for name, target in targets.items():
            current = getattr(self.command, name)
            gain = 1.0 if self.gliding else SMOOTHING
            limit = config.JOINT_MAX_DEG_S[name] * dt
            changes[name] = current + max(-limit, min(limit, gain * (target - current)))
        proposed = replace(self.command, **changes)

        depth = _too_low(proposed)
        self.blocked = depth > 0 and depth > _too_low(self.command)
        if self.blocked:
            proposed = self.command
            self.gliding = None
        self.link.move(proposed)  # also serves as the heartbeat
        self.command = proposed
        if self.gliding and all(abs(a - b) < 0.05 for a, b in zip(astuple(proposed), astuple(self.gliding))):
            self.gliding = None
        self._suction(None if self.gliding else grab)

    def _suction(self, grab: bool | None) -> None:
        now = self.link.clock()
        if grab is True and not self.pump:
            self.link.vacuum(True, False)
            self.pump, self.vent_until = True, None
        elif grab is False and self.pump:
            self.link.vacuum(False, True)
            self.pump, self.vent_until = False, now + config.VENT_S
        if self.vent_until is not None and now >= self.vent_until:
            self.link.vacuum(False, False)
            self.vent_until = None


class Recorder:
    """Writes the commanded values to a CSV file while switched on."""

    def __init__(self, folder: Path = LOG_DIR):
        self.folder = folder
        self._file = None
        self._writer = None

    @property
    def active(self) -> bool:
        return self._file is not None

    def toggle(self) -> None:
        if self.active:
            self.close()
            print("Recording stopped.")
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"demo_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["timestamp", *JOINT_NAMES, "pump"])
        print(f"Recording -> {path}")

    def log(self, command: ArmCommand, pump: bool) -> None:
        if self.active:
            self._writer.writerow([time.time(), *(round(v, 2) for v in astuple(command)), int(pump)])

    def close(self) -> None:
        if self._file:
            self._file.close()
        self._file = self._writer = None


def run_camera(teleop: Teleop, camera_index: int) -> None:
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        raise SystemExit(f"{error.name} is missing: python -m pip install mediapipe opencv-python") from error

    if not MODEL_PATH.exists():
        print(f"Downloading hand landmark model to {MODEL_PATH} ...")
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)

    def draw(frame, landmarks, label, color):
        h, w, _ = frame.shape
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], color, 1)
        for point in points:
            cv2.circle(frame, point, 4, color, -1)
        text(frame, label, (points[0][0] - 20, points[0][1] - 20), color)

    def text(frame, message, position, color):
        cv2.putText(frame, message, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise SystemExit(f"could not open camera {camera_index}")

    recorder = Recorder()
    window = "Hand Tracking Teleop"
    print(__doc__)
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            cv2.namedWindow(window)
            start = previous = time.monotonic()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                now = time.monotonic()
                result = landmarker.detect_for_video(image, int((now - start) * 1000))
                h, w, _ = frame.shape

                targets: dict[str, float] = {}
                grab = None
                for hand in result.hand_landmarks:
                    left = hand[0].x < HAND_SPLIT_X
                    if is_fist(hand):
                        draw(frame, hand, "PAUSED", PAUSE_COLOR)
                    elif left:
                        targets.update(arm_hand_targets(hand))
                        draw(frame, hand, "ARM", ARM_COLOR)
                    else:
                        wrist_target, grab = suction_hand_targets(hand)
                        targets.update(wrist_target)
                        draw(frame, hand, f"WRIST/SUCTION {pinch_amount(hand):.2f}", SUCTION_COLOR)

                countdown = STARTUP_COOLDOWN_S - (now - start)
                if countdown > 0:
                    teleop.link.ping()
                    text(frame, f"STARTING IN {countdown:.1f}s", (w // 2 - 110, h // 2), PAUSE_COLOR)
                else:
                    teleop.update(targets, grab, now - previous)
                    recorder.log(teleop.command, teleop.pump)
                previous = now

                cv2.line(frame, (int(w * HAND_SPLIT_X), 0), (int(w * HAND_SPLIT_X), h), (80, 80, 80), 1)
                values = "  ".join(f"{n}={v:.0f}" for n, v in zip(JOINT_NAMES, astuple(teleop.command)))
                text(frame, f"{values}  pump={'ON' if teleop.pump else 'off'}", (10, h - 15), ARM_COLOR)
                if teleop.blocked:
                    text(frame, "BLOCKED: too close to the table or base", (10, 60), PAUSE_COLOR)
                if recorder.active:
                    text(frame, "REC", (w - 75, 32), PAUSE_COLOR)
                cv2.imshow(window, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("r"):
                    if not recorder.active:
                        teleop.glide_to_park()
                    recorder.toggle()
                if key == ord("c"):
                    teleop.glide_to_park()
    finally:
        recorder.close()
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=os.environ.get("ARM_PORT"), help="Arduino serial port")
    parser.add_argument("--host", default=os.environ.get("ARM_HOST"), help="address of the Pi bridge")
    parser.add_argument("--simulate", action="store_true", help="ignore --port/--host and use the simulator")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if args.simulate:
        args.port = args.host = None
    real = bool(args.port or args.host)
    if real and not config.CALIBRATED:
        parser.error("arm_config.CALIBRATED is False. Calibrate with bezo_keyboard_driver.py first, "
                     "or add --simulate.")
    try:
        link = open_link(args.port, args.host)
    except ArmLinkError as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"connected to {args.port or args.host}" if real else "SIMULATOR (no hardware)")
    try:
        run_camera(Teleop(link), args.camera)
    except KeyboardInterrupt:
        pass
    except ArmLinkError as error:
        print(f"Error: {error}")
    finally:
        try:
            link.stop()
        except ArmLinkError as error:
            print(f"WARNING: could not send stop ({error}).")
        link.close()


if __name__ == "__main__":
    main()
