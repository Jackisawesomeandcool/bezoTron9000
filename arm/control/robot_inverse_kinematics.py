#!/usr/bin/env python3
"""Forward and inverse kinematics for the 4-joint suction arm.

The arm is a turntable (base) carrying a planar chain: shoulder, elbow, wrist.
With the cup held pointing straight down there is exactly one elbow-up solution
for a point, so it is calculated directly with trigonometry (no iteration).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import astuple, dataclass

import numpy as np

import arm_config as config

JOINT_NAMES = ("base", "shoulder", "elbow", "wrist")
TOOL_DOWN_DEG = -90.0
_TOLERANCE_DEG = 1e-6


class IKError(ValueError):
    """The point cannot be reached with the cup pointing down."""


@dataclass(frozen=True)
class JointAngles:
    """Physical joint angles in degrees (see arm_config for the zero positions)."""

    base: float
    shoulder: float
    elbow: float
    wrist: float


@dataclass(frozen=True)
class ArmCommand:
    """What is sent to the Arduino.

    base, elbow, wrist are servo angles (0-180). shoulder is the upper arm's
    elevation in degrees, which the Arduino turns into stepper motion.
    """

    base: float
    shoulder: float
    elbow: float
    wrist: float


@dataclass(frozen=True)
class ArmPoints:
    """Positions in mm of each pivot and of the cup face (tcp)."""

    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    tcp: np.ndarray
    tool_elevation_deg: float


PARK = JointAngles(**config.PARK_JOINTS_DEG)


def limit_violations(angles: JointAngles) -> list[str]:
    """Describe every joint that is outside its configured range."""

    problems = []
    for name, value in zip(JOINT_NAMES, astuple(angles)):
        low, high = config.JOINT_LIMITS_DEG[name]
        if not low - _TOLERANCE_DEG <= value <= high + _TOLERANCE_DEG:
            problems.append(f"{name} {value:.1f} outside {low:.0f}..{high:.0f}")
    return problems


def forward_kinematics(angles: JointAngles) -> ArmPoints:
    """Where every pivot and the cup are for the given joint angles."""

    heading = math.radians(angles.base)
    forward = np.array([math.cos(heading), math.sin(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    def step(length_mm: float, elevation_deg: float) -> np.ndarray:
        e = math.radians(elevation_deg)
        return length_mm * (math.cos(e) * forward + math.sin(e) * up)

    upper = angles.shoulder
    fore = upper + angles.elbow
    tool = fore + angles.wrist
    shoulder = config.SHOULDER_FORWARD_MM * forward + config.SHOULDER_HEIGHT_MM * up
    elbow = shoulder + step(config.UPPER_ARM_MM, upper)
    wrist = elbow + step(config.FOREARM_MM, fore)
    tcp = wrist + step(config.TOOL_LENGTH_MM, tool)
    return ArmPoints(shoulder, elbow, wrist, tcp, tool)


def solve_ik(x: float, y: float, z: float) -> JointAngles:
    """Joint angles that put the cup face at (x, y, z) pointing straight down.

    1. base: the compass direction of the point.
    2. wrist pivot: directly above the target by the tool length.
    3. shoulder and elbow: two-link triangle from the shoulder axis to that pivot.
    4. wrist: whatever tilt is left to make the tool vertical.

    Raises IKError if the point is out of reach or a joint limit is exceeded.
    """

    if not all(math.isfinite(v) for v in (x, y, z)):
        raise IKError("target must be three finite numbers")
    where = f"({x:.0f}, {y:.0f}, {z:.0f})"
    radius = math.hypot(x, y)
    if radius < config.MIN_REACH_MM - 1e-6:
        raise IKError(f"{where} is {radius:.0f} mm from the base axis; minimum is {config.MIN_REACH_MM:.0f}")

    base = math.degrees(math.atan2(y, x))
    out = radius - config.SHOULDER_FORWARD_MM
    rise = z + config.TOOL_LENGTH_MM - config.SHOULDER_HEIGHT_MM
    l1, l2 = config.UPPER_ARM_MM, config.FOREARM_MM
    cos_elbow = (out * out + rise * rise - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if not -1.0 - 1e-9 <= cos_elbow <= 1.0 + 1e-9:
        raise IKError(f"{where} is out of reach")

    elbow = -math.acos(max(-1.0, min(1.0, cos_elbow)))  # negative = elbow up
    shoulder = math.atan2(rise, out) - math.atan2(l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
    angles = JointAngles(
        base=base,
        shoulder=math.degrees(shoulder),
        elbow=math.degrees(elbow),
        wrist=TOOL_DOWN_DEG - math.degrees(shoulder + elbow),
    )
    problems = limit_violations(angles)
    if problems:
        raise IKError(f"{where} needs " + "; ".join(problems))
    return angles


def to_command(angles: JointAngles) -> ArmCommand:
    """Convert joint angles to the values the Arduino expects, checking limits."""

    problems = limit_violations(angles)
    servos = {
        "base": config.BASE_SERVO,
        "elbow": config.ELBOW_SERVO,
        "wrist": config.WRIST_SERVO,
    }
    values = {"shoulder": angles.shoulder}
    for name, servo in servos.items():
        value = servo.to_servo(getattr(angles, name))
        if not servo.servo_min - _TOLERANCE_DEG <= value <= servo.servo_max + _TOLERANCE_DEG:
            problems.append(f"{name} servo {value:.1f} outside {servo.servo_min:.0f}..{servo.servo_max:.0f}")
        values[name] = min(servo.servo_max, max(servo.servo_min, value))
    if problems:
        raise ValueError("; ".join(problems))
    return ArmCommand(**values)


def from_command(command: ArmCommand) -> JointAngles:
    """Inverse of to_command: used to read the arm's reported position."""

    return JointAngles(
        base=config.BASE_SERVO.to_joint(command.base),
        shoulder=command.shoulder,
        elbow=config.ELBOW_SERVO.to_joint(command.elbow),
        wrist=config.WRIST_SERVO.to_joint(command.wrist),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve one cup-down target. Sends nothing.")
    parser.add_argument("x", type=float, help="mm forward of the base axis")
    parser.add_argument("y", type=float, help="mm left of the base axis")
    parser.add_argument("z", type=float, help="mm above the table")
    args = parser.parse_args()
    try:
        angles = solve_ik(args.x, args.y, args.z)
        command = to_command(angles)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print("joints  " + "  ".join(f"{n}={getattr(angles, n):.1f}" for n in JOINT_NAMES))
    print("command " + "  ".join(f"{n}={getattr(command, n):.1f}" for n in JOINT_NAMES))
    print("check   cup at " + np.array2string(forward_kinematics(angles).tcp, precision=1, suppress_small=True))


if __name__ == "__main__":
    main()
