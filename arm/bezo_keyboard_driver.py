#!/usr/bin/env python3
"""Move the arm from the keyboard, one small step at a time.

    python arm/bezo_keyboard_driver.py                                  simulator
    python arm/bezo_keyboard_driver.py --port /dev/cu.usbmodemXXXX      USB
    python arm/bezo_keyboard_driver.py --host 100.x.y.z                 via the Pi

Keys (the terminal window must be focused; hold a key to keep moving)
    a / d  or left / right    base left / right
    w / s  or up / down       shoulder up / down
    e / f                     elbow up / down
    i / k                     wrist up / down
    p                         suction on
    o                         release (pump off, vent)
    [ / ]                     smaller / bigger step
    c                         glide to the resting pose
    space                     stop, pump off
    q or Esc                  quit

Up/down/left/right assume each servo turns the same way as on the old arm.
"""

from __future__ import annotations

import argparse
import os
import re
import select
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "control"))

import arm_config as config  # noqa: E402
from arm_link import HEARTBEAT_S, ArmLink, ArmLinkError, command_limits, open_link  # noqa: E402
from pick_and_place import plan_park, run_steps  # noqa: E402
from robot_inverse_kinematics import JOINT_NAMES, forward_kinematics, from_command  # noqa: E402

STEP_SIZES_DEG = (0.5, 1.0, 2.0, 5.0, 10.0)
MOVE_INTERVAL_S = 0.1  # a held key moves at most this often
MOVES = {  # key: (command field, direction)
    "a": ("base", -1), "d": ("base", +1),
    "w": ("shoulder", +1), "s": ("shoulder", -1),
    "e": ("elbow", +1), "f": ("elbow", -1),
    "i": ("wrist", -1), "k": ("wrist", +1),  # a higher wrist value tips the head down
}
ARROWS = {"a": "w", "b": "s", "c": "d", "d": "a"}  # final letter of the arrow-key codes
_ESCAPE = re.compile("\x1b(?:[\\[o][0-9;]*[a-z~])?")


def parse_keys(raw: str) -> list[str]:
    """Split terminal input into keys. Arrows become w/a/s/d, a lone Esc becomes q."""

    keys: list[str] = []
    position = 0
    raw = raw.lower()
    while position < len(raw):
        match = _ESCAPE.match(raw, position)
        if not match:
            keys.append(raw[position])
            position += 1
            continue
        code = match.group()
        if code == "\x1b":
            keys.append("q")
        elif len(code) == 3 and code[-1] in ARROWS:
            keys.append(ARROWS[code[-1]])
        position = match.end()
    return keys


class _Abort(Exception):
    pass


class Jog:
    """Turns key presses into arm commands. Has no terminal code, so it can be tested."""

    def __init__(self, link: ArmLink, simulated: bool, abort_requested=lambda: False):
        self.link = link
        self.simulated = simulated
        self.abort_requested = abort_requested
        self.step_index = 2
        self.refresh()
        self.message = "ready"

    def refresh(self) -> None:
        state = self.link.state()
        self.command, self.pump, self.valve = state.command, state.pump, state.valve

    def status(self) -> str:
        c = self.command
        tcp = forward_kinematics(from_command(c)).tcp
        note = "" if config.CALIBRATED or self.simulated else " (uncalibrated)"
        return (f"base {c.base:5.1f}  shoulder {c.shoulder:6.1f}  elbow {c.elbow:5.1f}  wrist {c.wrist:5.1f} | "
                f"cup {tcp[0]:4.0f} {tcp[1]:4.0f} {tcp[2]:4.0f}{note} | step {STEP_SIZES_DEG[self.step_index]:g} | "
                f"pump {'ON ' if self.pump else 'off'} | {self.message}")

    def handle_key(self, key: str) -> bool:
        """Act on one key. Returns False when the user wants to quit."""

        self.message = ""
        if key == "q":
            return False
        if key == " ":
            self.link.stop()
            self.refresh()
            self.message = "stopped"
        elif key in ("[", "]"):
            change = 1 if key == "]" else -1
            self.step_index = min(len(STEP_SIZES_DEG) - 1, max(0, self.step_index + change))
        elif key in MOVES:
            name, direction = MOVES[key]
            low, high = command_limits()[JOINT_NAMES.index(name)]
            wanted = getattr(self.command, name) + direction * STEP_SIZES_DEG[self.step_index]
            value = min(high, max(low, wanted))
            if value != wanted:
                self.message = f"{name} at its limit"
            command = replace(self.command, **{name: value})
            self.link.move(command)
            self.command = command
        elif key == "p":
            self.link.vacuum(True, False)
            self.pump, self.valve = True, False
        elif key == "o":
            self.link.vacuum(False, True)
            self.link.wait_until(self.link.clock() + config.VENT_S)
            self.link.vacuum(False, False)
            self.pump = self.valve = False
            self.message = "released"
        elif key == "c":
            self.park()
        return True

    def park(self) -> None:
        if not (config.CALIBRATED or self.simulated):
            self.message = "park is off until arm_config.CALIBRATED is True"
            return
        try:
            steps = plan_park(from_command(self.command), speed=0.5)
        except ValueError as error:
            self.message = str(error)
            return

        def check(_step) -> None:
            if self.abort_requested():
                raise _Abort

        try:
            run_steps(steps, self.link, check)  # sends stop if aborted
            self.message = "parked"
            if self.pump or self.valve:  # a park does not change the vacuum
                self.message = "parked, vacuum unchanged"
        except _Abort:
            self.message = "park aborted, pump off"
        finally:
            self.refresh()


def _read_keys(timeout_s: float) -> list[str]:
    """Every key typed since the last call (waits up to timeout_s for the first)."""

    ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
    return parse_keys(os.read(sys.stdin.fileno(), 1024).decode(errors="ignore")) if ready else []


def run_terminal(jog: Jog) -> None:
    import termios
    import tty

    saved = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        jog.abort_requested = lambda: " " in _read_keys(0)
        print(__doc__)
        last_ping = last_move = time.monotonic()
        shown = ""
        running = True
        while running:
            if jog.status() != shown:  # one new line per change, so it never garbles
                shown = jog.status()
                print(shown, flush=True)
            keys = _read_keys(HEARTBEAT_S)
            try:
                if keys:
                    # Act on one key per batch so a held key cannot queue up moves.
                    key = next((k for k in (" ", "q") if k in keys), keys[-1])
                    if key not in MOVES:
                        running = jog.handle_key(key)
                    elif time.monotonic() - last_move >= MOVE_INTERVAL_S:
                        running = jog.handle_key(key)
                        last_move = time.monotonic()
                if time.monotonic() - last_ping >= HEARTBEAT_S:
                    jog.link.ping()
                    last_ping = time.monotonic()
            except ArmLinkError as error:
                jog.message = str(error)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=os.environ.get("ARM_PORT"), help="Arduino serial port")
    parser.add_argument("--host", default=os.environ.get("ARM_HOST"), help="address of the Pi bridge")
    parser.add_argument("--simulate", action="store_true", help="ignore --port/--host and use the simulator")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise SystemExit("run this in a terminal window")
    if args.simulate:
        args.port = args.host = None
    simulated = not (args.port or args.host)
    try:
        link = open_link(args.port, args.host)
    except ArmLinkError as error:
        raise SystemExit(f"Error: {error}") from error
    print("SIMULATOR (no hardware)" if simulated else f"connected to {args.port or args.host}")
    try:
        run_terminal(Jog(link, simulated))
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
