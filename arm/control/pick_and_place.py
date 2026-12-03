#!/usr/bin/env python3
"""Plan a suction pick-and-place, preview it, and optionally run it on the arm.

Without --send nothing leaves the computer: the plan runs against a simulator.

    python arm/control/pick_and_place.py --bin cs_bin
    python arm/control/pick_and_place.py --bin cs_bin --send --port /dev/cu.usbmodemXXXX
    python arm/control/pick_and_place.py --goto 213 -86 150 --send --host 100.x.y.z
    python arm/control/pick_and_place.py --park
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import astuple, dataclass
from typing import Callable, Sequence

import arm_config as config
from arm_link import ArmLink, ArmLinkError, open_link
from robot_inverse_kinematics import (
    JOINT_NAMES, PARK, IKError, JointAngles, forward_kinematics, limit_violations,
    solve_ik, to_command,
)

Point = tuple[float, float, float]
# Peak speed of a minimum-jerk move is 1.875 times its average speed.
PEAK_FACTOR = 1.875


@dataclass(frozen=True)
class Step:
    """Send one command (a pose or a vacuum setting), then wait ``duration_s``."""

    phase: str
    duration_s: float
    angles: JointAngles | None = None
    vacuum: tuple[bool, bool] | None = None  # (pump, valve)


def minimum_jerk(fraction: float) -> float:
    """0 -> 1 with zero speed and acceleration at both ends."""

    return fraction**3 * (10.0 - 15.0 * fraction + 6.0 * fraction**2)


def _timed_path(phase: str, pose_at: Callable[[float], JointAngles], duration_s: float,
                speed: float) -> list[Step]:
    """Sample pose_at(0..1) at the command rate, slowing down until no joint is too fast."""

    dt = 1.0 / config.COMMAND_RATE_HZ
    count = max(1, math.ceil(duration_s / dt))
    for _ in range(8):
        poses = [pose_at(minimum_jerk(i / count)) for i in range(count + 1)]
        worst = max(
            abs(getattr(b, n) - getattr(a, n)) / (config.JOINT_MAX_DEG_S[n] * speed * dt)
            for a, b in zip(poses, poses[1:]) for n in JOINT_NAMES
        )
        if worst <= 1.02:
            return [Step(phase, dt, angles=pose) for pose in poses[1:]]
        count = math.ceil(count * worst)
    raise IKError(f"{phase}: a joint would have to jump; choose a different point")


def plan_joint_move(phase: str, start: JointAngles, goal: JointAngles, speed: float = 1.0) -> list[Step]:
    """All joints move together from start to goal. The cup's path is curved."""

    if start == goal:
        return []
    duration = max(
        PEAK_FACTOR * abs(getattr(goal, n) - getattr(start, n)) / (config.JOINT_MAX_DEG_S[n] * speed)
        for n in JOINT_NAMES
    )

    def pose(f: float) -> JointAngles:
        return JointAngles(*(a + (b - a) * f for a, b in zip(astuple(start), astuple(goal))))

    return _timed_path(phase, pose, duration, speed)


def plan_vertical(phase: str, start: Point, end_z: float, speed: float = 1.0) -> list[Step]:
    """Cup moves straight up or down above (start x, start y)."""

    x, y, z = start
    if z == end_z:
        return []
    duration = PEAK_FACTOR * abs(end_z - z) / (config.LINE_MAX_MM_S * speed)
    return _timed_path(phase, lambda f: solve_ik(x, y, z + (end_z - z) * f), duration, speed)


def plan_carry(phase: str, start: Point, end: Point, speed: float = 1.0) -> list[Step]:
    """Swing around the base: distance, direction and height change evenly.

    Unlike a straight line, this never cuts in close to the base between two
    points on opposite sides.
    """

    r0, a0 = math.hypot(start[0], start[1]), math.atan2(start[1], start[0])
    r1, a1 = math.hypot(end[0], end[1]), math.atan2(end[1], end[0])
    length = math.hypot(math.hypot(r1 - r0, (a1 - a0) * (r0 + r1) / 2), end[2] - start[2])
    if length < 1e-9:
        return []
    duration = PEAK_FACTOR * length / (config.CARRY_MAX_MM_S * speed)

    def pose(f: float) -> JointAngles:
        r, a = r0 + (r1 - r0) * f, a0 + (a1 - a0) * f
        return solve_ik(r * math.cos(a), r * math.sin(a), start[2] + (end[2] - start[2]) * f)

    return _timed_path(phase, pose, duration, speed)


def check_clearance(steps: Sequence[Step]) -> None:
    """Refuse a plan that leaves the joint limits or comes too near the table or base."""

    for step in steps:
        if step.angles is None:
            continue
        problems = limit_violations(step.angles)
        points = forward_kinematics(step.angles)
        radius = math.hypot(points.tcp[0], points.tcp[1])
        if points.tcp[2] < config.FLOOR_Z_MM - 0.5:
            problems.append(f"cup at height {points.tcp[2]:.0f} mm is below the table")
        if radius < config.MIN_REACH_MM - 1.0:
            problems.append(f"cup only {radius:.0f} mm from the base axis")
        if problems:
            raise IKError(f"{step.phase}: " + "; ".join(problems))


def _raise_first(start: JointAngles, speed: float) -> list[Step]:
    """Steps that lift a low cup to travel height; none if it is already there.

    Lifting straight up is only planned when the cup is pointing down. From any
    other low pose the safe direction is unknown, so the user must jog.
    """

    points = forward_kinematics(start)
    x, y, z = (float(v) for v in points.tcp)
    if z >= config.MIN_TRAVEL_Z_MM - 0.5:
        return []
    if abs(points.tool_elevation_deg + 90.0) > 1.0:
        raise IKError(
            f"the cup is only {z:.0f} mm high and not pointing down; jog it above "
            f"{config.MIN_TRAVEL_Z_MM:.0f} mm first (python arm/bezo_keyboard_driver.py)"
        )
    return plan_vertical("RAISE", (x, y, z), config.MIN_TRAVEL_Z_MM, speed)


def _travel(phase: str, start: JointAngles, goal: JointAngles, speed: float) -> list[Step]:
    """A joint move between two high poses, refused if it would dip on the way."""

    steps = plan_joint_move(phase, start, goal, speed)
    if any(forward_kinematics(s.angles).tcp[2] < config.MIN_TRAVEL_Z_MM - 1.0 for s in steps):
        raise IKError(f"{phase} would dip below {config.MIN_TRAVEL_Z_MM:.0f} mm; park the arm first")
    return steps


def _end_pose(steps: Sequence[Step], fallback: JointAngles) -> JointAngles:
    return next((s.angles for s in reversed(steps) if s.angles is not None), fallback)


def plan_goto(target: Point, start: JointAngles, speed: float = 1.0) -> list[Step]:
    """Travel to above the target, then move straight down to it (cup down)."""

    x, y, z = target
    hover = max(z, config.MIN_TRAVEL_Z_MM)
    steps = _raise_first(start, speed)
    steps += _travel("GOTO", _end_pose(steps, start), solve_ik(x, y, hover), speed)
    steps += plan_vertical("LOWER", (x, y, hover), z, speed)
    check_clearance(steps)
    return steps


def plan_park(start: JointAngles, speed: float = 1.0) -> list[Step]:
    steps = _raise_first(start, speed)
    steps += _travel("PARK", _end_pose(steps, start), PARK, speed)
    check_clearance(steps)
    return steps


def plan_pick_and_place(pick: Point, place: Point, start: JointAngles, speed: float = 1.0) -> list[Step]:
    """Full cycle: approach, grab, carry, release, return to park.

    pick  is the top of the sheet; the cup is pushed GRASP_PRESS_MM below it.
    place is where the sheet is released (above a bin).
    """

    if not 0.05 <= speed <= 1.0:
        raise ValueError("speed must be between 0.05 and 1.0")
    carry = config.CARRY_Z_MM
    if place[2] > carry or pick[2] >= carry:
        raise ValueError(f"pick and place heights must be below the carry height ({carry:.0f} mm)")
    grab = (pick[0], pick[1], pick[2] - config.GRASP_PRESS_MM)
    above_pick = (pick[0], pick[1], carry)
    above_place = (place[0], place[1], carry)

    steps = [Step("START", 0.0, vacuum=(False, False))]
    steps += _raise_first(start, speed)
    steps += _travel("APPROACH", _end_pose(steps, start), solve_ik(*above_pick), speed)
    steps += plan_vertical("DESCEND", above_pick, grab[2], speed)
    steps.append(Step("SUCTION_ON", config.GRAB_WAIT_S, vacuum=(True, False)))
    steps += plan_vertical("LIFT", grab, carry, speed)
    steps += plan_carry("CARRY", above_pick, above_place, speed)
    steps += plan_vertical("LOWER", above_place, place[2], speed)
    steps.append(Step("VENT", config.VENT_S, vacuum=(False, True)))
    steps.append(Step("RELEASED", config.SETTLE_S, vacuum=(False, False)))
    steps += plan_vertical("RETREAT", place, carry, speed)
    steps += _travel("RETURN", _end_pose(steps, start), PARK, speed)
    check_clearance(steps)
    return steps


def run_steps(steps: Sequence[Step], link: ArmLink, on_step: Callable[[Step], None] | None = None) -> None:
    """Send each step and keep time. On any error or Ctrl+C, stop the arm.

    If the link is slow the motion runs late rather than skipping ahead.
    """

    try:
        # Convert everything first: a bad pose is reported before anything moves.
        commands = [None if s.angles is None else to_command(s.angles) for s in steps]
        due = link.clock()
        for step, command in zip(steps, commands):
            if command is not None:
                link.move(command)
            if step.vacuum is not None:
                link.vacuum(*step.vacuum)
            if on_step:
                on_step(step)
            due = max(due + step.duration_s, link.clock())
            link.wait_until(due)
    except BaseException:
        try:
            link.stop()
        except ArmLinkError as error:
            print(f"WARNING: could not send stop ({error}). Cut the power if the arm is still moving.")
        raise


def describe(steps: Sequence[Step]) -> str:
    """One line per phase: duration, and where the cup ends up."""

    rows: list[list] = []
    for step in steps:
        if not rows or rows[-1][0] != step.phase:
            rows.append([step.phase, 0.0, None])
        rows[-1][1] += step.duration_s
        rows[-1][2] = step
    lines = []
    for phase, seconds, last in rows:
        if last.angles is None:
            detail = f"pump {'on' if last.vacuum[0] else 'off'}, valve {'open' if last.vacuum[1] else 'closed'}"
        else:
            tcp = forward_kinematics(last.angles).tcp
            c = to_command(last.angles)
            detail = (f"cup ({tcp[0]:4.0f},{tcp[1]:5.0f},{tcp[2]:4.0f})  "
                      f"base {c.base:5.1f}  shoulder {c.shoulder:5.1f}  elbow {c.elbow:5.1f}  wrist {c.wrist:5.1f}")
        lines.append(f"{phase:11s}{seconds:5.1f} s  {detail}")
    lines.append(f"{'total':11s}{sum(s.duration_s for s in steps):5.1f} s")
    return "\n".join(lines)


def _point(values: Sequence[float], default_z: float | None = None) -> Point:
    if len(values) == 2 and default_z is not None:
        return (values[0], values[1], default_z)
    if len(values) != 3:
        raise ValueError("a point needs X Y Z" if default_z is None else "a point needs X Y [Z]")
    return (values[0], values[1], values[2])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--bin", choices=sorted(config.BINS_MM), help="pick a sheet and drop it in this bin")
    task.add_argument("--place", type=float, nargs=3, metavar=("X", "Y", "Z"), help="pick and release here")
    task.add_argument("--goto", type=float, nargs=3, metavar=("X", "Y", "Z"), help="only move the cup there")
    task.add_argument("--park", action="store_true", help="only return to the resting pose")
    parser.add_argument("--pick", type=float, nargs="+", metavar="MM",
                        help="X Y [Z] of the sheet (default: PICKUP_MM in arm_config)")
    parser.add_argument("--speed", type=float, default=1.0, help="0.05-1.0, fraction of the configured speeds")
    parser.add_argument("--send", action="store_true", help="move the real arm")
    parser.add_argument("--port", default=os.environ.get("ARM_PORT"), help="Arduino serial port")
    parser.add_argument("--host", default=os.environ.get("ARM_HOST"), help="address of the Pi bridge")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 0.05 <= args.speed <= 1.0:
        parser.error("--speed must be between 0.05 and 1.0")
    if args.send and not (args.port or args.host):
        parser.error("--send needs --port or --host")
    if args.send and not config.CALIBRATED:
        parser.error("arm_config.CALIBRATED is False. Calibrate the servos first (arm/README.md); "
                     "the jog tool works meanwhile.")

    link = None
    try:
        # A dry run ignores --port/--host entirely and talks to the simulator.
        link = open_link(args.port, args.host) if args.send else open_link()
        start = link.joints()
        if args.park:
            steps = plan_park(start, args.speed)
        elif args.goto:
            steps = plan_goto(_point(args.goto), start, args.speed)
        else:
            pick = _point(args.pick, config.PICKUP_MM[2]) if args.pick else config.PICKUP_MM
            place = config.BINS_MM[args.bin] if args.bin else _point(args.place)
            steps = plan_pick_and_place(pick, place, start, args.speed)
        if not steps:
            print("Already there.")
            return
        print(describe(steps))
        if not args.send:
            run_steps_without_waiting(steps, link)
            print("\nDry run only: nothing was sent to hardware. Add --send with --port or --host.")
            return
        shown = [""]

        def progress(step: Step) -> None:
            if step.phase != shown[0]:
                shown[0] = step.phase
                print("->", step.phase, flush=True)

        run_steps(steps, link, progress)
        print("Done.")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Pump and valve are off.")
    except (ValueError, ArmLinkError) as error:  # IKError is a ValueError
        raise SystemExit(f"Error: {error}") from error
    finally:
        if link is not None:
            link.close()


def run_steps_without_waiting(steps: Sequence[Step], link: ArmLink) -> None:
    """Dry run: push every command through the simulator on a pretend clock."""

    now = [0.0]
    link.clock = lambda: now[0]
    link.sleep = lambda seconds: now.__setitem__(0, now[0] + seconds)
    run_steps(steps, link)


if __name__ == "__main__":
    main()
