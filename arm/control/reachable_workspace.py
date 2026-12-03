#!/usr/bin/env python3
"""Report how far the cup can reach, and whether the configured spots work."""

from __future__ import annotations

import argparse

import numpy as np

import arm_config as config
from robot_inverse_kinematics import solve_ik, to_command


def is_reachable(x: float, y: float, z: float) -> tuple[bool, str]:
    """(True, "") if the arm can put the cup there, else (False, reason)."""

    try:
        to_command(solve_ik(x, y, z))
    except ValueError as error:  # IKError is a ValueError
        return False, str(error)
    return True, ""


def radius_ranges(z: float, step_mm: float = 1.0) -> list[tuple[float, float]]:
    """Reachable distances from the base axis at height z, straight ahead."""

    ranges: list[tuple[float, float]] = []
    start = previous = None
    for radius in np.arange(config.MIN_REACH_MM, 500.0, step_mm):
        if is_reachable(float(radius), 0.0, z)[0]:
            if start is None:
                start = float(radius)
            previous = float(radius)
        elif start is not None:
            ranges.append((start, previous))
            start = None
    if start is not None:
        ranges.append((start, previous))
    return ranges


def configured_spots() -> dict[str, list[tuple[float, float, float]]]:
    """Every point a pick-and-place visits for the layout in arm_config."""

    px, py, pz = config.PICKUP_MM
    spots = {"pickup": [(px, py, pz - config.GRASP_PRESS_MM), (px, py, config.CARRY_Z_MM)]}
    for name, (x, y, z) in config.BINS_MM.items():
        spots[name] = [(x, y, z), (x, y, config.CARRY_Z_MM)]
    return spots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heights", type=float, nargs="+", default=[0, 50, 100, 150, 200, 220, 250],
                        help="cup heights above the table, mm")
    args = parser.parse_args()

    print("height  reachable distance from base axis (cup pointing down)")
    for z in args.heights:
        found = radius_ranges(z)
        text = ", ".join(f"{a:.0f}-{b:.0f} mm" for a, b in found) or "unreachable"
        print(f"{z:5.0f}   {text}")

    print("\nconfigured spots")
    failed = False
    for name, points in configured_spots().items():
        reasons = [reason for point in points for ok, reason in [is_reachable(*point)] if not ok]
        failed = failed or bool(reasons)
        print(f"  {name:15s} {'ok' if not reasons else 'PROBLEM: ' + '; '.join(reasons)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
