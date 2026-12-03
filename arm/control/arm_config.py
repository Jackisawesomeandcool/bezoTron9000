"""Every number that describes this particular arm. Edit this file, not the others.

Coordinates (used everywhere in arm/control):
    origin  on the table, directly under the base rotation axis
    x       forward, y left, z up, millimetres

Joint angles (degrees):
    base      0 = facing forward, positive turns left (toward +y)
    shoulder  upper arm above horizontal (90 = straight up)
    elbow     forearm relative to the upper arm (0 = in line, -90 = bent down square)
    wrist     suction head relative to the forearm (0 = in line, -90 = square down)
"""

from __future__ import annotations

from dataclasses import dataclass

# Set to True only after the servo calibration points below have been measured on
# the built arm. Until then pick_and_place.py refuses to move real hardware.
CALIBRATED = False

# --- Geometry (measured from the STL files in desk_arm_stl) ------------------
SHOULDER_FORWARD_MM = 9.5   # shoulder axis sits this far in front of the base axis
SHOULDER_HEIGHT_MM = 138.0  # shoulder axis above the table (feet + disc + pedestal + turret)
UPPER_ARM_MM = 200.0        # shoulder axis to elbow axis
FOREARM_MM = 140.0          # elbow axis to wrist axis
# Wrist axis to the face of the suction cup. Assumes a 25 mm cup: MEASURE this.
TOOL_LENGTH_MM = 120.8

# --- Joint limits (degrees) ---------------------------------------------------
# Shoulder range comes from the CAD clearance check. Elbow and wrist ranges are
# not checked against the printed parts: tighten them if anything touches.
JOINT_LIMITS_DEG = {
    "base": (-90.0, 90.0),
    "shoulder": (-10.0, 160.0),
    "elbow": (-150.0, -5.0),
    "wrist": (-135.0, 45.0),
}


@dataclass(frozen=True)
class ServoCalibration:
    """Straight-line map between a servo command and a joint angle.

    ``point_a`` and ``point_b`` are two measured (servo_deg, joint_deg) pairs.
    Two points fix the zero offset, the direction and the scale together.
    """

    point_a: tuple[float, float]
    point_b: tuple[float, float]
    servo_min: float = 0.0
    servo_max: float = 180.0

    def to_servo(self, joint_deg: float) -> float:
        (s0, j0), (s1, j1) = self.point_a, self.point_b
        return s0 + (joint_deg - j0) * (s1 - s0) / (j1 - j0)

    def to_joint(self, servo_deg: float) -> float:
        (s0, j0), (s1, j1) = self.point_a, self.point_b
        return j0 + (servo_deg - s0) * (j1 - j0) / (s1 - s0)


# PLACEHOLDERS. Replace both points of each with measured values (arm/README.md).
# The directions follow the old arm's keyboard driver notes: a higher value turns
# the base right, raises the elbow and tips the wrist down.
BASE_SERVO = ServoCalibration((90.0, 0.0), (180.0, -90.0))    # MG996R, 180 degree
ELBOW_SERVO = ServoCalibration((90.0, -90.0), (180.0, 0.0))   # MG996R
WRIST_SERVO = ServoCalibration((90.0, -45.0), (180.0, -135.0))  # MG90S
# The shoulder (stepper) is commanded directly in degrees of elevation. Homing,
# steps per degree and the AS5600 reading belong in the Arduino sketch.

# --- Resting pose: cup pointing down, well above the table -------------------
PARK_JOINTS_DEG = {"base": 0.0, "shoulder": 90.0, "elbow": -90.0, "wrist": -90.0}

# --- Work area ----------------------------------------------------------------
MIN_REACH_MM = 130.0   # cup never goes closer than this to the base axis
CARRY_Z_MM = 220.0     # cup height while travelling (bins are 130 mm tall)
MIN_TRAVEL_Z_MM = 150.0  # a pick may only start with the cup at least this high
FLOOR_Z_MM = -5.0      # cup is never commanded below this

# PLACEHOLDERS (x, y, z). Measure your layout and replace these.
PICKUP_MM = (213.0, -86.0, 0.0)  # centre of the sheet on the table
GRASP_PRESS_MM = 3.0             # push this far below the sheet to squash the cup
BINS_MM = {                      # where the cup releases the sheet
    "cs_bin": (22.0, 249.0, 200.0),
    "non_cs_bin": (210.0, 136.0, 200.0),
    "non_resume_bin": (22.0, -249.0, 200.0),
}

# --- Motion (peak speeds; start slow) -----------------------------------------
JOINT_MAX_DEG_S = {"base": 30.0, "shoulder": 20.0, "elbow": 40.0, "wrist": 60.0}
LINE_MAX_MM_S = 60.0   # straight up/down moves
CARRY_MAX_MM_S = 100.0  # travelling between pickup and bins
COMMAND_RATE_HZ = 20.0

# --- Suction timing (starting guesses, tune on the real pump) -----------------
GRAB_WAIT_S = 0.8      # pump on before lifting
VENT_S = 0.3           # vent valve open to release the sheet
SETTLE_S = 0.3         # pause after venting before moving away

# --- Connection ---------------------------------------------------------------
SERIAL_BAUD = 115200
UDP_PORT = 5005
