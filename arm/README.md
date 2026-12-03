# arm/: movement code

Python that plans moves for the 4-joint suction arm and sends them to the Arduino.
**The Arduino sketch is not written yet**, so everything below runs against a
built-in simulator until it is.

| Joint | Hardware | What Python sends |
|---|---|---|
| base | MG996R, 180 degree | servo degrees |
| shoulder | NEMA 17 + TMC2209, 16:1 printed actuator, AS5600 | upper-arm elevation in degrees |
| elbow | MG996R | servo degrees |
| wrist | MG90S | servo degrees |
| suction | 6 V pump + vent valve, one MOSFET each | pump 0/1, valve 0/1 |

## Setup

    source .venv/bin/activate
    python -m pip install -r requirements.txt

Run all commands from the repository folder.

## Try it without hardware

    python arm/control/pick_and_place.py --bin cs_bin     # plan and print one cycle
    python arm/control/reachable_workspace.py             # reach table, checks the layout
    python arm/control/robot_inverse_kinematics.py 213 -86 0
    python arm/bezo_keyboard_driver.py                    # jog the simulator
    python -m unittest discover -s arm/tests -v           # tests

## Coordinates

Origin on the table directly under the base axis. x forward, y left, z up, in mm.
"Forward" is the side the shoulder axis sits toward (9.5 mm in front of the base axis).

| Joint angle | 0 means | Positive means | Limits |
|---|---|---|---|
| base | facing forward | turning left | -90 to 90 |
| shoulder | upper arm level | raising (90 = straight up) | -10 to 160 |
| elbow | forearm in line with upper arm | bending up (working poses are negative) | -150 to -5 |
| wrist | head in line with forearm | tipping up | -135 to 45 |

## Files and methods

### `control/arm_config.py`
All numbers for this build: link lengths, joint limits, servo calibration, resting
pose, pickup and bin positions, speeds, suction timing. `ServoCalibration` holds two
measured (servo, joint) pairs; `to_servo` and `to_joint` convert along the line
through them.

### `control/robot_inverse_kinematics.py`
| Method | What it does |
|---|---|
| `forward_kinematics(angles)` | joint angles to shoulder, elbow, wrist and cup positions |
| `solve_ik(x, y, z)` | joint angles that put the cup there, pointing straight down; raises `IKError` |
| `to_command(angles)` / `from_command(cmd)` | joint angles to and from the values sent to the Arduino |
| `limit_violations(angles)` | lists joints outside their limits |

How `solve_ik` works:
1. base = `atan2(y, x)`.
2. The wrist axis must be one tool length straight above the target.
3. In the vertical plane, with `out = distance - 9.5` and `rise = z + tool - 138`:
   `cos(elbow) = (out² + rise² - 200² - 140²) / (2·200·140)`, taking the negative
   (elbow-up) angle; then
   `shoulder = atan2(rise, out) - atan2(140·sin(elbow), 200 + 140·cos(elbow))`.
4. wrist = `-90 - shoulder - elbow`, which keeps the cup vertical.

### `control/arm_link.py`
| Item | What it does |
|---|---|
| `open_link(port, host)` | USB serial, UDP to the Pi, or the simulator if neither; pings once |
| `ArmLink.ping / state / joints` | check the connection, read the position |
| `ArmLink.move(cmd) / vacuum(pump, valve) / stop()` | the three actions |
| `ArmLink.wait_until(t)` | waits while pinging every 0.25 s |
| `SerialTransport`, `UdpTransport`, `SimTransport` | the three ways to carry a line |
| `SimulatedArm` | follows the protocol in software; use it as the sketch's reference |

Each command waits for a reply and is resent up to 4 times (0.25 s each). Commands
are absolute targets, so a repeat is harmless.

### `control/pick_and_place.py`
| Method | What it does |
|---|---|
| `plan_pick_and_place(pick, place, start)` | the full list of timed steps |
| `plan_goto(target, start)` / `plan_park(start)` | single moves |
| `plan_joint_move` | all joints together (cup path is curved) |
| `plan_vertical` | cup straight up or down |
| `plan_carry` | swing around the base: distance, direction and height change evenly |
| `check_clearance` | refuses poses below the table, too near the base or past a limit |
| `run_steps(steps, link)` | sends steps on time; sends stop on any error or Ctrl+C |
| `describe(steps)` | the printed summary |

Cycle: START (vacuum off), APPROACH, DESCEND, SUCTION_ON (0.8 s), LIFT, CARRY (at
220 mm), LOWER, VENT (0.3 s), RELEASED, RETREAT, RETURN. A RAISE step is added first
if the cup starts low and is pointing down; if it is low and tilted, the plan is refused.

Moves use a minimum-jerk curve `10f³ - 15f⁴ + 6f⁵` (starts and ends at rest) at 20
commands per second. A move is lengthened until no joint exceeds its speed limit. On
a slow connection the motion runs late instead of skipping ahead.

Options: `--bin NAME`, `--place X Y Z`, `--goto X Y Z`, `--park`, `--pick X Y [Z]`,
`--speed 0.05-1.0`, `--send` with `--port` or `--host` (or set `ARM_PORT` / `ARM_HOST`).
Without `--send` nothing leaves the computer.

### `bezo_keyboard_driver.py`
Jogs one joint at a time (keys are printed on start). It moves the servo value, not
the joint angle, so it works before calibration. `parse_keys` reads terminal input,
`Jog.handle_key` acts on a key, `Jog.park` glides to rest (only once calibrated).
Keys are read from the focused terminal only, so no macOS keyboard permission is
needed and it works over SSH. Holding a key moves at most 10 steps per second.

### `bezo_handTrack_driver_v2.py`
`bezo_handTrack_driver.py` is left as it was and still sends the old five-value claw
format. This version is the same idea on the new commands. Webcam hand control: `arm_hand_targets` (base, shoulder, elbow),
`suction_hand_targets` (wrist; pinch below 0.35 grabs, above 1.2 releases),
`Teleop.update` (smoothing, speed limits, table guard, suction), `Recorder` (CSV in
`arm/demonstrations/`). Needs `python -m pip install mediapipe`; the first run
downloads the hand model. Real hardware requires `CALIBRATED = True`.

### `pi_reciever.py`
Runs on the Pi: forwards one UDP datagram per line to the Arduino and returns the
replies. `Bridge.accept` drops anything that is not a protocol line and ignores a
second computer while the first is active (stop is always accepted).
`--allow IP` restricts senders. `--simulate` needs no Arduino.

## Protocol (for the Arduino sketch)

115200 baud, one ASCII line per message, `\n` terminated. `<seq>` is 0-65535 and is
echoed back.

| Host sends | Arm replies |
|---|---|
| `P <seq>` | `OK <seq>` |
| `Q <seq>` | `POS <seq> <base> <shoulder> <elbow> <wrist> <pump> <valve>` |
| `M <seq> <base> <shoulder> <elbow> <wrist>` | `OK <seq>` |
| `V <seq> <pump> <valve>` | `OK <seq>` |
| `X <seq>` | `OK <seq>` |
| anything refused | `ERR <seq> <reason>` |

Example: `M 812 112.0 33.25 79.0 112.8`

The sketch must:
1. Reply at once; never block while the stepper moves.
2. Refuse values outside the limits (servo 0-180, shoulder -10 to 160 degrees).
3. Treat `M` as a new target. New targets arrive 20 times a second.
4. Write servos with microseconds, so 0.1 degree values are not rounded away.
5. Convert shoulder degrees to steps (142.2 per degree at 16 microsteps). The default
   20 deg/s limit is about 2850 steps/s.
6. Report in `POS` the measured shoulder elevation (AS5600) and the last servo values.
7. On `X`, make the current position the target, pump and valve off.
8. If no valid line arrives for 2 s while the pump or valve is on, or while moving,
   do the same as `X`.
9. Start with pump and valve off, and start messages that are not replies with `#`.

## First run on hardware (after the sketch exists)

1. Find the port: `python -m serial.tools.list_ports`
2. Jog gently: `python arm/bezo_keyboard_driver.py --port <port>`. Keep a hand on the
   power switch. Servos may move when the Arduino starts.
3. Calibrate base, elbow and wrist. For each, jog to two known angles, note the servo
   value, and write both pairs into `arm_config.py` as `(servo, joint)`:

   | Servo | Pose A | Pose B |
   |---|---|---|
   | base | facing forward: joint 0 | facing right square: joint -90 |
   | elbow | forearm square down from upper arm: -90 | bent 45 down: -45 |
   | wrist | head in line with forearm: 0 | head square down from forearm: -90 |

   A phone level works: elbow = forearm angle minus upper-arm angle.
4. Check the shoulder reading against the level.
5. Measure wrist axis to cup face (`TOOL_LENGTH_MM`), the pickup spot and the bins.
6. Run `reachable_workspace.py`, then set `CALIBRATED = True`.
7. Test slowly, high first:

       python arm/control/pick_and_place.py --goto 220 0 150 --speed 0.3 --send --port <port>
       python arm/control/pick_and_place.py --goto 220 0 20 --speed 0.3 --send --port <port>

   Compare the cup position with a ruler before trying `--bin`.

### Through the Pi

    python arm/pi_reciever.py                                   # on the Pi
    python arm/bezo_keyboard_driver.py --host <pi address>      # on the Mac

UDP has no password. Use `--allow <mac address>` or a private network.

## Calibration and vision

| File | What it does |
|---|---|
| `calibration/calibrate_camera.py` | camera intrinsics from checkerboard images |
| `calibration/calibrate_workspace.py` | image pixel to table x, y; its board constants are from the old setup |
| `calibration/generate_checkerboards.py` | printable checkerboards |
| `vision/pixel_to_robot.py` | pixel to `[x, y, 0]` mm; z = 0 is the table |

## Not covered yet
- No sensor tells the code whether a sheet was picked up.
- Bins are only avoided by travelling high; nothing detects them.
- Elbow and wrist limits are not checked against the printed parts.
- The old base backlash correction was measured on the old arm and has been removed.
- `resume_vision/live_scan.py` does not drive the arm yet.

The upstream arm design is credited in the original README to Emre Kalem (MakerWorld);
keep that credit and check its terms before publishing.
