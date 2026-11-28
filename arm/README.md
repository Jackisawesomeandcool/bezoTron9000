# arm/: movement code


| File | What it does | Rework for this build |
|---|---|---|
| `control/robot_inverse_kinematics.py` | `forward_kinematics(q_rad)`: 4x4 base-to-tool transform in mm. `solve_ik(target_xyz_mm, previous_q_rad)`: bounded least squares for J1-J4 with the tool upright, J5 fixed | Suction tool length and direction; J2 limits, zero and direction for the stepper; recheck J1 height and the J1 backlash constants |
| `control/pick_and_place.py` | `plan_pick_and_place` builds timed frames (minimum-jerk); `run_frames` prints them and sends UDP only with send enabled | Replace gripper phases with pump on/off and vent; J2 command in steps or degrees |
| `control/reachable_workspace.py` | `scan_workspace`: which radii can be reached | Rerun after the geometry changes |
| `calibration/_shared.py` | JSON, checkerboard detection, undistortion, homography helpers | None expected |
| `calibration/calibrate_camera.py` | Camera intrinsics from checkerboard images | Run per camera and resolution |
| `calibration/calibrate_workspace.py` | Image pixel to base-plane mapping | Rerun with the final camera mount |
| `calibration/generate_checkerboards.py` | Writes printable checkerboards (needs Pillow) | None expected |
| `vision/pixel_to_robot.py` | `pixel_to_robot`: pixel to robot-frame mm using the saved calibration | None expected |
| `hand_keyboard_driver.py` | Keyboard jog; sends five absolute servo angles over USB serial or UDP | Stepper shoulder, no claw, serial port |
| `pi_reciever.py` | UDP to Arduino serial bridge | Understands only word commands (`BASE_LEFT` etc.), so it ignores the angle packets the other two scripts send over UDP |

## Command formats in this code
- `pick_and_place.py`: UDP port 5005, `sequence:J1,J2,J3,J4,J6`
- `hand_keyboard_driver.py`: `base,shoulder,elbow,wrist,claw` (UDP adds `sequence:`)
- `pi_reciever.py`: `sequence:WORD` in, single serial characters out

## Missing
The Arduino sketch `pca9685_arm_teleop.ino`, referenced by the keyboard driver, was not in the Robotics folder.

## Not copied
Soda-can detection and `main.py`, web console, hand tracking, demonstration replay, `mac_driver.py`,
older `robot_forward_kinematics.py` (different geometry), joint calibration scripts for the servo arm, URDF.

## Dependencies
numpy, scipy, opencv-python, pillow, pyserial, pynput

## Before committing
`hand_keyboard_driver.py` contains the Pi's Tailscale IP. The upstream arm design is credited in the original
README to Emre Kalem (MakerWorld); keep that credit and check its terms before publishing.
