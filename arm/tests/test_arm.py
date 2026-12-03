"""Tests for the arm code. No hardware needed.

    python -m unittest discover -s arm/tests -v
"""

from __future__ import annotations

import io
import math
import os
import random
import socket
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ARM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARM), str(ARM / "control")]

import numpy as np  # noqa: E402

import arm_config as config  # noqa: E402
import arm_link  # noqa: E402
import pick_and_place as pp  # noqa: E402
import reachable_workspace  # noqa: E402
import robot_inverse_kinematics as kin  # noqa: E402
import bezo_handTrack_driver_v2 as hands  # noqa: E402
from bezo_keyboard_driver import Jog, parse_keys  # noqa: E402
from pi_reciever import Bridge  # noqa: E402

try:
    import serial  # noqa: F401  (only checks that pyserial is installed)
    import pty
    HAVE_PTY = True
except ImportError:
    HAVE_PTY = False


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def sim_link():
    clock = FakeClock()
    arm = arm_link.SimulatedArm(clock)
    return arm_link.ArmLink(arm_link.SimTransport(arm), clock=clock, sleep=clock.sleep), arm, clock


class Kinematics(unittest.TestCase):
    def test_zero_pose_geometry(self):
        tcp = kin.forward_kinematics(kin.JointAngles(0, 0, 0, 0)).tcp
        np.testing.assert_allclose(tcp, [9.5 + 200 + 140 + config.TOOL_LENGTH_MM, 0, 138], atol=1e-9)

    def test_up_and_left_directions(self):
        up = kin.forward_kinematics(kin.JointAngles(0, 90, 0, 0)).tcp
        np.testing.assert_allclose(up, [9.5, 0, 138 + 340 + config.TOOL_LENGTH_MM], atol=1e-9)
        left = kin.forward_kinematics(kin.JointAngles(90, 0, 0, 0)).tcp
        self.assertAlmostEqual(left[0], 0, places=6)
        self.assertGreater(left[1], 400)

    def test_round_trip_random_targets(self):
        rng = random.Random(1)
        solved = 0
        for _ in range(4000):
            r, a, z = rng.uniform(130, 360), rng.uniform(-math.pi / 2, math.pi / 2), rng.uniform(-3, 260)
            target = (r * math.cos(a), r * math.sin(a), z)
            try:
                angles = kin.solve_ik(*target)
            except kin.IKError:
                continue
            solved += 1
            points = kin.forward_kinematics(angles)
            np.testing.assert_allclose(points.tcp, target, atol=1e-6)
            self.assertAlmostEqual(points.tool_elevation_deg, -90)
            self.assertLessEqual(angles.elbow, 0)  # elbow up
            self.assertAlmostEqual(np.linalg.norm(points.elbow - points.shoulder), 200)
            self.assertAlmostEqual(np.linalg.norm(points.wrist - points.elbow), 140)
            self.assertEqual(kin.limit_violations(angles), [])
        self.assertGreater(solved, 3000)

    def test_unreachable(self):
        for target in [(600, 0, 0), (50, 0, 0), (-200, 0, 0), (200, 0, 600), (float("nan"), 0, 0)]:
            with self.assertRaises(kin.IKError, msg=target):
                kin.solve_ik(*target)

    def test_servo_mapping_round_trip(self):
        angles = kin.solve_ik(213, -86, 40)
        back = kin.from_command(kin.to_command(angles))
        np.testing.assert_allclose(astuple(back), astuple(angles))

    def test_two_point_calibration(self):
        servo = config.ServoCalibration((20, -80), (160, 60))
        self.assertAlmostEqual(servo.to_servo(-80), 20)
        self.assertAlmostEqual(servo.to_servo(-10), 90)
        self.assertAlmostEqual(servo.to_joint(160), 60)

    def test_configured_layout_is_reachable(self):
        for name, points in reachable_workspace.configured_spots().items():
            for point in points:
                self.assertEqual(reachable_workspace.is_reachable(*point), (True, ""), name)


class Protocol(unittest.TestCase):
    def test_move_query_vacuum_stop(self):
        link, arm, _ = sim_link()
        command = kin.ArmCommand(100.0, 45.25, 80.0, 60.0)
        link.move(command)
        link.vacuum(True, False)
        state = link.state()
        self.assertEqual((state.command, state.pump, state.valve), (command, True, False))
        link.stop()
        self.assertEqual((arm.pump, arm.valve, arm.command), (False, False, command))

    def test_move_line_format(self):
        line = arm_link.format_move(7, kin.ArmCommand(90, 33.249, 79.04, 112.8))
        self.assertEqual(line, "M 7 90.0 33.25 79.0 112.8")

    def test_arm_rejects_bad_lines(self):
        arm = arm_link.SimulatedArm()
        before = arm.command
        for line in ["", "M", "M x 1 2 3 4", "Z 1", "M 1 90 90 90", "M 1 999 90 90 90", "M 1 90 -50 90 90",
                     "M 1 nan 90 90 90", "M 1 inf 90 90 90", "V 1 2 0", "V 1 1", "M 70000 90 90 90 90"]:
            self.assertTrue(arm.handle_line(line).startswith("ERR"), line)
        self.assertEqual((arm.command, arm.pump), (before, False))

    def test_refusal_raises(self):
        link, _, _ = sim_link()
        with self.assertRaisesRegex(arm_link.ArmLinkError, "out-of-range"):
            link.move(kin.ArmCommand(300, 90, 90, 90))

    def test_lost_and_stale_replies_are_retried(self):
        class Flaky(arm_link.SimTransport):
            count = 0

            def write_line(self, text):
                self.count += 1
                super().write_line(text)
                if self.count < 3:
                    self._replies.clear()
                    self._replies.extend(["# boot message", "OK 999999"])

        link = arm_link.ArmLink(Flaky())
        link.ping()
        self.assertEqual(link.transport.count, 3)

    def test_silence_raises(self):
        class Dead(arm_link.SimTransport):
            def write_line(self, text):
                pass

        with self.assertRaisesRegex(arm_link.ArmLinkError, "no reply"):
            arm_link.ArmLink(Dead()).ping()

    def test_watchdog_and_heartbeat(self):
        link, arm, clock = sim_link()
        link.vacuum(True, False)
        link.wait_until(clock.now + 10)  # pings keep the pump on
        self.assertTrue(arm.pump)
        clock.sleep(arm_link.WATCHDOG_S + 0.1)  # silence
        arm.check_watchdog()
        self.assertFalse(arm.pump)


class PickAndPlace(unittest.TestCase):
    def plan(self, bin_name="cs_bin", speed=1.0):
        return pp.plan_pick_and_place(config.PICKUP_MM, config.BINS_MM[bin_name], kin.PARK, speed)

    def test_phase_order_and_end(self):
        steps = self.plan()
        phases = list(dict.fromkeys(s.phase for s in steps))
        self.assertEqual(phases, ["START", "APPROACH", "DESCEND", "SUCTION_ON", "LIFT", "CARRY", "LOWER",
                                  "VENT", "RELEASED", "RETREAT", "RETURN"])
        self.assertEqual(steps[-1].angles, kin.PARK)

    def test_speed_limits_at_every_speed_and_bin(self):
        for name in config.BINS_MM:
            for speed in (1.0, 0.4, 0.1):
                previous = kin.PARK
                for step in self.plan(name, speed):
                    if step.angles is None:
                        continue
                    for joint in kin.JOINT_NAMES:
                        rate = abs(getattr(step.angles, joint) - getattr(previous, joint)) / step.duration_s
                        self.assertLessEqual(rate, config.JOINT_MAX_DEG_S[joint] * speed * 1.03,
                                             (name, speed, step.phase, joint))
                    previous = step.angles

    def test_vertical_phases_are_vertical_and_carry_is_high(self):
        for name, place in config.BINS_MM.items():
            for step in self.plan(name):
                if step.angles is None:
                    continue
                tcp = kin.forward_kinematics(step.angles).tcp
                if step.phase in ("DESCEND", "LIFT"):
                    np.testing.assert_allclose(tcp[:2], config.PICKUP_MM[:2], atol=1e-6)
                if step.phase in ("LOWER", "RETREAT"):
                    np.testing.assert_allclose(tcp[:2], place[:2], atol=1e-6)
                if step.phase == "CARRY":
                    self.assertAlmostEqual(tcp[2], config.CARRY_Z_MM, places=6)
                    self.assertGreaterEqual(math.hypot(tcp[0], tcp[1]), config.MIN_REACH_MM)

    def test_run_sends_suction_in_the_right_places(self):
        link, arm, clock = sim_link()
        steps = self.plan()
        pp.run_steps(steps, link)
        self.assertEqual(arm.watchdog_trips, 0)
        self.assertEqual([l.split()[2:] for l in arm.history if l.startswith("V")],
                         [["0", "0"], ["1", "0"], ["0", "1"], ["0", "0"]])
        self.assertEqual(arm.command, kin.ArmCommand(*(round(v, 2) for v in astuple(arm.command))))
        np.testing.assert_allclose(astuple(arm.command), astuple(kin.to_command(kin.PARK)), atol=0.06)
        self.assertAlmostEqual(clock.now, sum(s.duration_s for s in steps), places=1)

    def test_interrupt_stops_and_drops_vacuum(self):
        link, arm, _ = sim_link()

        def interrupt(step):
            if step.phase == "LIFT":
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            pp.run_steps(self.plan(), link, interrupt)
        self.assertFalse(arm.pump)
        self.assertTrue(arm.history[-1].startswith("X"))

    def test_low_start(self):
        cup_down = kin.solve_ik(220, 0, 20)
        for steps in (pp.plan_park(cup_down),
                      pp.plan_goto((200, 100, 30), cup_down),
                      pp.plan_pick_and_place(config.PICKUP_MM, config.BINS_MM["cs_bin"], cup_down)):
            first = [s for s in steps if s.angles is not None]
            raising = [s for s in first if s.phase == "RAISE"]
            self.assertEqual(first[:len(raising)], raising)
            for step in raising:
                np.testing.assert_allclose(kin.forward_kinematics(step.angles).tcp[:2], [220, 0], atol=1e-6)
        tilted = kin.JointAngles(cup_down.base, cup_down.shoulder, cup_down.elbow, cup_down.wrist + 20)
        with self.assertRaisesRegex(kin.IKError, "jog it above"):
            pp.plan_park(tilted)

    def test_goto_comes_down_from_above(self):
        steps = pp.plan_goto((210, 90, 10), kin.PARK)
        np.testing.assert_allclose(kin.forward_kinematics(steps[-1].angles).tcp, [210, 90, 10], atol=1e-6)
        for step in steps:
            tcp = kin.forward_kinematics(step.angles).tcp
            if step.phase == "LOWER":
                np.testing.assert_allclose(tcp[:2], [210, 90], atol=1e-6)
            else:
                self.assertGreaterEqual(tcp[2], config.MIN_TRAVEL_Z_MM - 1)

    def test_refuses_bad_targets(self):
        with self.assertRaises(ValueError):
            pp.plan_pick_and_place(config.PICKUP_MM, (200, 0, 400), kin.PARK)
        with self.assertRaises(kin.IKError):
            pp.plan_pick_and_place((500, 0, 0), config.BINS_MM["cs_bin"], kin.PARK)

    def test_command_line(self):
        out = io.StringIO()
        with redirect_stdout(out):
            pp.main(["--bin", "non_resume_bin"])
        self.assertIn("Dry run only", out.getvalue())

    def test_command_line_blocks_uncalibrated_send(self):
        with mock.patch.object(config, "CALIBRATED", False), self.assertRaises(SystemExit), \
                mock.patch("sys.stderr", io.StringIO()):
            pp.main(["--bin", "cs_bin", "--send", "--port", "/dev/null"])


class JogTool(unittest.TestCase):
    def test_keys(self):
        link, arm, _ = sim_link()
        jog = Jog(link, simulated=True)
        start = arm.command
        jog.handle_key("d")
        self.assertAlmostEqual(arm.command.base, start.base + 2, places=1)
        jog.handle_key("]")
        jog.handle_key("w")
        self.assertAlmostEqual(arm.command.shoulder, start.shoulder + 5, places=2)
        jog.handle_key("p")
        jog.handle_key("p")
        self.assertTrue(arm.pump)
        jog.handle_key(" ")
        self.assertFalse(arm.pump)
        jog.handle_key("p")
        jog.handle_key("o")
        self.assertEqual((arm.pump, arm.valve), (False, False))
        for _ in range(100):
            jog.handle_key("d")
        self.assertEqual(arm.command.base, config.BASE_SERVO.servo_max)
        self.assertIn("limit", jog.message)
        self.assertIn("base", jog.status())
        jog.handle_key("c")
        np.testing.assert_allclose(astuple(arm.command), astuple(kin.to_command(kin.PARK)), atol=0.06)
        self.assertFalse(jog.handle_key("q"))

    def test_arrow_and_escape_keys(self):
        self.assertEqual(parse_keys("\x1b[A\x1b[B\x1b[C\x1b[DW "), ["w", "s", "d", "a", "w", " "])
        self.assertEqual(parse_keys("\x1bOA"), ["w"])
        self.assertEqual(parse_keys("\x1b"), ["q"])
        self.assertEqual(parse_keys("\x1b[5~x"), ["x"])  # Page Up is ignored

    def test_park_abort_and_uncalibrated_block(self):
        link, arm, _ = sim_link()
        jog = Jog(link, simulated=True, abort_requested=lambda: True)
        jog.handle_key("d")
        jog.handle_key("c")
        self.assertIn("aborted", jog.message)
        real = Jog(link, simulated=False)
        with mock.patch.object(config, "CALIBRATED", False):
            count = len(arm.history)
            real.handle_key("c")
            self.assertEqual(len(arm.history), count)


def fake_hand(x=0.25, y=0.5, pinch=1.0):
    """21 landmarks: an open hand of size 0.1 at (x, y) with the given pinch."""

    points = [SimpleNamespace(x=x, y=y - 0.05) for _ in range(21)]
    points[0] = SimpleNamespace(x=x, y=y)
    points[9] = SimpleNamespace(x=x, y=y - 0.1)
    for tip, pip in zip(hands.FIST_FINGER_TIPS, hands.FIST_FINGER_PIPS):
        points[pip] = SimpleNamespace(x=x, y=y - 0.1)
        points[tip] = SimpleNamespace(x=x, y=y - 0.2)
    points[4] = SimpleNamespace(x=x - 0.1, y=y - 0.1)
    points[8] = SimpleNamespace(x=x - 0.1 + 0.1 * pinch, y=y - 0.1)
    return points


class HandTracking(unittest.TestCase):
    def test_targets_stay_inside_limits(self):
        for x in (0.0, 0.25, 0.5, 1.0):
            for y in (0.0, 0.5, 1.0):
                for pinch in (0.0, 1.0, 3.0):
                    targets = hands.arm_hand_targets(fake_hand(x, y, pinch))
                    targets.update(hands.suction_hand_targets(fake_hand(x, y, pinch))[0])
                    command = kin.ArmCommand(**targets)
                    self.assertEqual(kin.limit_violations(kin.from_command(command)), [])

    def test_pinch_and_fist(self):
        self.assertAlmostEqual(hands.pinch_amount(fake_hand(pinch=0.7)), 0.7)
        self.assertEqual([hands.suction_hand_targets(fake_hand(pinch=p))[1] for p in (0.2, 0.7, 1.5)],
                         [True, None, False])
        self.assertFalse(hands.is_fist(fake_hand()))
        fist = fake_hand()
        for tip in hands.FIST_FINGER_TIPS:
            fist[tip] = SimpleNamespace(x=fist[0].x, y=fist[0].y - 0.02)
        self.assertTrue(hands.is_fist(fist))

    def test_speed_limit_suction_and_watchdog(self):
        link, arm, clock = sim_link()
        teleop = hands.Teleop(link)
        start = teleop.command
        teleop.update({"base": 180.0}, None, 5.0)  # long stall, far target
        self.assertAlmostEqual(teleop.command.base - start.base, config.JOINT_MAX_DEG_S["base"] * 0.1)
        teleop.update({}, True, 0.033)
        self.assertTrue(arm.pump)
        for _ in range(200):  # hands out of view: heartbeat keeps the pump on
            clock.sleep(0.033)
            teleop.update({}, None, 0.033)
            arm.check_watchdog()
        self.assertTrue(arm.pump)
        teleop.update({}, False, 0.033)
        self.assertEqual((arm.pump, arm.valve), (False, True))
        clock.sleep(config.VENT_S + 0.01)
        teleop.update({}, None, 0.033)
        self.assertEqual((arm.pump, arm.valve), (False, False))
        teleop.glide_to_park()
        for _ in range(2000):
            teleop.update({"base": 10.0}, None, 0.033)
            if not teleop.gliding:
                break
        self.assertIsNone(teleop.gliding)

    def test_cannot_drive_into_table(self):
        link, _, _ = sim_link()
        teleop = hands.Teleop(link)
        low = {"shoulder": 20.0, "elbow": kin.to_command(kin.JointAngles(0, 20, -65, -45)).elbow,
               "wrist": kin.to_command(kin.JointAngles(0, 20, -65, -45)).wrist}
        blocked = False
        for _ in range(3000):
            teleop.update(low, None, 0.05)
            blocked |= teleop.blocked
            tcp = kin.forward_kinematics(kin.from_command(teleop.command)).tcp
            self.assertGreaterEqual(tcp[2], config.FLOOR_Z_MM - 1e-6)
        self.assertTrue(blocked, "test target should be below the table")

    def test_recorder(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            recorder = hands.Recorder(Path(folder))
            recorder.toggle()
            recorder.log(kin.to_command(kin.PARK), True)
            recorder.toggle()
            rows = next(Path(folder).glob("*.csv")).read_text().splitlines()
        self.assertEqual(len(rows), 2)


class Network(unittest.TestCase):
    def setUp(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.device = arm_link.SimTransport()
        self.bridge = Bridge(self.sock, self.device, log=lambda text: None)
        self.running = True
        self.thread = threading.Thread(target=self._serve)
        self.thread.start()

    def _serve(self):
        while self.running:
            self.bridge.step()

    def tearDown(self):
        self.running = False
        self.thread.join()
        self.sock.close()

    def test_full_cycle_over_udp(self):
        link = arm_link.open_link(host="127.0.0.1", udp_port=self.port)
        try:
            steps = pp.plan_goto((220, 0, 180), link.joints())
            pp.run_steps(steps[-10:], link)
            np.testing.assert_allclose(astuple(link.state().command),
                                       astuple(kin.to_command(steps[-1].angles)), atol=0.06)
        finally:
            link.close()

    def test_bridge_filters(self):
        accept = Bridge(self.sock, self.device, log=lambda text: None)
        self.assertEqual(accept.accept(b"P 1\n", ("10.0.0.1", 5)), "P 1")
        self.assertIsNone(accept.accept(b"M 2 1 2 3 4\n", ("10.0.0.2", 5)))  # second computer
        self.assertEqual(accept.accept(b"X 3\n", ("10.0.0.2", 5)), "X 3")  # stop always works
        for junk in [b"rm -rf /\n", b"P 1\nV 2 1 0\n", b"", b"BASE_LEFT"]:
            self.assertIsNone(accept.accept(junk, ("10.0.0.2", 5)), junk)
        limited = Bridge(self.sock, self.device, allow=["10.0.0.9"], log=lambda text: None)
        self.assertIsNone(limited.accept(b"P 1", ("10.0.0.1", 5)))

    def test_nothing_listening(self):
        with self.assertRaisesRegex(arm_link.ArmLinkError, "no reply"):
            arm_link.open_link(host="127.0.0.1", udp_port=1)


@unittest.skipUnless(HAVE_PTY, "needs pyserial and a Unix pseudo-terminal")
class Serial(unittest.TestCase):
    def test_over_virtual_serial_port(self):
        controller, device = pty.openpty()
        arm = arm_link.SimulatedArm()
        running = True

        def fake_arduino():
            import select
            buffer = b""
            os.write(controller, b"# ready\r\n")
            while running:
                if select.select([controller], [], [], 0.01)[0]:
                    buffer += os.read(controller, 256)
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    os.write(controller, (arm.handle_line(line.decode().strip()) + "\r\n").encode())

        thread = threading.Thread(target=fake_arduino)
        thread.start()
        try:
            link = arm_link.ArmLink(arm_link.SerialTransport(os.ttyname(device), boot_wait_s=0.05))
            link.ping()
            link.move(kin.ArmCommand(100, 50, 80, 70))
            link.vacuum(True, False)
            self.assertEqual(link.state().command.base, 100)
            link.stop()
            self.assertFalse(arm.pump)
            link.close()
        finally:
            running = False
            thread.join()
            os.close(controller)
            os.close(device)


if __name__ == "__main__":
    unittest.main()
