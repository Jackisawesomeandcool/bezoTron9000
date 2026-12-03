#!/usr/bin/env python3
"""Send commands to the arm and check that each one was accepted.

Protocol: one ASCII line per message, ending in "\\n". <seq> is 0-65535.

    host -> arm                                   arm -> host
    P <seq>                       ping            OK <seq>
    Q <seq>                       query           POS <seq> <base> <shoulder> <elbow> <wrist> <pump> <valve>
    M <seq> <base> <shoulder> <elbow> <wrist>     OK <seq>
    V <seq> <pump> <valve>        0 or 1 each     OK <seq>
    X <seq>                       stop            OK <seq>
    (any refused command)                         ERR <seq> <reason>

base/elbow/wrist are servo degrees, shoulder is elevation degrees. Lines the arm
sends that start with "#" are log messages. Safety rule for the arm: if no valid
line arrives for WATCHDOG_S while the pump or valve is on, or a move is under
way, it behaves as if it received X (hold position, pump and valve off).

The same lines travel over USB serial or over UDP through pi_reciever.py.
SimulatedArm is a software stand-in that follows these rules, used for dry runs
and tests, and as the reference for the Arduino sketch.
"""

from __future__ import annotations

import random
import socket
import time
from collections import deque
from dataclasses import astuple, dataclass
from typing import Callable

import arm_config as config
from robot_inverse_kinematics import PARK, ArmCommand, from_command, to_command

WATCHDOG_S = 2.0
HEARTBEAT_S = 0.25
REPLY_TIMEOUT_S = 0.25
ATTEMPTS = 4


class ArmLinkError(RuntimeError):
    """The arm did not answer, or refused a command."""


@dataclass(frozen=True)
class ArmState:
    command: ArmCommand
    pump: bool
    valve: bool


def command_limits() -> list[tuple[float, float]]:
    """Allowed range of each M value, in protocol order (servo or elevation degrees)."""

    servo = [(s.servo_min, s.servo_max) for s in (config.BASE_SERVO, config.ELBOW_SERVO, config.WRIST_SERVO)]
    return [servo[0], config.JOINT_LIMITS_DEG["shoulder"], servo[1], servo[2]]


def format_move(seq: int, command: ArmCommand) -> str:
    base, shoulder, elbow, wrist = astuple(command)
    return f"M {seq} {base:.1f} {shoulder:.2f} {elbow:.1f} {wrist:.1f}"


# --- Transports ---------------------------------------------------------------
# A transport has write_line(text), read_line(timeout_s) -> str | None, close().

class SerialTransport:
    """USB cable from this computer to the Arduino Mega."""

    def __init__(self, port: str, baud: int = config.SERIAL_BAUD, boot_wait_s: float = 2.0):
        try:
            import serial  # from the pyserial package
        except ImportError as error:
            raise ArmLinkError("pyserial is missing: python -m pip install -r requirements.txt") from error
        try:
            self._serial = serial.Serial(port, baud, timeout=0.01, write_timeout=1.0)
        except (serial.SerialException, OSError) as error:
            raise ArmLinkError(f"cannot open {port}: {error}") from error
        time.sleep(boot_wait_s)  # opening the port resets a Mega
        self._serial.reset_input_buffer()
        self._buffer = b""

    def write_line(self, text: str) -> None:
        try:
            self._serial.write((text + "\n").encode("ascii"))
        except OSError as error:
            raise ArmLinkError(f"serial connection lost: {error}") from error

    def read_line(self, timeout_s: float) -> str | None:
        deadline = time.monotonic() + timeout_s
        while True:
            if b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                return line.decode("ascii", errors="replace").strip()
            try:
                waiting = self._serial.in_waiting
                if waiting:
                    self._buffer += self._serial.read(waiting)
                    continue
                if time.monotonic() >= deadline:
                    return None
                self._buffer += self._serial.read(1)  # waits up to 10 ms
            except OSError as error:  # includes serial.SerialException
                raise ArmLinkError(f"serial connection lost: {error}") from error

    def close(self) -> None:
        self._serial.close()


class UdpTransport:
    """Network link to pi_reciever.py running on the Raspberry Pi."""

    def __init__(self, host: str, port: int = config.UDP_PORT):
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.connect((host, port))
        except OSError as error:
            raise ArmLinkError(f"cannot reach {host}:{port}: {error}") from error

    def write_line(self, text: str) -> None:
        try:
            self._socket.send((text + "\n").encode("ascii"))
        except ConnectionError:
            pass  # nothing listening yet; the retry loop reports it
        except OSError as error:
            raise ArmLinkError(f"network error: {error}") from error

    def read_line(self, timeout_s: float) -> str | None:
        self._socket.settimeout(max(timeout_s, 0.001))
        try:
            return self._socket.recv(256).decode("ascii", errors="replace").strip()
        except (TimeoutError, socket.timeout, ConnectionError):
            return None

    def close(self) -> None:
        self._socket.close()


class SimulatedArm:
    """Behaves like the Arduino should, without hardware. Moves are instant."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._last_valid = clock()
        self.command = to_command(PARK)
        self.pump = False
        self.valve = False
        self.watchdog_trips = 0
        self.history: list[str] = []

    def check_watchdog(self) -> None:
        if (self.pump or self.valve) and self._clock() - self._last_valid > WATCHDOG_S:
            self.pump = self.valve = False
            self.watchdog_trips += 1

    def handle_line(self, line: str) -> str:
        """Process one protocol line and return the reply line."""

        self.check_watchdog()
        parts = line.split()
        seq = parts[1] if len(parts) > 1 and parts[1].isdigit() else "0"
        if len(parts) < 2 or not parts[1].isdigit() or int(parts[1]) > 65535:
            return f"ERR {seq} bad-line"
        verb, args = parts[0], parts[2:]
        expected = {"P": 0, "Q": 0, "M": 4, "V": 2, "X": 0}
        if verb not in expected:
            return f"ERR {seq} unknown-command"
        if len(args) != expected[verb]:
            return f"ERR {seq} wrong-argument-count"

        if verb == "M":
            try:
                values = [float(a) for a in args]
            except ValueError:
                return f"ERR {seq} not-a-number"
            # 0.05 allows for the rounding in format_move. "not (a <= v <= b)" rejects NaN.
            if any(not (lo - 0.05 <= v <= hi + 0.05) for v, (lo, hi) in zip(values, command_limits())):
                return f"ERR {seq} out-of-range"
            self.command = ArmCommand(*values)
        elif verb == "V":
            if any(a not in ("0", "1") for a in args):
                return f"ERR {seq} use-0-or-1"
            self.pump, self.valve = (a == "1" for a in args)
        elif verb == "X":
            self.pump = self.valve = False

        self._last_valid = self._clock()
        self.history.append(line)
        if verb == "Q":
            c = self.command
            return (f"POS {seq} {c.base:.1f} {c.shoulder:.2f} {c.elbow:.1f} {c.wrist:.1f} "
                    f"{int(self.pump)} {int(self.valve)}")
        return f"OK {seq}"


class SimTransport:
    """Connects ArmLink straight to a SimulatedArm in the same program."""

    def __init__(self, arm: SimulatedArm | None = None):
        self.arm = arm or SimulatedArm()
        self._replies: deque[str] = deque()

    def write_line(self, text: str) -> None:
        self._replies.append(self.arm.handle_line(text))

    def read_line(self, timeout_s: float) -> str | None:
        return self._replies.popleft() if self._replies else None

    def close(self) -> None:
        pass


# --- The link -----------------------------------------------------------------

class ArmLink:
    """One method per protocol command. Each call waits for the arm's reply.

    Every command is absolute (a target, not a step), so resending one after a
    lost reply is harmless.
    """

    def __init__(self, transport, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.transport = transport
        self.clock = clock
        self.sleep = sleep
        self._seq = random.randrange(0, 65536)  # so old replies are not mistaken for new

    def _request(self, line_for_seq: Callable[[int], str], expect: str = "OK") -> list[str]:
        self._seq = (self._seq + 1) % 65536
        line = line_for_seq(self._seq)
        for _ in range(ATTEMPTS):
            self.transport.write_line(line)
            deadline = time.monotonic() + REPLY_TIMEOUT_S
            while True:
                reply = self.transport.read_line(max(0.0, deadline - time.monotonic()))
                if reply is None:
                    break
                parts = reply.split()
                if len(parts) < 2 or parts[1] != str(self._seq):
                    continue  # log line, boot noise or a late reply
                if parts[0] == "ERR":
                    raise ArmLinkError(f"arm refused '{line}': {' '.join(parts[2:])}")
                if parts[0] == expect:
                    return parts[2:]
        raise ArmLinkError(f"no reply to '{line}' after {ATTEMPTS} attempts")

    def ping(self) -> None:
        self._request(lambda s: f"P {s}")

    def state(self) -> ArmState:
        values = self._request(lambda s: f"Q {s}", expect="POS")
        try:
            if len(values) != 6:
                raise ValueError
            command = ArmCommand(*(float(v) for v in values[:4]))
            state = ArmState(command, values[4] == "1", values[5] == "1")
        except ValueError as error:
            raise ArmLinkError(f"unreadable position reply: {values}") from error
        return state

    def joints(self):
        """Current position as physical joint angles (JointAngles)."""

        return from_command(self.state().command)

    def move(self, command: ArmCommand) -> None:
        self._request(lambda s: format_move(s, command))

    def vacuum(self, pump: bool, valve: bool) -> None:
        self._request(lambda s: f"V {s} {int(pump)} {int(valve)}")

    def stop(self) -> None:
        """Hold position, pump and valve off."""

        self._request(lambda s: f"X {s}")

    def wait_until(self, deadline: float) -> None:
        """Sleep until clock() reaches deadline, pinging so the watchdog stays quiet."""

        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            if remaining <= HEARTBEAT_S:
                self.sleep(remaining)
                return
            self.sleep(HEARTBEAT_S)
            self.ping()

    def close(self) -> None:
        self.transport.close()


def open_link(port: str | None = None, host: str | None = None,
              udp_port: int = config.UDP_PORT) -> ArmLink:
    """ArmLink over serial (port), UDP (host), or a simulator (neither)."""

    if port and host:
        raise ArmLinkError("choose either a serial port or a network host, not both")
    if port:
        link = ArmLink(SerialTransport(port))
    elif host:
        link = ArmLink(UdpTransport(host, udp_port))
    else:
        link = ArmLink(SimTransport())
    try:
        link.ping()
    except ArmLinkError:
        link.close()
        raise
    return link
