#!/usr/bin/env python3
"""Run on the Raspberry Pi: pass arm commands between the network and the Arduino.

    python arm/pi_reciever.py                       finds the Arduino itself
    python arm/pi_reciever.py --port /dev/ttyACM0
    python arm/pi_reciever.py --simulate            no Arduino, for testing the network

Each UDP datagram holds one protocol line (see control/arm_link.py). It is written
to the serial port, and the Arduino's lines are sent back to whoever sent the
command. UDP has no password: use --allow, or only run this on a private network.
"""

from __future__ import annotations

import argparse
import glob
import re
import select
import socket
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent / "control"))

import arm_config as config  # noqa: E402
from arm_link import ArmLinkError, SerialTransport, SimTransport  # noqa: E402

COMMAND = re.compile(r"[PQMVX] \d{1,5}( -?\d+(\.\d+)?){0,4}")
CLIENT_HOLD_S = 2.0  # another computer is ignored until the current one is quiet this long


def find_port() -> str | None:
    ports = sorted(glob.glob("/dev/ttyACM*")) + sorted(glob.glob("/dev/ttyUSB*"))
    return ports[0] if ports else None


class Bridge:
    def __init__(self, sock: socket.socket, device, allow: list[str] | None = None,
                 log: Callable[[str], None] = print):
        self.sock = sock
        self.device = device
        self.allow = set(allow or [])
        self.log = log
        self.client: tuple[str, int] | None = None
        self.last_heard = 0.0

    def accept(self, data: bytes, address: tuple[str, int]) -> str | None:
        """The command line to forward, or None if the datagram is ignored."""

        if self.allow and address[0] not in self.allow:
            return None
        line = data.decode("ascii", errors="replace").strip()
        if not COMMAND.fullmatch(line):
            return None
        now = time.monotonic()
        same_computer = self.client is not None and address[0] == self.client[0]
        # Stop is always obeyed, whoever sends it.
        if not same_computer and self.client and now - self.last_heard < CLIENT_HOLD_S and line[0] != "X":
            return None
        if not same_computer:
            self.log(f"controlled by {address[0]}")
        self.client, self.last_heard = address, now
        return line

    def step(self, wait_s: float = 0.005) -> None:
        """Forward at most one command, then return every reply that is waiting."""

        ready, _, _ = select.select([self.sock], [], [], wait_s)
        if ready:
            try:
                data, address = self.sock.recvfrom(256)
            except ConnectionError:
                data, address = b"", ("", 0)
            line = self.accept(data, address)
            if line:
                self.device.write_line(line)
        while True:
            reply = self.device.read_line(0)
            if reply is None:
                return
            if reply.startswith("#"):
                self.log(reply)
            elif self.client:
                try:
                    self.sock.sendto((reply + "\n").encode("ascii", errors="replace"), self.client)
                except OSError as error:
                    self.log(f"could not reply: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="Arduino serial port (default: first ttyACM / ttyUSB)")
    parser.add_argument("--listen", default="0.0.0.0", help="address to listen on")
    parser.add_argument("--udp-port", type=int, default=config.UDP_PORT)
    parser.add_argument("--allow", action="append", help="only accept this sender IP (repeatable)")
    parser.add_argument("--simulate", action="store_true", help="use the simulated arm")
    args = parser.parse_args()

    try:
        if args.simulate:
            device, name = SimTransport(), "simulated arm"
        else:
            port = args.port or find_port()
            if not port:
                raise SystemExit("no Arduino found; give --port or use --simulate")
            device, name = SerialTransport(port), port
    except ArmLinkError as error:
        raise SystemExit(f"Error: {error}") from error

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.listen, args.udp_port))
    print(f"UDP {args.listen}:{args.udp_port} <-> {name}", flush=True)
    bridge = Bridge(sock, device, args.allow)
    try:
        while True:
            bridge.step()
            if args.simulate:
                device.arm.check_watchdog()
    except KeyboardInterrupt:
        pass
    except ArmLinkError as error:
        raise SystemExit(f"Error: {error}") from error
    finally:
        try:
            device.write_line("X 0")
        except ArmLinkError:
            pass
        device.close()
        sock.close()


if __name__ == "__main__":
    main()
