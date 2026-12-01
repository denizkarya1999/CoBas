#!/usr/bin/env python3
"""Send a TI mmWave .cfg file to the IWR6843AOP CLI UART."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parent / "CoBas MMWave Processing" / "Raw IQ Signals"))
from radar_ports import discover_radar_ports


PROMPT = b"mmwDemo:/>"
REPLY_TIMEOUT_SECONDS = 6.0  # sensorStart calibrates before it answers


def default_port() -> str:
    return discover_radar_ports().cli_port


def read_reply(uart: serial.Serial) -> tuple[str, bool]:
    """Collect one command's reply up to the next prompt; False if none came."""
    deadline = time.monotonic() + REPLY_TIMEOUT_SECONDS
    reply = bytearray()
    while time.monotonic() < deadline:
        chunk = uart.read(uart.in_waiting or 1)
        if chunk:
            reply.extend(chunk)
            if PROMPT in reply:
                return reply.decode("utf-8", errors="replace").strip(), True
    return reply.decode("utf-8", errors="replace").strip(), False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="TI mmWave configuration (.cfg)")
    parser.add_argument("--port", help="Explicit control port; otherwise detect the CP2105 radar")
    parser.add_argument("--delay", type=float, default=0.05, help="seconds between commands")
    args = parser.parse_args()
    port = args.port or default_port()

    with open(args.config, encoding="utf-8") as stream:
        commands = [
            line.strip()
            for line in stream
            if line.strip() and not line.lstrip().startswith("%")
        ]

    with serial.Serial(port, 115200, timeout=0.25, write_timeout=1) as uart:
        for command in commands:
            print(f"> {command}")
            uart.reset_input_buffer()
            uart.write((command + "\n").encode("ascii"))
            uart.flush()
            # Wait for the prompt: a fixed pause cut slow replies short, so an
            # error could be missed or show up under the next command.
            reply, answered = read_reply(uart)
            if reply:
                print(reply)
            if not answered:
                raise RuntimeError(f"Radar did not answer command: {command}")
            if "error" in reply.lower() or "not recognized" in reply.lower():
                raise RuntimeError(f"Radar rejected command: {command}")
            time.sleep(args.delay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
