"""Adapter that reuses the sibling Raw IQ Signals USB reader and parser."""

from __future__ import annotations

import sys
from pathlib import Path


COBAS_DIRECTORY = Path(__file__).resolve().parents[2]
RAW_IQ_DIRECTORY = COBAS_DIRECTORY / "Raw IQ Signals"
RAW_IQ_LOGIC_FILE = RAW_IQ_DIRECTORY / "iq_logic.py"

if not RAW_IQ_LOGIC_FILE.is_file():
    raise RuntimeError(f"Raw IQ logic was not found at {RAW_IQ_LOGIC_FILE}")

# The source directory contains spaces, so add the directory containing
# iq_logic.py to Python's module search path before importing it normally.
raw_iq_path = str(RAW_IQ_DIRECTORY)
if raw_iq_path not in sys.path:
    sys.path.insert(0, raw_iq_path)

from iq_logic import (  # noqa: E402
    FIRST_IQ_FRAME_TIMEOUT_SECONDS,
    RECOVERY_TIMEOUT_SECONDS,
    IQFrame,
    RadarFrameStream,
)

__all__ = (
    "FIRST_IQ_FRAME_TIMEOUT_SECONDS",
    "RECOVERY_TIMEOUT_SECONDS",
    "IQFrame",
    "RawIQFrameSource",
)


class RawIQFrameSource(RadarFrameStream):
    """Yield complete complex range-I/Q frames from USB1.

    The stream reconnects and reconfigures the radar by itself when the board
    resets mid-capture; see RadarFrameStream for the two optional callbacks.
    """
