"""Keep the numeric libraries from loading every CPU core at once.

NumPy and SciPy (OpenBLAS), OpenCV and PyTorch (OpenMP) each start one worker
per core. A model run that drives all four cores of the Raspberry Pi 5 makes
its 5 V rail dip, and the USB-powered radar resets in the middle of a capture.
Two workers per library keep the current step small, and an estimate is no
slower: on the Pi a chirp takes about 170 ms this way and 240 ms with four.

Import this module before anything that loads NumPy, OpenCV or PyTorch; the
libraries read these variables once, when they start. A value already set in
the environment is kept.
"""

from __future__ import annotations

import os

MAX_NUMERIC_THREADS = 2

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(_variable, str(MAX_NUMERIC_THREADS))
