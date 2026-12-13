# CLAUDE.md

Guidance for Claude Code when working in this repository. `README.md` is the full reference
for the hardware, the app and the inference report. `CoBas/Inference/README.md` covers the
inference package. This file covers what you need to run and change the code safely.

## What this is

CoBas is a contactless battery sensing prototype. It combines near-ultrasonic acoustic
signals, IWR6843AOP mmWave range-angle responses and MLX90642 thermal images to estimate the
state of charge of a lithium-ion battery. The repository holds the Raspberry Pi 5 touchscreen
app (Python, Tkinter), the `cobas_inference` package behind it, the training notebooks and
the signal processing tools.

This repository is a fork of `chess10kp/cobas` on GitHub. Work is committed and pushed to the
fork (`origin`), not to the upstream. The git root holds the README, the two launch scripts
and `Old Code/`. The current code is in the `CoBas/` subfolder.

## Commands

Run these from the git root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r "CoBas/requirements-lock.txt"   # exact tested versions
./run-cobas.sh                    # starts the Battery Reader app
./install-autostart.sh            # starts the app at desktop login; --remove undoes it
(cd CoBas/Inference && ../../.venv/bin/python -m cobas_inference inspect --model MODEL.pth)
```

- `CoBas/requirements-lock.txt` was made with `pip freeze` on Linux x86_64 with Python 3.14
  and PyTorch 2.12.0 built for CUDA 13.0. On another system, such as the Pi, follow "Setting
  up" in the README: a CPU build of PyTorch first, then `CoBas/requirements.txt` and
  `CoBas/Inference/requirements.txt`. `ffmpeg` and `gcc` must be on the system.
- Do not install the `requirements.txt` at the git root. It is an older file that pins
  `numpy~=2.2.6`; the lock file has `numpy==2.4.6`.
- `run-cobas.sh` expects the environment in `.venv` at the git root. `cobas_inference` runs
  from `CoBas/Inference`, so its Python is `../../.venv/bin/python`; the READMEs write
  `.venv/bin/python` there. The inference README documents the rest of the command line.
- There are no automated tests and no CI. The inference README says the tests were removed
  on 2026-11-09 and remain in the git history up to commit `eafcb25`.

## Where things are

The README's "What is in this repository" table lists every folder. The main ones:

- `CoBas/CoBas Battery Reader V1.0 App/`: the app. `CoBas_V1.py` is the entry point,
  `InferenceMode.py` and `LocalFileInference.py` are the inference screens,
  `AutomatedInference.py` runs one battery through every model and logs it, and
  `Camera/thermal_camera/` and `MMWave/` talk to the sensors.
- `CoBas/Inference/cobas_inference/`: model loading, preprocessing and the command line.
- `CoBas/Hardware/`: the thermal camera driver (`mlx90642-library/`), the Arduino Nano ESP32
  sketch, the udev rules and the standalone camera viewer.
- `CoBas/mmWave/`: radar configuration, raw I/Q logging and range-angle processing.
- `Old Code/`: code from the earlier papers. The current code does not use it.

## Things to know before changing code

- **The app is built for its hardware:** a Raspberry Pi 5 with a touch panel, the radar, the
  thermal camera, a USB speaker and a USB microphone. Local File Inference and the
  `cobas_inference` command line read files and need no sensor.
- **The inference models are not in the repository.** `CoBas/Inference/.gitignore` ignores
  `models/`. The installed models are the 16 regression checkpoints of 2026-12-12 (about
  45 MB each, one output neuron, `"task": "regression"`), trained on the "CoBas Mini Portable
  11 Batteries Indoor Lab 6 Positions" recordings. On 2026-12-13 they replaced the 16
  regression checkpoints of 2026-12-10, which are on Google Drive only. They go in
  `CoBas/Inference/models/<ratio folder>/` under the notebooks' `<notebook name>_Run_<time>.pth`
  names; the folder name is the fusion ratio, and the inference README's "Regression models"
  section lists them. The 16 older classifier checkpoints (`CoBas_..._model.pth`) were removed
  from the device on 2026-12-10; the code still loads one if its file is put back.
  The README says the models are not in the repository, but one training checkpoint is tracked:
  `CoBas/Machine Learning/Models/CoBas_Multimodal_Fusion_Model.pth` (46 MB). Do not add more.
- **The root `.gitignore` ignores `*.png`, `*.jpg`, `*.wav`, `*.pth`, `*.MOV`,
  `Captures/` and `Inference Logs/`.** Only `CoBas/Screenshots/` allows PNG files again. A new picture or recording
  anywhere else is not added by `git add` unless it is forced.
- **Leave no `__pycache__` behind.** `run-cobas.sh` exports `PYTHONDONTWRITEBYTECODE=1`. Set
  the same variable when you run Python by hand.
- **`import CpuLimits` must stay ahead of NumPy, OpenCV and PyTorch in `CoBas_V1.py`.** It
  holds them to two threads; four busy cores made the Pi's 5 V rail dip and reset the radar.
- **`cobas_inference/specs.py` is the single source of truth for each model's
  preprocessing.** The recipes were matched against the images the training notebooks saved.
- **Do not change the radar's chirp profile.** The inference README keeps it fixed so that
  new frames stay comparable with the recorded datasets.
- **The inference report is in two places**, the root README and
  `CoBas/Inference/INFERENCE_REPORT.md`. Keep the two copies the same, and do not change a
  measured figure without a new measurement.
- **The thermal driver is compiled at run time** with `gcc`. The app's
  `Camera/thermal_camera/mlx90642-library` is a symbolic link to
  `CoBas/Hardware/mlx90642-library`, the Melexis driver under the Apache License 2.0.
- **`Old Code/` and the notebooks have hard-coded absolute paths** from their authors'
  computers and from Google Colab. The datasets are not in the repository.
- **License.** The README ends with an "All rights reserved" notice for the Trustworthy AIoT
  Lab, University of Michigan-Dearborn. The only license file is the driver's.

## Writing style

The READMEs are written in plain, complete sentences and give dates and measured numbers.
Recent commit subjects are in the imperative and sentence case with no prefix, for example
"Read the thermal camera over USB: Arduino Nano ESP32 and MCP2221A paths". Older commits used
a dated prefix ("<DKA - August 20th 2026> Chirp saving bug fix."). Use the newer form.
