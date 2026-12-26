# CoBas Inference

On-device inference for the CoBas battery-level fusion models (ResNet-18 on a
fused mmWave + thermal + voice-reflection image). This package turns the files
the Battery Reader app writes for one chirp into the exact tensor each
checkpoint was trained on, runs the network, and reports the estimated battery
level. A classifier names one of eleven levels (0 %–100 % in 10 % steps); a
regression model gives the level as a number such as 57.3 % (see
[Regression models](#regression-models-2026-12-09)).

## Install (Raspberry Pi 5, app virtual environment)

```bash
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r "CoBas/Inference/requirements.txt"
```

Place checkpoints under `CoBas/Inference/models/<ratio folder>/<name>.pth`,
mirroring the Drive layout (for example
`models/1 - 1 - 1 Fusions/Three-Modal_Fusion_Regression_Model_Training_All_Datasets_Run_20261224T200828_253310Z.pth`).
The ratio folder is what tells the Thermal-Voice family its fusion weights; the
other families carry their weights inside the checkpoint. Every model is a
PyTorch checkpoint: `.pth`, or `.pt` under the same name. No other format is
loaded.

Since 2026-12-25 the installed models are the 16 `All_Datasets` regression
checkpoints of 2026-12-24 and 2026-12-25, under the names the notebooks gave
them (`<notebook name>_<training>_Run_<time>.pth`); see
[Checkpoints trained with all datasets](#checkpoints-trained-with-all-datasets-2026-12-25).
They replaced the 16 `With_6_Positions` checkpoints of 2026-12-18, which the
section dated 2026-12-18 below was measured with. Those had replaced the 16
regression checkpoints of 2026-12-12 (`<notebook name>_Run_<time>.pth`), which
the sections dated 2026-12-13 were measured with, and those the 16 of
2026-12-10, which the sections dated 2026-12-10 were measured with. The three
older sets are now on Google Drive only. The 16 classifier checkpoints of October (`CoBas_..._model.pth`, the ones
the older dated sections were measured with) were removed from the device on
2026-12-10. A classifier still loads if its file is put back in its ratio
folder.

## Command line

Run from `CoBas/Inference`:

```bash
.venv/bin/python -m cobas_inference inspect --model "models/1 - 1 - 1 Fusions/Three-Modal_Fusion_Regression_Model_Training_All_Datasets_Run_20261224T200828_253310Z.pth"
```

```bash
.venv/bin/python -m cobas_inference predict --model MODEL.pth --mmwave frame_000001.jpg --thermal Thermal_Image_100_Percent_Position_1_001.png --voice CoBas_V1_PulseVoice_..._Position_1_001.wav
```

```bash
.venv/bin/python -m cobas_inference replay --model MODEL.pth "/home/tailab/Datasets/CoBas/10 Battery 4 Positions Outside Dataset" --csv replay.csv
```

`replay` walks `<N>_Percent_Battery/Session_*/` folders, pairs the k-th thermal
frame and voice recording of each position with the matching global mmWave
frame (exactly as the training notebooks paired them), prints a per-session
vote and per-chirp accuracy when the folder name carries the label, and can
write every prediction to CSV.

```bash
.venv/bin/python -m cobas_inference replay --as-files --model "models/Standalone/CoBas_thermal_model.pth" "/home/tailab/Datasets/CoBas/10 Battery 4 Positions Outside Dataset"
```

`--as-files` runs the same walk through the Local File Inference recipe: one
file per chirp, opened as that screen opens it. A standalone model opens the
saved file itself (the thermal frame, the mmWave frame or the voice
recording); a session holds no ready-made picture for a fusion model, so its
fused image is written to a PNG first and that file is opened.

```bash
.venv/bin/python -m cobas_inference build-latest-dataset "/home/tailab/Datasets/CoBas/10 Battery 4 Positions Outside Dataset" "/home/tailab/Datasets/CoBas/CoBas Latest Dataset"
```

```bash
.venv/bin/python -m cobas_inference check-latest-dataset "/home/tailab/Datasets/CoBas/CoBas Latest Dataset"
```

`build-latest-dataset` writes a small dataset of ready-to-open files: for
every checkpoint under `models/`, ten files per battery level (110 per
model), laid out as `<models sub-folder>/<model name>/<N>_Percent_Battery/`,
for example `Standalone/CoBas Thermal Model/60_Percent_Battery/`. Each file
is what that model takes in Local File Inference: an unchanged copy of the
saved thermal frame, mmWave frame or voice recording for the standalone
models, and the image fused with that checkpoint's own weights for a fusion
model. Every model gets the same chirps, spread evenly over each level's
recordings, and `manifest.csv` lists the source files. `check-latest-dataset`
classifies every file with its own model and reports the misses.

```bash
.venv/bin/python -m cobas_inference thermal-reference "/home/tailab/Datasets/CoBas/CoBas Mini Portable 11 Batteries 10 Positions with Mixed Order Dataset/CoBas Thermal Image Dataset" --model "models/Standalone/Thermal_Image_Regression_Model_Training_With_6_Positions_Run_20261218T001914_458870Z.pth" --session 4
```

`thermal-reference` is for the thermal standalone model of 2026-12-18, which
compares every frame with the average of a session (see "Checkpoints of the
ten-position recordings") and is given that average in a file. It averages the
thermal frames under a folder, all battery levels together, and writes
`thermal_session_average.json` beside the model. `--session 4` takes only the
files named `Session_4_...`. A thermal model of 2026-12-24 on carries its
reference in its checkpoint and needs no file (see "Checkpoints trained with
all datasets"): the command refuses to write one for it, and `inspect` prints
what a model will be compared with.

## Python API

```python
from cobas_inference import Predictor
from cobas_inference.session import discover_session

predictor = Predictor.from_model("models/1 - 1 - 1 Fusions/Three-Modal_Fusion_Regression_Model_Training_All_Datasets_Run_20261224T200828_253310Z.pth")
combined = predictor.new_aggregator()   # a vote for a classifier, the mean for a regression model
for chirp in discover_session("Captures/100_Percent_Battery/Session_..."):
    prediction = predictor.predict_triplet(chirp)   # needs the modalities the model uses
    combined.add(prediction)
print(combined.result().text, combined.consistency())
```

Every answer has `label` (the level, such as `50%`), `text` (what to show:
`50%` from a classifier, `47.3%` from a regression model) and `percent`.

## Inference Mode in the Battery Reader app

The app (`run-cobas.sh`) now asks at startup whether to run in **Data
Collection** (unchanged: labelled sessions for training) or **Inference**.
Set `COBAS_APP_MODE=collect` or `COBAS_APP_MODE=infer` to skip the question,
for example on a kiosk. In Inference Mode:

- no battery percentage is asked; the chirp is captured into a temporary
  `Captures/Inference/` session that is deleted as soon as the estimate is done
  (no sensor input from an inference run stays on disk);
- the "Inference setup" tab has a model picker (checkpoints under
  `CoBas/Inference/models`, or `COBAS_MODELS_DIR`) and "Chirps per estimate"
  (default 1). The equal-weight three-modal model is pre-selected and loads in
  the background;
- "Start Estimate" runs the normal chirp capture; as each chirp's thermal,
  mmWave and voice files land they are run through the model and the footer
  shows only "Battery Level: N%" (no confidence or breakdown on screen); a
  regression model shows the number to one decimal, "Battery Level: 57.3%".
  The setup tab holds the model, the chirps per estimate and the thermal
  display controls. Several chirps are combined by averaging log-probabilities
  for a classifier and by their mean for a regression model;
- results are shown on screen only; no prediction file is written unless a
  ground truth is set (below).

#### Ground truth and the match log

To check a model against a battery whose level is known, tap "Ground truth" on
the "Inference setup" tab (between the model and the chirps per estimate) and
pick the real level: 0%, 10%, ... 100%, or None to turn it off. It stays set
for the following estimates until it is changed.

With a ground truth set, every session writes
`Inference Logs/inference_matches_<session name>.txt` beside `Captures` in the
app folder, where the session name is the capture folder's name
(`Session_<date>_<time>_<id>`). A chirp matches when its own estimate equals
the ground truth. The file gives the model, the ground truth, the chirps
requested and estimated, how many matched, the combined estimate of all
chirps, and one line per chirp. Since 2026-12-18 it also gives the latency of
the session: the time from the start of the sensor run to the estimate, with
the time a chirp took to prepare and the time the network took. Since
2026-12-25 it also counts the chirps within ±10%: those whose level is the
ground truth or the level next to it ("Within ±10%" under Automated Real World
Inference below says how it is counted).

```
CoBas inference matches
Session: Session_20261209_191502_ab12cd34
Date: 2026-12-09 19:15:02
Model: 1 - 1 - 1 Fusions · mmWave + Thermal + Voice (pth)
Ground truth: 10%
Chirps requested: 3
Chirps estimated: 3
Chirps matching ground truth: 2 of 3 (67%)
Chirps within ±10% of ground truth: 3 of 3 (100%)
Final estimate (all chirps combined): 10% (match)
A chirp is within ±10% when the level it names is the ground truth or the level next to it.

Chirp  Estimate  Confidence  Match  ±10%
1      10%       82%         yes    yes
2      20%       51%         no     yes
3      10%       77%         yes    yes
```

With a regression model a chirp matches when the battery level nearest to its
estimate is the ground truth, which is how the training notebooks count
accuracy. The file then also gives the mean absolute error, and each chirp's
line shows the estimate, its nearest level and its error in percentage points:

```
Chirps matching ground truth: 3 of 3 (100%)
Chirps within ±10% of ground truth: 3 of 3 (100%)
Mean absolute error: 2.2 percentage points
Final estimate (mean of all chirps): 47.8%, nearest level 50% (match)
A chirp matches when the battery level nearest to its estimate is the ground truth.
It is within ±10% when that level is the ground truth or the level next to it.

Chirp  Estimate  Nearest  Error  Match  ±10%
1      47.8%     50%      2.2    yes    yes
2      47.7%     50%      2.3    yes    yes
3      47.8%     50%      2.2    yes    yes
```

A chirp that could not be estimated (a missing radar frame, for example) is
listed with the reason and counted as not matched and not within ±10%. A
stopped session logs the chirps that ran; a session in which no chirp ran
writes no file. The status line shows the count of matches after each session.
`Inference Logs/` is ignored by git.

The app side lives in `CoBas Battery Reader V1.0 App/InferenceMode.py`; the
capture, pulse and sensor code is untouched.

#### Automated Real World Inference (2026-12-10)

The "Inference setup" tab has a button, "Automated Real World Inference: Off".
It takes one battery of known level through every model with no further taps:

1. Tapping the button turns the option on and opens a dialog that asks for the
   **battery level** (0%, 10%, ... 100%) and the **chirps per model** (1 to 50,
   10 by default). The dialog shows what that comes to, for example
   "16 models × 10 chirps = 160 chirps for this battery, about 6 min."
   Cancel turns the option off again.
2. Start runs a live estimate with each model in turn, through the same
   capture path as "Start Estimate". Every model gets its own chirps. The
   status line reads "Auto 3/16: Position 1/1, chirp 4/10" and the button
   shows "3/16".
3. When the last model has finished, the results are written to
   `Inference Logs` and a question asks "Repeat with another battery?". Yes
   opens the dialog again; No turns the option off until it is tapped again.

**Models.** One model runs for every model type and fusion ratio: its newest
regression checkpoint, or its classifier where there is none
(`AutomatedInference.automated_models`). The 16 that run have been the
regression models of 2026-12-10 until 2026-12-13, those of 2026-12-12 until
2026-12-18, the `With_6_Positions` models of 2026-12-18 until 2026-12-25, and
the `All_Datasets` models of 2026-12-24 and 25 since.

**Inputs.** Every model reads its own inputs: one, two or all three of the
mmWave frame, the thermal frame and the voice recording. Before a model reads a
chirp, `preprocess.check_inputs` (also `Predictor.check_inputs`) compares the
chirp's files with what that model was trained on. This now runs for every live
estimate, not only for an automated run.

- It refuses a chirp the model cannot use: an input the model reads is missing,
  a picture cannot be opened, a frame is far too large for the mmWave
  standalone (which runs at the frame's own size), or a recording is sampled
  too low for the 17.5–20 kHz band. The chirp is logged as "no estimate" with
  the reason.
- It notes a difference the model still runs with: a frame that is not 724×256
  (mmWave) or 640×480 (thermal), a recording that is not at 48,000 Hz or not
  2 s long. These sizes are in `specs.py`.
- What the model was given is written beside its estimates, for example
  "mmWave 724x256, thermal 640x480, voice 48000 Hz 2.00 s".

**The log.** One battery writes two files to `Inference Logs`:
`automated_inference_<level>_Percent_<date>_<time>.txt` and a `.csv` of the
same name with one row per chirp. The text file starts like this:

```
CoBas automated real world inference
Date: 2026-12-10 13:14:07
Battery level: 50%
Chirps per model: 10
Models: 16 (the newest checkpoint of every model type and fusion ratio)
Chirps requested: 160
Chirps estimated: 160
Chirps right: 63 of 160 (39%)
Outcome: every model ran
Duration: 5 min 56 s

Models folder      Model                     Kind         Chirps  Right  Estimate  Mean error  Largest
1 - 1 - 1 Fusions  mmWave + Thermal + Voice  Regression    10/10     10     50.2%         1.5      4.2
1 - 1 - 2 Fusions  mmWave + Thermal + Voice  Regression    10/10      9     52.6%         2.6      6.7
```

After the table every model has its own block: the checkpoint, what it reads,
the inputs it received, any note or problem, and one line per chirp with the
estimate, the nearest level, the error and whether it was right. A regression
model's chirp is right when the battery level nearest to its estimate is the
level that was entered; a classifier's when it names that level. "Estimate" is
the mean of a regression model's chirps, or a classifier's vote.

**Latency (2026-12-18).** The logs carry three latencies. Each counts from the
start of a model's sensor run, the moment the app starts the radar and the
thermal feed for that model, to the model's estimate.

- **Per model run.** The time until the model's last chirp was estimated, which
  is when its estimate is complete. It is the "Latency" column of the table.
  Every model's block repeats it and adds the model's own time: per chirp,
  preparing the inputs and running the network apart, and how long the model
  took to load. The lines of the chirps give each chirp's latency from the
  same start.
- **Per battery.** "Average latency per model run" at the head of the
  battery's log is the mean over its model runs.
- **Per session.** A session runs from turning the option on to turning it
  off, over as many batteries as are repeated. When it ends the app writes
  `automated_inference_session_<date>_<time>.txt` and a `.csv` of the same
  name: the latency averaged over all model runs of the session, and one line
  per battery with its own average and the name of its log. The status line
  then reads, for example, "Auto session: 2 batteries, latency 5.2 s. Log
  saved."

The head of a battery's log also gives the conditions it was measured under:
the processor's temperature at the start and at the end, the number of threads
the model ran on, what the Pi was holding back for at the end (under-voltage,
a frequency cap, throttling or its soft temperature limit, and whether any of
them has occurred since it started), and the memory the app holds, with the
most it has held since it started.

```
Average latency per model run: 3.3 s (16 model runs)
Processor: 64.5 °C at the start, 69.4 °C at the end; 2 threads for the model; held back at the end: none (since the Pi started: frequency capped, throttled, soft temperature limit)
Memory: the app holds 758 MB, 808 MB at most since it started

Models folder      Model                     Kind         Chirps  Right  Estimate  Mean error  Largest   Latency
1 - 1 - 1 Fusions  mmWave + Thermal + Voice  Regression      1/1      1     47.8%         2.2      2.2     4.9 s
1 - 1 - 2 Fusions  mmWave + Thermal + Voice  Regression      1/1      0     62.5%        12.5     12.5     3.2 s

[15] Standalone · Thermal only · Regression
Latency: 3.0 s from the start of the sensor run to the estimate
Model's own time: per chirp, preparing the inputs 7 ms, network 142 ms; loading the model took 0.4 s
```

The battery's `.csv` has five more columns at its end: `latency_seconds`,
`preprocessing_ms` and `network_ms` for the chirp, and
`model_run_latency_seconds` and `model_load_seconds` for its model run. The
session's `.csv` gives every battery's `cpu_celsius_start`, `cpu_celsius_end`,
`throttled` (the Pi's flags), `app_memory_mb` and `app_memory_peak_mb`.

Measured on the device that day with one chirp per model: the 16 model runs
took 3.0 to 3.5 s each from the start of the sensors to the estimate, except
the first, which took 4.9 s because its first chirp also loads the audio
libraries (1.7 s, counted as preparing the inputs). The battery's average was
3.3 s. Preparing the inputs took 5 to 42 ms a chirp and the network 117 to
165 ms, or 464 ms for the mmWave standalone, which runs on the radar frame at
its full size. A model loaded in 0.4 s. The app held 758 MB, 808 MB at most,
and the processor went from 64.5 to 69.4 °C. With two chirps per model a run
took 5.0 to 5.4 s.

**Within ±10% (2026-12-25).** Beside the chirps a model got right, the logs
count the chirps within ±10%: those whose nearest battery level is the
battery's own level or the one next to it. It is the second measure of the
training notebooks ("Accuracy within ±10%" beside "Exact accuracy"), and like
the first it goes by the level nearest to the estimate, not by the estimate
itself: for a 50 % battery an estimate of 64.9 % counts, because its nearest
level is 60 %, and one of 65.1 % does not. A classifier's chirp counts when
the level it names is the battery's or the one next to it. Guessing one of the
eleven levels is right for 9.1 % of the chirps and within ±10% for 25.6 %.

- A battery's log gives "Chirps within ±10%" under "Chirps right", a "±10%"
  column beside "Right" in the table of the models, and yes or no in the line
  of every chirp. Its `.csv` has `within_10` as its last column.
- A session's log gives "Within ±10%" for every battery beside "Chirps right",
  and its `.csv` has `chirps_within_10` as its last column.
- The match log of an estimate with a ground truth counts "Chirps within ±10%
  of ground truth" and marks every chirp. Its final estimate reads "no match,
  within ±10%" when only that holds.

The screen shows what it showed before; the count is in the logs only
(`InferenceMode.within_ten`). The lines below are from a run on the device on
2026-12-25 with one chirp per model. The level entered was a stand-in for a
battery whose charge was not known, so the counts show the format and say
nothing about the models:

```
Chirps estimated: 16
Chirps right: 6 of 16 (38%)
Chirps within ±10%: 13 of 16 (81%)

A chirp is within ±10% when that level is 40% to 60%: the battery's level or the one next to it.

Models folder      Model                     Kind         Chirps  Right   ±10%  Estimate  Mean error  Largest   Latency
1 - 1 - 1 Fusions  mmWave + Thermal + Voice  Regression      1/1      1      1     54.8%         4.8      4.8     5.3 s
1 - 1 - 2 Fusions  mmWave + Thermal + Voice  Regression      1/1      0      1     62.6%        12.6     12.6     3.2 s

[2] 1 - 1 - 2 Fusions · mmWave + Thermal + Voice · Regression
Chirp  Estimate  Nearest  Error  Right  ±10%   Latency
1      62.6%     60%      12.6   no     yes    3.2 s
```

**Stopping.** While a run is going the footer button reads "Stop Automated".
It ends the battery's run, not only the current model: the log is written with
what was estimated so far and says "ended early: stopped by the operator at
model N of 16", and the repeat question follows. Tapping the option's own
button during a run asks whether to stop and turn the option off; then no
repeat question follows. A model whose session gave no estimate at all (a
sensor that did not start) is tried once more; if it fails again the run ends
there and the log says why. During a run the model, the ground truth and the
chirp count are locked, and they come back as the operator left them
afterwards. No ground-truth match log is written for an automated run; its own
log replaces it. The sensor inputs are deleted after every model, as for any
estimate.

**Small panels.** On the 3.5-inch panel every dialog now covers the whole
screen. Before, a dialog was a little smaller than the panel, and the buttons
of the screen behind showed cut in half around it (a strip of the Start button
under a dialog's own Yes button, for example). The status lines of an automated
run are kept to one line of the panel.

Checked on the Raspberry Pi on 2026-12-10 with the radar, the thermal camera,
the speaker and the microphone:

- **A default battery.** 10 chirps for each of the 16 models: 160 of 160 chirps
  estimated in 5 min 56 s, 22.3 s per model, and every chirp passed the input
  check with no note. That is the run in the example above. The level entered
  for it was a stand-in, because the level of the battery on the bench was not
  known; the run shows that the option works, not how accurate the models are.
- **One chirp per model.** 16 of 16 estimated in 1 min 10 s.
- **Stopping.** "Stop Automated" during the second model wrote a log with the
  first model's chirps and asked to repeat. Turning the option off during a run
  wrote the log and asked nothing. Cancel in the dialog turned the option off.
  The operator's model and chirp count were restored each time.
- **An ordinary estimate** with a ground truth still wrote its own match log.
- **Layout.** A script measured every button on 15 screens in portrait
  (320×480) and again in landscape (480×320): the four tabs, the option's
  dialog and its keypad, the repeat question, the model picker, the ground
  truth dialog, and the live, between-models and setup screens during a real
  run. No button was off the panel, cut by its frame, overlapping another or
  narrower than its text, and every dialog covered the panel.

The option lives in `CoBas Battery Reader V1.0 App/AutomatedInference.py`.

### Local File Inference

Inference Mode also has a **Local File Inference** tab that estimates the
battery level of one file already on disk: a picture or a voice recording. No
chirp is played and no sensor is read.

- "Open File" opens a touch file browser: folders first, then pictures (PNG,
  JPG, BMP) and voice recordings (WAV, FLAC); tap a folder to enter it and a
  file to open it, and tap "Page N / M" for a keypad to jump in a long folder.
  It starts in `~/Datasets` (or `COBAS_DATASETS_DIR`) and reopens where the
  last file came from.
- The file is classified in the background and the result appears under the
  picture as "Battery Level: N%". Nothing is written to disk.
- A voice recording is converted to its spectrogram first, by the voice
  standalone's own recipe, and the spectrogram is shown where a picture would
  be. Only the voice standalone can read a recording; with any other model the
  tab says so and gives no estimate.
- The tab has its own model button (the thermal standalone model by default),
  independent of the model used for live estimates. Changing the model
  re-runs the open file.
- The live-capture footer is hidden on this tab so the picture has the room;
  it stays while a live estimate is running, and a file cannot be opened
  until that estimate has finished.

What to open for each model:

| Model | Open |
|---|---|
| Thermal standalone | a thermal camera image (`Thermal Frames/*.png`) |
| mmWave standalone | a mmWave range-angle frame (`mmWave Frames/*.jpg`) |
| Voice standalone | a voice recording (`Voices/*.wav`), or a magma spectrogram image as its notebook saved it |
| Fusion models | the already fused image (256×256; another size is resized to it) |

A picture is not checked against the model: a thermal image given to the
mmWave model still produces a number, so the tab names what the selected model
expects. Two things are refused: a voice recording with a model other than the
voice standalone, and a picture far larger than a radar frame for the mmWave
standalone, which runs at the picture's own size. Only lossless recordings are
listed; a lossy copy (OGG, MP3) loses the 17.5–20 kHz band the model reads.

The screen lives in `CoBas Battery Reader V1.0 App/LocalFileInference.py`; the
recipe is `preprocess.file_model_input`, also available as
`Predictor.predict_file(path)`.

### Reliability fixes (2026-11-09)

A review of the whole app found these defects. The first four, the frozen
loop and the swallowed thermal error were reproduced against the old code and
checked against the new code, using the app's real capture, abort and export
routines with stand-in sensors. The thermal start retry was checked with a
stand-in sensor and the real one, the settings carry-over and the folder
clean-up on the real app, and the model-load message by reading only. Both
modes were then run on the real sensors: live estimates, and a Data Collection
capture of 4 chirps over 2 positions that saved 4 recordings, 4 thermal frames
and 4 radar frames.

- **Thermal files of a finished position were deleted.** Stopping or aborting
  before the next position started recording removed the previous position's
  thermal video and logs, and the export then failed. The same happened to
  files kept after a failed export. Cleanup now touches only the position that
  made the recording.
- **A stopped chirp left a partial voice recording in the saved dataset.**
  Recordings (and radar frames) that belong to no saved chirp are now removed
  when the capture is saved.
- **A sensor failure in a later position blocked saving the finished ones.**
  The failed position's chirps were still counted, so the export stopped with
  "Expected N mmWave frames". They are now dropped and the finished positions
  are saved.
- **A failed estimate looked like a successful one.** The reason was replaced
  by "Ready" and the read-out stayed at "…". The reason now stays on screen
  and the read-out returns to "—".
- **A model that failed to load said "still loading" for ever.** It now says
  the model could not be loaded.
- **One error could freeze the app.** An exception in any handler stopped the
  loop that delivers every sensor and worker result, leaving "Saving…" stuck
  with Close refused. Both polling loops now keep running.
- **The thermal sensor sometimes failed to start.** The driver allows the
  first frame only 200 ms beyond the frame period; when it took longer the
  capture stopped with "Thermal recording could not start" (seen on 3 of 7
  starts in one test series). The start is now retried up to three times, and
  if it still fails the message gives the camera's own reason. A thermal
  error raised while a recording starts also stops the capture now instead of
  leaving a frozen frame.
- **Relaunching for the next battery reset every setting.** Chirp count,
  positions, thermal range and colour mode, microphone and speaker now carry
  over to the relaunch.
- **Empty folders were left behind.** An attempt that saved nothing no longer
  leaves an empty `Session_…` folder, and Inference Mode no longer leaves an
  empty `Captures` folder. The launcher also stops Python writing
  `__pycache__` folders.

Known and left as it is: thermal Minimum/Maximum take effect only after
"Apply".

### Radar fixes (2026-12-01)

The report was "the mmWave shuts down in the middle of the chirps". It
reproduced on the Pi in Inference Mode: five estimates out of five stopped
between chirp 2 and chirp 16 with "device reports readiness to read but
returned no data". Each time the kernel logged `usb 1-1: USB disconnect` for
the radar's CP2105, and the sensor came back unconfigured, so the whole radar
board had reset. The Pi reports a 3 A supply (USB ports limited to 600 mA in
total) and logged `Undervoltage detected!` during model runs. Radar alone,
radar with the speaker, and radar with four busy Python loops never reset it;
PyTorch running on all four cores did, 15 times in a minute at worst. The
fault comes and goes: later the same day the same load did not reset it.

- **A radar reset ended the capture.** The driver now reopens both ports,
  sends the configuration again and carries on, for a dropped USB link and
  for a sensor that goes quiet (no data for 1.5 s). Chirps that finished
  during the gap get the first frames after it, and frame numbers keep
  increasing across the restart. Six resets within a minute stop the capture
  with advice about power. Checked on the real app with injected faults: a
  20-chirp capture with a stall and a link drop saved 20 of 20 chirps, and a
  12-chirp, 3-position capture with both faults during the reposition dialog
  saved 12 of 12. Checked on two real resets as well: with the thread limit
  below switched off, two 40-chirp estimates each lost the radar once, had it
  back 1.2 s later and finished with 40 of 40 chirps.
- **The model run caused the reset.** NumPy, OpenCV, PyTorch and the thermal
  video's `ffmpeg` are held to two threads (`CpuLimits.py`). Peak core current
  fell from about 9 A to 6.5 A and a chirp takes about 170 ms instead of
  240 ms. Five 40-chirp estimates with the limit ran without a USB disconnect
  in the kernel log; the next two, without it, had one each.
- **A busy app lost radar frames.** One thread both read the port and
  processed frames; a 0.65 s stall lost three frames to the kernel's 4 KiB
  serial buffer. The port now has its own reader thread.
- **Lost bytes produced a corrupted frame.** A packet shortened in transit was
  decoded with shifted samples and the next frame was lost. Such a packet is
  now dropped and the next one kept (checked with synthetic packets against
  the old and the new parser).
- **A silent radar looked configured.** A radar that answered nothing was
  reported about 70 seconds later as "no frames", and a command the firmware
  does not know was taken as accepted. Both now fail at once, the first within
  5 seconds, naming the command.
- **Notices to the screen could be dropped.** The queue to the UI kept 32
  events and dropped the oldest, which could be "ready" or the error. It now
  keeps every notice and only the newest frame.
- **Smaller ones.** A stale frame from a sensor left running could count as
  the new stream's first frame; the smoothing was reset from the UI thread
  while the capture thread might be using it; frames saved before a radar
  failure got no reference image; "stopped during capture" blamed the
  firmware whatever the cause; `send_config.py` cut slow replies short.

Not changed: the radar's chirp profile, so frames are comparable with the
datasets already recorded.

## Screenshots

Captured on the Pi's 800×480 touchscreen (`CoBas/Screenshots/`):

| | |
|---|---|
| `1.png` startup mode chooser | `2.png` Data Collection: capture setup |
| `3.png` Data Collection: live sensors (idle) | `4.png` Data Collection: system tab |
| `5.png` Inference setup with the model loaded | `6.png` model picker for live estimates (all models are `.pth` checkpoints) |
| `7.png` live sensors during a real chirp | `8.png` result after that chirp: "Battery Level: N%" |
| `9.png` Local File Inference: a 60 % thermal image read by the thermal model | `10.png` file browser: thermal images of one battery level |
| `11.png` Local File Inference: nothing opened yet | `12.png` Local File Inference: model picker, standalone models first |
| `13.png` file browser: the CoBas Latest Dataset's sub-folders | `14.png` file browser: the standalone model folders |
| `15.png` file browser: voice recordings of one battery level | `16.png` a 40 % mmWave frame read by the mmWave model |
| `17.png` a 30 % voice recording converted to its spectrogram and read by the voice model | `18.png` a 60 % fused image read by the three-modal 1-1-1 model |
| `19.png` a photo the mmWave model refuses as too large | `20.png` a voice recording with a model that cannot read it |
| `21.png` a voice recording while it is being converted | |

Screenshots 5 to 21 were retaken on 2026-11-09 with the final code; 7 and 8
are a real chirp through the radar, thermal camera, speaker and microphone,
and 9 to 18 and 20 to 21 use files from the CoBas Latest Dataset. Screenshots
5 to 8 were taken again after the models became `.pth` only.

## Model families and their recipes

| Checkpoint | Inputs | Fusion | Tensor |
|---|---|---|---|
| `CoBas_mmwave_thermal_voice_fusion_model.pth` | mmWave, thermal, voice | per-image min-max, weighted mean | ImageNet normalization |
| `CoBas_mmwave_thermal_fusion_model.pth` | mmWave, thermal | /255, weighted mean | 0–1 only |
| `CoBas_mmwave_and_voice_fusion_model.pth` | mmWave, voice | raw 0–255 mean | 0–1 only |
| `CoBas_thermal_and_voice_model.pth` | thermal, voice | raw 0–255 mean (thermal via a 224 crop) | 0–1 only |
| `Standalone/CoBas_thermal_model.pth` | thermal | none (resize 256, crop 224) | 0–1 only |
| `Standalone/Thermal_Image_Regression_Model_Training_<training>_Run_<time>.pth` (2026-12-18 on) | thermal | none (the battery's temperatures from the frame's colors, minus a reference average: a session's, or since 2026-12-24 the one in the checkpoint) | −1 to 1 °C scaled to 0–1, enlarged to 224×224 |
| `Standalone/CoBas_mmWave_model.pth` | mmWave | none (the raw 724×256 frame, no resize) | 0–1 only |
| `Standalone/CoBas_voice_reflection_recognition_model.pth` | voice | none (magma-coloured spectrogram, resized to 224×224) | 0–1 only |

The three standalone checkpoints on Drive sit under "CoBas Portable 11
Batteries Outside with Random Positions Model/Standalone", but their training
run metadata shows they were trained on the same "4 Positions" dataset as the
fusion models (the notebooks' output path was updated after that run).

`cobas_inference/specs.py` is the single source of truth for these recipes.
They were proved against images the training notebooks saved on Drive: every
resize, the floor-quantized spectrogram and all fusion arithmetic match byte
for byte, and the round-to-nearest spectrograms match to within one grey level
on 8 of 65,536 pixels (a last-bit floating-point difference between the Colab
and Raspberry Pi FFT stacks).

The automated tests and their sample chirp were removed from the repository on
2026-11-09 (they last passed, 53 of 53 for the recipes and the engine, against
this code that day). They remain in the git history up to commit `eafcb25`
under `CoBas/Inference/tests`.

## Regression models (2026-12-09)

The notebooks in the Drive folder "Regression-Based Learning" train the same
seven model families as a regression: ResNet-18 with ONE linear output neuron
and no softmax, trained with a mean squared error loss on the battery level
scaled from 0–100 % to 0–1. The app and this package load those checkpoints
beside the classifiers. Nothing has to be set: the checkpoint says what it is.

What was read from the notebooks on 2026-12-09 (all sixteen share this code;
seven were read in full, one per family):

- **Inputs.** Every family prepares its images exactly as its classifier does,
  so the recipes in the table above apply unchanged.
- **File name.** The best model is saved as
  `<notebook name, spaces as underscores>_Run_<UTC time>.pth`. The name decides
  the family; the folder decides the fusion ratio as before.

| File name starts with | Family |
|---|---|
| `Three-Modal_Fusion_Regression_Model_Training` | mmWave + thermal + voice |
| `mmWave_-_Thermal_Fusion_Regression_Model_Training` | mmWave + thermal |
| `mmWave_-_Voice_Reflection_Fusion_Regression_Model_Training` | mmWave + voice |
| `Thermal_-_Voice_Reflection_Fusion_Regression_Model_Training` | thermal + voice |
| `Thermal_Image_Regression_Model_Training` | thermal |
| `mmWave_Recognition_Regression_Model_Training` | mmWave |
| `Voice_Reflection_Recognition_Regression_Model_Training` | voice |

- **Checkpoint fields.** Besides `model_state_dict` the notebooks store
  `"task": "regression"`, `output_neurons` (1), `percent_scale` (100.0),
  `clip_range_percent` ((0.0, 100.0)), `level_values` and `level_names`.
  `model.head_from_checkpoint` reads them. A checkpoint with one output neuron
  and no `task` field is also taken as a regression model, with those values.
- **Estimate.** Output × `percent_scale`, clipped to the clip range: the
  notebooks' `to_percent`. It is shown to one decimal, as the notebooks print
  it. Several chirps of one battery are combined by their mean.
- **Accuracy.** The notebooks count a prediction as correct when the nearest
  battery level is the true one. The match log, `replay` and
  `LevelEstimate.label` use the same rule; `replay` also reports the mean
  absolute error.

To install a trained model, copy the `.pth` from Drive
(`Models/<dataset> Model/Regressional Learning/<ratio folder>/`) into the
folder of the same ratio under `CoBas/Inference/models`, for example
`models/Standalone/` or `models/1 - 1 Fusions/`. Copying the whole
"Regressional Learning" folder into `models` works too: models are found in
subfolders, and the ratio is read from the folder that holds the file. Keep
the file name.

In the app a regression model is listed with "Regression" and the local time
of its training run, and its button reads "· Regr.". When the
"1 - 1 - 1 Fusions" folder holds a three-modal regression model, the newest
one is pre-selected at start instead of the classifier. Local File Inference
pre-selects the newest thermal regression model in the same way (since
2026-12-10; before, it started on the thermal classifier). On a portrait panel
the model picker shows five models per page instead of three, so the 32
models installed at the time took 7 pages instead of 11. The 16 classifiers
were removed from the device later that day; the 16 regression models take 4
pages.

Checked on the Raspberry Pi on 2026-12-09 with seven stand-in checkpoints
written in the notebooks' save format (an untrained ResNet-18, so this proves
loading, input preparation, decoding and the screens, not accuracy):

- every family loaded as a regression model, and its estimate for real files
  of the December 9 dataset equalled the notebook's own arithmetic on the same
  tensor to within 0.0001 percentage points;
- one chirp took about 0.2 s on one core, and 0.6 s for the mmWave standalone,
  which runs on the 724×256 frame;
- live sessions on the touch panel with a three-modal and an mmWave regression
  model showed "Battery Level: 47.8%" and wrote the match log above, and a
  classifier session beside them behaved as before;
- Local File Inference showed "Battery Level: 47.3%" for a thermal frame.

The trained checkpoints were not run that day: three existed on Drive that
evening (mmWave, thermal and voice standalone), under exactly the file names
above.

### Trained checkpoints (2026-12-10)

These 16 checkpoints were replaced on 2026-12-13 (see
[Checkpoints of the six-position recordings](#checkpoints-of-the-six-position-recordings-2026-12-13)).
This section and the two after it are the record of them.

The 16 trained regression checkpoints (one per classifier, 684 MB together)
were downloaded on 2026-12-10 from the Drive folder "Regressional Learning"
and placed in the ratio folders under `models`, beside the classifiers. All 16
load with `torch.load(..., weights_only=True)`, say `"task": "regression"` and
have one output neuron. They were trained on the "CoBas Mini Portable 11
Batteries 4 Positions" dataset of 2026-12-09, which was the dataset on the Pi
at the time. Since 2026-12-11 the Pi holds the "CoBas Mini Portable 11
Batteries Indoor Lab 6 Positions" recording instead, and the 4-position
dataset is on Google Drive only. The figures below were measured on
2026-12-10 with the 4-position dataset.

Each model read 11 files of that dataset, one chirp per battery level (level
number `i` of 0 to 10 takes position `(i mod 4) + 1`, chirp `3 + 2i`), through
`Predictor.predict_paths`, on one core. "Validation error" is the mean absolute
error the notebook stored in the checkpoint (`best_val_mae`); the other columns
were measured here, in percentage points.

| Models sub-folder | Model | Validation error | Mean error, 11 files | Largest error | Nearest level right |
|---|---|---|---|---|---|
| Standalone | mmWave | 1.30 | 1.69 | 4.4 | 11 of 11 |
| Standalone | Thermal | 13.79 | 9.08 | 26.7 | 5 of 11 |
| Standalone | Voice | 10.83 | 5.35 | 17.8 | 6 of 11 |
| 1 - 1 Fusions | mmWave + Thermal | 1.74 | 0.57 | 1.6 | 11 of 11 |
| 1 - 1 Fusions | mmWave + Voice | 1.93 | 1.76 | 5.0 | 10 of 11 |
| 1 - 1 Fusions | Thermal + Voice | 11.60 | 3.56 | 14.8 | 8 of 11 |
| 1 - 2 Fusions | mmWave + Thermal | 2.65 | 1.33 | 3.0 | 11 of 11 |
| 1 - 2 Fusions | mmWave + Voice | 2.20 | 1.47 | 3.1 | 11 of 11 |
| 1 - 2 Fusions | Thermal + Voice | 11.08 | 4.09 | 13.1 | 8 of 11 |
| 2 - 1 Fusions | mmWave + Thermal | 1.41 | 1.05 | 3.5 | 11 of 11 |
| 2 - 1 Fusions | mmWave + Voice | 1.92 | 1.04 | 2.2 | 11 of 11 |
| 2 - 1 Fusions | Thermal + Voice | 10.88 | 3.72 | 15.3 | 9 of 11 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 2.37 | 0.91 | 1.8 | 11 of 11 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 2.59 | 1.60 | 4.6 | 11 of 11 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 2.35 | 1.43 | 3.0 | 11 of 11 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 1.98 | 0.96 | 2.0 | 11 of 11 |
| | **All 16 models** | | | | **156 of 176 (88.6 %)** |

Every model's error on these files is at or below its validation error, apart
from the mmWave standalone (1.69 against 1.30), so the app prepares the inputs
the way the notebooks did. The five models without mmWave (thermal, voice and
the three Thermal + Voice ratios) are the weak ones, in the notebooks' own
validation figures as well; they account for all but one of the 20 files whose
nearest level was wrong. About 70 % of
the dataset is the training split and many of its mmWave frames are copies of
one another, so these figures show that the app runs the models as trained.
They do not show how the models do on a new recording day. One chirp took
about 0.2 s on one core, and 0.63 s for the mmWave standalone.

Two recipe questions were settled on the same 11 files:

- **mmWave + Thermal, 1 - 2 and 2 - 1.** These two checkpoints describe
  themselves as "mmWave min-max to [0, 1], Thermal scaled to [0, 1]" with
  ImageNet normalization, as their classifiers do, and the loader warns about
  it. The registry recipe (/255, 0–1 only) is the one that fits: mean error
  1.33 and 1.05, against 50.0 and 33.4 with the stored description.
- **Thermal + Voice, 1 - 2 and 2 - 1.** These checkpoints store no fusion
  weights, so the folder name is read thermal first. That is right: mean error
  4.09 and 3.72, against 32.8 and 27.3 with the ratio the other way round.

The real app was run on the touch panel (portrait) the same day:

- At start the three-modal 1 - 1 - 1 regression model was pre-selected. A live
  estimate of three chirps on the radar, thermal camera, speaker and
  microphone took 9.8 s and showed "Battery Level: 44.9%" (chirps 45.0, 45.4
  and 44.2). With a ground truth set, the match log was written with the
  estimate, nearest level and error of each chirp.
- One-chirp live estimates with the mmWave standalone and the 2 - 1 mmWave +
  Thermal regression models took 4.9 s and 5.3 s and showed 51.7% and 32.1%.
  The level of the battery in front of the sensors was not recorded, so these
  three runs show that live estimates work, not that the numbers are right.
- Local File Inference read a 60 % thermal frame as 51.3%, an 80 % voice
  recording as 76.6%, a 30 % mmWave frame as 29.5% and a 70 % three-modal
  fused image as 68.2%, each with its own regression model. The fused image
  gave the same 68.2% as its chirp through `predict_paths`.

Two things were corrected in the app during this check. The status line
"Model ready: …" ran onto a second line that the portrait panel cut off; it
now ends after the model's name. Local File Inference started on the thermal
classifier, which was trained on the October recordings and read the 60 %
thermal frame above as "80%"; it now starts on the thermal regression model.

### Test split (2026-12-10)

The training notebooks hold out 10 % of every battery level as a test split
that is used neither to train a model nor to choose its best epoch. On
2026-12-10 all 16 regression checkpoints read that split on the Raspberry Pi,
through `Predictor.predict_paths`, on one core (PyTorch 2.15.0, 9.0 minutes).

The split was rebuilt on the Pi with the notebooks' own function
(`assign_sample_splits`, `SEED = 42`), taken from the executed notebooks in the
Drive folder "Regression-Based Learning". It gives the same counts the
notebooks printed:

- **Models without mmWave** (thermal, voice, Thermal + Voice): 770 chirps to
  train, 220 to validate and 110 to test, 10 per level.
- **Models with mmWave:** 762, 220 and 118. A mmWave frame and its copies stay
  in one split, so 10 %, 20 %, 70 % and 100 % give 12 test chirps instead
  of 10. Of the 118 test frames, 68 are live recordings and 50 are copies of
  live frames (`mmWave_frame_status.csv` in the dataset).

A chirp is right when the battery level nearest to the estimate is the true
level, which is the notebooks' accuracy. Errors are in percentage points.

| Models sub-folder | Model | Chirps | Right | Accuracy | Mean error | RMSE | Largest error |
|---|---|---|---|---|---|---|---|
| Standalone | mmWave | 118 | 117 | 99.15 % | 1.010 | 1.527 | 9.10 |
| Standalone | Thermal | 110 | 31 | 28.18 % | 12.781 | 17.714 | 64.18 |
| Standalone | Voice | 110 | 26 | 23.64 % | 11.875 | 15.902 | 66.34 |
| 1 - 1 Fusions | mmWave + Thermal | 118 | 106 | 89.83 % | 2.191 | 2.907 | 8.07 |
| 1 - 1 Fusions | mmWave + Voice | 118 | 111 | 94.07 % | 1.995 | 2.895 | 16.25 |
| 1 - 1 Fusions | Thermal + Voice | 110 | 38 | 34.55 % | 10.222 | 15.921 | 73.78 |
| 1 - 2 Fusions | mmWave + Thermal | 118 | 102 | 86.44 % | 2.821 | 3.740 | 11.91 |
| 1 - 2 Fusions | mmWave + Voice | 118 | 109 | 92.37 % | 2.419 | 3.474 | 21.05 |
| 1 - 2 Fusions | Thermal + Voice | 110 | 43 | 39.09 % | 9.658 | 13.490 | 53.39 |
| 2 - 1 Fusions | mmWave + Thermal | 118 | 111 | 94.07 % | 1.872 | 2.523 | 11.71 |
| 2 - 1 Fusions | mmWave + Voice | 118 | 113 | 95.76 % | 1.697 | 2.445 | 13.75 |
| 2 - 1 Fusions | Thermal + Voice | 110 | 45 | 40.91 % | 9.702 | 14.368 | 61.04 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 118 | 107 | 90.68 % | 2.290 | 3.107 | 13.68 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 118 | 95 | 80.51 % | 2.667 | 3.758 | 16.28 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 118 | 99 | 83.90 % | 2.688 | 3.915 | 17.21 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 118 | 109 | 92.37 % | 2.058 | 2.822 | 12.23 |
| | **All 16 models** | **1,848** | **1,362** | **73.7 %** | | | |

The eleven models that use mmWave got 1,179 of 1,298 chirps right (90.8 %);
the five that do not got 183 of 550 (33.3 %). Those five are furthest off at
the ends of the range: at 100 % the three Thermal + Voice models got 0 of 10
right, with mean errors of 23.8 to 34.3.

The Pi gives the test reports the notebooks printed in Colab for the same
checkpoints. All 16 accuracies are equal, and the mean errors agree to 0.001
for 15 models; the 1 - 2 - 1 three-modal model reads 2.688 here against 2.692
in Colab. The app therefore prepares every input the way the notebooks did.

The mmWave models on the 68 test chirps whose mmWave frame is a live
recording, with the copies left out:

| Models sub-folder | Model | Right of 68 | Accuracy | Mean error |
|---|---|---|---|---|
| Standalone | mmWave | 67 | 98.53 % | 1.079 |
| 1 - 1 Fusions | mmWave + Thermal | 60 | 88.24 % | 2.286 |
| 1 - 1 Fusions | mmWave + Voice | 62 | 91.18 % | 2.263 |
| 1 - 2 Fusions | mmWave + Thermal | 58 | 85.29 % | 2.937 |
| 1 - 2 Fusions | mmWave + Voice | 61 | 89.71 % | 2.531 |
| 2 - 1 Fusions | mmWave + Thermal | 61 | 89.71 % | 2.101 |
| 2 - 1 Fusions | mmWave + Voice | 64 | 94.12 % | 1.894 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 61 | 89.71 % | 2.584 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 54 | 79.41 % | 2.851 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 54 | 79.41 % | 2.888 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 61 | 89.71 % | 2.263 |
| | **All 11 models** | **663 of 748** | **88.6 %** | |

What these figures do not show: the test chirps were recorded on the same day
and in the same battery positions as the training chirps, about one chirp in
ten of every position. They measure how well a model reads chirps it has not
seen from recordings it has seen, not how it does on a new recording day.

The summary, the error by battery level and all 1,848 estimates are in the
Drive folder "Local Test Dataset Inference", as
`test_split_results_20261210_123429.txt` and
`test_split_predictions_20261210_123429.csv`. They are not kept on the Pi.
Three tables made from them are in the same folder: `test_split_table_by_model.csv`,
`test_split_table_by_battery_level.csv` and
`test_split_table_model_by_battery_level.csv`.

### Real-time results on unseen data (2026-12-10)

On 2026-12-10, between 13:45 and 15:11, the eleven batteries (0 % to 100 %)
were each put in front of the device and run through
[Automated Real World Inference](#automated-real-world-inference-2026-12-10)
with 10 chirps per model: 16 models × 10 chirps × 11 batteries = 1,760 chirps.
This was one day after the training recordings were made, on the same device.
None of these chirps existed when the models were trained.

- All 1,760 chirps were estimated, and every chirp passed the input check with
  no note: each model was given exactly its own inputs at the trained sizes.
  Each battery took 5 min 56 s to 6 min 4 s.
- The batteries were run in this order: 0 %, 40 %, 10 %, 20 %, 30 %, 50 %,
  60 %, 70 %, 80 %, 90 %, 100 %. A second run of the 40 % battery, stopped at
  the second model, is left out.
- A chirp is right when the battery level nearest to its estimate is the
  battery's level. Errors are in percentage points.

**Result: the models do not follow the battery level.** 189 of the 1,760 chirps
were right (10.7 %), where one level in eleven is 9.1 %. The mean error was
25.6 points; answering "50 %" for every chirp would give 27.3. 86.6 % of all
estimates lie between 30 % and 70 %, whichever battery was measured.

Models, highest accuracy first, with their accuracy on the test split beside it:

| Rank | Models sub-folder | Model | Right of 110 | Accuracy | Mean error | Lowest–highest average reading | Test split accuracy |
|---|---|---|---|---|---|---|---|
| 1 | 2 - 1 Fusions | mmWave + Voice | 24 | 21.8 % | 24.5 | 39–65 % | 95.8 % |
| 2 | 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 22 | 20.0 % | 22.0 | 35–72 % | 92.4 % |
| 3 | 2 - 1 Fusions | Thermal + Voice | 17 | 15.5 % | 23.1 | 6–73 % | 40.9 % |
| 4 | 2 - 1 Fusions | mmWave + Thermal | 17 | 15.5 % | 24.8 | 38–62 % | 94.1 % |
| 5 | 1 - 2 Fusions | mmWave + Voice | 16 | 14.5 % | 25.6 | 29–61 % | 92.4 % |
| 6 | 1 - 1 Fusions | Thermal + Voice | 14 | 12.7 % | 25.1 | 13–72 % | 34.5 % |
| 7 | 1 - 2 Fusions | Thermal + Voice | 13 | 11.8 % | 26.7 | 13–76 % | 39.1 % |
| 8 | 1 - 1 Fusions | mmWave + Voice | 12 | 10.9 % | 27.0 | 36–63 % | 94.1 % |
| 9 | 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 10 | 9.1 % | 25.1 | 41–65 % | 83.9 % |
| 10 | 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 9 | 8.2 % | 23.8 | 37–63 % | 90.7 % |
| 11 | Standalone | Voice | 8 | 7.3 % | 31.6 | 42–72 % | 23.6 % |
| 12 | 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 7 | 6.4 % | 24.4 | 34–64 % | 80.5 % |
| 13 | 1 - 2 Fusions | mmWave + Thermal | 6 | 5.5 % | 26.8 | 21–56 % | 86.4 % |
| 14 | 1 - 1 Fusions | mmWave + Thermal | 5 | 4.5 % | 24.4 | 31–67 % | 89.8 % |
| 15 | Standalone | Thermal | 5 | 4.5 % | 25.4 | 18–46 % | 28.2 % |
| 16 | Standalone | mmWave | 4 | 3.6 % | 29.8 | 42–62 % | 99.2 % |
| | | **All 16 models** | **189 of 1,760** | **10.7 %** | **25.6** | | 73.7 % |

Models with the same accuracy are ordered by the lower mean error. "Average
reading" is the mean of a model's ten estimates for one battery; the column
gives the lowest and the highest of its eleven averages. A model that followed
the level would run from about 0 % to about 100 %. Fitting a line through a
model's eleven averages gives a slope between −0.09 and 0.38, where 1 would be
right. The mmWave standalone, the best model on the test split, reads between
42 % and 62 % for every battery.

By battery level, all 16 models together:

| Battery | Average reading | Lowest–highest model average | Right of 160 | Mean error |
|---|---|---|---|---|
| 0 % | 36.5 % | 6–56 % | 4 | 36.5 |
| 10 % | 51.4 % | 33–76 % | 0 | 41.4 |
| 20 % | 48.5 % | 35–69 % | 0 | 28.5 |
| 30 % | 54.5 % | 36–72 % | 4 | 24.6 |
| 40 % | 32.0 % | 9–49 % | 63 | 10.6 |
| 50 % | 56.7 % | 36–67 % | 42 | 10.1 |
| 60 % | 54.6 % | 41–68 % | 48 | 8.6 |
| 70 % | 54.4 % | 40–72 % | 24 | 16.6 |
| 80 % | 60.9 % | 45–73 % | 4 | 19.2 |
| 90 % | 49.9 % | 39–59 % | 0 | 40.1 |
| 100 % | 54.2 % | 42–69 % | 0 | 45.8 |
| **All** | 50.3 % | | **189 of 1,760** | **25.6** |

153 of the 189 right answers are at 40 %, 50 % and 60 %, where a mid-range
reading happens to be the battery's level. No chirp was right at 10 %, 20 %,
90 % or 100 %.

Every model at every battery: the average reading in percent, with the chirps
right out of 10 in brackets where there were any.

| Model | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mmWave | 56 | 53 | 62 | 44 | 49 | 45 (4) | 51 | 42 | 49 | 46 | 54 |
| Thermal | 18 | 33 | 36 | 36 (4) | 25 | 36 (1) | 41 | 40 | 46 | 42 | 45 |
| Voice | 50 | 47 | 54 | 72 | 42 (3) | 54 (2) | 55 (3) | 49 | 45 | 48 | 42 |
| mmWave + Thermal 1 - 1 | 31 | 48 | 45 | 52 | 32 (3) | 67 | 52 (2) | 53 | 58 | 54 | 56 |
| mmWave + Thermal 1 - 2 | 21 | 48 | 47 | 51 | 27 | 46 (6) | 47 | 42 | 56 | 39 | 44 |
| mmWave + Thermal 2 - 1 | 38 | 54 | 51 | 60 | 43 (8) | 53 (7) | 53 (2) | 51 | 62 | 56 | 56 |
| mmWave + Voice 1 - 1 | 53 | 44 | 39 | 53 | 36 (7) | 63 | 55 (5) | 45 | 60 | 43 | 46 |
| mmWave + Voice 1 - 2 | 42 | 48 | 41 | 56 | 29 | 51 (9) | 55 (7) | 51 | 61 | 45 | 47 |
| mmWave + Voice 2 - 1 | 45 | 50 | 42 | 61 | 39 (10) | 54 (7) | 56 (7) | 54 | 65 | 49 | 51 |
| Thermal + Voice 1 - 1 | 15 | 64 | 67 | 61 | 13 | 57 (4) | 68 (2) | 72 (8) | 65 | 53 | 69 |
| Thermal + Voice 1 - 2 | 13 | 76 | 69 | 66 | 15 | 65 (1) | 66 (4) | 72 (7) | 69 (1) | 53 | 69 |
| Thermal + Voice 2 - 1 | 6 (4) | 63 | 63 | 54 | 9 | 66 (1) | 67 (3) | 69 (6) | 73 (3) | 59 | 69 |
| Three-modal 1 - 1 - 1 | 40 | 42 | 41 | 49 | 37 (9) | 59 | 46 | 53 | 63 | 47 | 51 |
| Three-modal 1 - 1 - 2 | 53 | 47 | 45 | 51 | 34 (3) | 61 | 54 (4) | 58 | 64 | 53 | 55 |
| Three-modal 1 - 2 - 1 | 45 | 55 | 41 | 53 | 41 (10) | 64 | 49 | 55 | 65 | 52 | 52 |
| Three-modal 2 - 1 - 1 | 56 | 50 | 35 | 53 | 40 (10) | 67 | 60 (9) | 63 (3) | 72 | 58 | 61 |
| **Right of 160** | **4** | **0** | **0** | **4** | **63** | **42** | **48** | **24** | **4** | **0** | **0** |

In 138 of the 176 combinations of model and battery no chirp was right; 3 had
all ten right, all at 40 %.

What the runs show about the cause:

- **Not the app.** Every chirp was estimated from the inputs its model was
  trained on, and on the test split the same Pi gives the notebooks' own
  figures (above).
- **Not noise.** The ten chirps of one model on one battery agree with one
  another: their standard deviation averages 1.2 to 8.7 points per model. The
  readings are steady and wrong.
- **Recordings, not level.** The models read the test split of their training
  recordings well and a new session of the same battery levels at chance. The
  October classifiers behaved the same way on a second day (Phase 1 results,
  below).

One pattern points at what the models may have learned instead. This is a
reading of the figures, not something these runs prove. The 0 % battery was
run first and the 40 % battery second, and the three Thermal + Voice models
read those two alike (6 % to 15 %) while they read 10 %, 20 %, 30 % and 50 % at
54 % to 76 %. In the training dataset, 0 % and 40 % are the two levels that
were recorded again in a separate evening session. The models may be telling
recording sessions apart rather than battery levels. Testing that needs several
recording sessions per level on different days, with a whole session held out.

The sensor inputs of these runs were not kept: Inference Mode deletes them
after every estimate, so the chirps themselves cannot be looked at again. The
eleven reports and per-chirp tables (`automated_inference_<level>_Percent_20261210_<time>.txt`
and `.csv`) are in the Drive folder "Real-Time Unseen Battery Level
Inference", with three tables made from them: `real_time_table_by_model.csv`,
`real_time_table_by_battery_level.csv` and
`real_time_table_model_by_battery_level.csv`. They are not kept on the Pi.

### Checkpoints of the six-position recordings (2026-12-13)

On 2026-12-13 the 16 regression checkpoints of 2026-12-10 were replaced by 16
new ones, one for each model and ratio (684 MB together). The notebooks in the
Drive folder "Regression-Based Learning - Indoor Lab 6 Positions" trained them
on 2026-12-12 between 03:06 and 06:54 UTC (the time in each file name) on the
"CoBas Mini Portable 11 Batteries Indoor Lab 6 Positions" recordings of
2026-12-11: three sessions of every battery level, six positions per session
and 20 chirps per position. Positions 1 to 4 are the training split (2,640
chirps), position 5 is the validation split (660) and position 6 is the test
split (660), so the test chirps come from a position no model was trained on.

The files were downloaded from the Drive folder `Models/CoBas Mini Portable 11
Batteries Indoor Lab 6 Positions Model/Regressional Learning` into the ratio
folders under `models`. The 16 checkpoints of 2026-12-10 were deleted from the
Pi; they remain in their own "Regressional Learning" folder on Drive. No code
was changed: the notebooks kept their names, so `specs.REGRESSION_RUN_NAMES`
resolves the new files. All 16 load with `torch.load(..., weights_only=True)`,
say `"task": "regression"` and have one output neuron. The ten checkpoints
that store a dataset path (every fusion with mmWave) name this dataset.

"Validation error" is the mean absolute error the notebook stored in the
checkpoint (`best_val_mae`, on position 5). The two "Notebook test" columns
were worked out from each notebook's `test_predictions.csv` in the Drive
folder `Results/CoBas Mini Portable 11 Batteries Indoor Lab 6 Positions/Regressional Learning`:
they are the notebooks' own estimates in Colab for the 660 test chirps, not a
run on the Pi. The last column was measured on the Pi on 2026-12-13: every
model estimated 33 test chirps (chirp 10 of position 6, for every battery level
and session) through `Predictor.predict_paths` on one core, and the column
gives the largest difference from the notebook's estimate for the same chirp.
Errors and differences are in percentage points.

| Models sub-folder | Model | Run (UTC) | Validation error | Notebook test: nearest level right, of 660 | Notebook test: mean error | Pi against notebook: largest difference, 33 chirps |
|---|---|---|---|---|---|---|
| Standalone | mmWave | 03:06 | 11.42 | 63 (9.5 %) | 16.33 | 0.0003 |
| Standalone | Thermal | 03:07 | 6.46 | 252 (38.2 %) | 9.18 | 0.0006 |
| Standalone | Voice | 03:15 | 11.93 | 264 (40.0 %) | 10.60 | 0.0000 |
| 1 - 1 Fusions | mmWave + Thermal | 04:36 | 6.91 | 261 (39.5 %) | 9.15 | 0.0002 |
| 1 - 1 Fusions | mmWave + Voice | 04:20 | 9.10 | 229 (34.7 %) | 10.80 | 0.0025 |
| 1 - 1 Fusions | Thermal + Voice | 03:30 | 4.75 | 322 (48.8 %) | 8.51 | 0.0171 |
| 1 - 2 Fusions | mmWave + Thermal | 06:52 | 5.71 | 274 (41.5 %) | 7.82 | 0.0002 |
| 1 - 2 Fusions | mmWave + Voice | 06:33 | 9.18 | 221 (33.5 %) | 11.33 | 0.0006 |
| 1 - 2 Fusions | Thermal + Voice | 06:53 | 4.36 | 343 (52.0 %) | 7.90 | 0.0467 |
| 2 - 1 Fusions | mmWave + Thermal | 06:08 | 9.19 | 151 (22.9 %) | 11.68 | 0.0002 |
| 2 - 1 Fusions | mmWave + Voice | 05:52 | 8.52 | 197 (29.8 %) | 9.72 | 0.0027 |
| 2 - 1 Fusions | Thermal + Voice | 06:17 | 4.53 | 324 (49.1 %) | 9.02 | 0.0079 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 03:27 | 5.52 | 282 (42.7 %) | 8.21 | 0.0007 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 05:28 | 5.41 | 268 (40.6 %) | 7.22 | 0.0032 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 05:15 | 4.51 | 322 (48.8 %) | 7.11 | 0.0529 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 04:51 | 6.97 | 236 (35.8 %) | 9.56 | 0.0021 |
| | **All 16 models** | | | **4,009 of 10,560 (38.0 %)** | **9.63** | **0.0529** |

All 528 estimates made on the Pi are within 0.053 points of the notebooks'
estimates for the same chirps, so the app prepares the inputs the way the
notebooks did and runs these models as they were trained. On those 33 chirps
per model, 210 of the 528 estimates had the true level as their nearest level
(39.8 %). The full test split of 660 chirps per model was run on the Pi later
the same day; see
[Test split of the six-position recordings](#test-split-of-the-six-position-recordings-2026-12-13).

These figures are not the same kind of test as the
[test split of 2026-12-10](#test-split-2026-12-10) (1,362 of 1,848 right,
73.7 %): that split held out chirps of the positions the models were trained
on, and this one holds out a whole position. The order of the models is
different too. The mmWave standalone, the best model of the earlier test split
(99.2 %), is at chance here (9.5 %; one level in eleven is 9.1 %), and the
three Thermal + Voice ratios are the best (48.8 % to 52.0 %).

The real app was run on the touch panel (portrait) on 2026-12-13:

- At start the three-modal 1 - 1 - 1 model of the new run was pre-selected.
  The model picker listed the 16 new models on 4 pages and no others, each
  with the local time of its run (for example "run of 2026-12-11 22:27").
- A one-chirp live estimate on the radar, thermal camera, speaker and
  microphone took 5.6 s and showed "Battery Level: 56.6%". The level of the
  battery in front of the sensors was not recorded, so this shows that live
  estimates work with the new model, not that the number is right.
- Local File Inference pre-selects the new thermal model and Automated Real
  World Inference takes the 16 new models. This was checked by calling their
  selection functions (`default_file_model`, `automated_models`), not on the
  panel.

Real-time runs on batteries of known level were made later the same day; see
[Real-time results of the six-position models](#real-time-results-of-the-six-position-models-2026-12-13).

### Test split of the six-position recordings (2026-12-13)

On 2026-12-13, from 13:05 to 13:45, all 16 checkpoints of 2026-12-12 read
their notebooks' test split on the Raspberry Pi: position 6 of every battery
level and session, 11 levels × 3 sessions × 20 chirps = 660 chirps per model
and 10,560 estimates in all. No model was trained on position 6, and it was
not used to choose a best epoch. Every model read the same 660 chirps through
`Predictor.predict_paths` on one core (Python 3.13.5, PyTorch 2.15.0, 39.8
minutes, 3.8 of them paused to let the Pi cool). One chirp took 0.16 to 0.21 s,
and 0.57 s for the mmWave standalone.

A chirp is right when the battery level nearest to the estimate is the true
level, which is the notebooks' accuracy. Errors are in percentage points.

| Models sub-folder | Model | Chirps | Right | Accuracy | Mean error | RMSE | Largest error |
|---|---|---|---|---|---|---|---|
| Standalone | mmWave | 660 | 63 | 9.55 % | 16.329 | 18.785 | 44.43 |
| Standalone | Thermal | 660 | 252 | 38.18 % | 9.180 | 12.870 | 57.34 |
| Standalone | Voice | 660 | 264 | 40.00 % | 10.599 | 15.420 | 58.20 |
| 1 - 1 Fusions | mmWave + Thermal | 660 | 261 | 39.55 % | 9.153 | 12.109 | 32.03 |
| 1 - 1 Fusions | mmWave + Voice | 660 | 229 | 34.70 % | 10.796 | 14.828 | 42.02 |
| 1 - 1 Fusions | Thermal + Voice | 660 | 322 | 48.79 % | 8.509 | 15.244 | 79.74 |
| 1 - 2 Fusions | mmWave + Thermal | 660 | 274 | 41.52 % | 7.816 | 10.192 | 31.39 |
| 1 - 2 Fusions | mmWave + Voice | 660 | 221 | 33.48 % | 11.333 | 16.013 | 50.99 |
| 1 - 2 Fusions | Thermal + Voice | 660 | 343 | 51.97 % | 7.902 | 13.648 | 75.09 |
| 2 - 1 Fusions | mmWave + Thermal | 660 | 151 | 22.88 % | 11.683 | 14.303 | 35.89 |
| 2 - 1 Fusions | mmWave + Voice | 660 | 197 | 29.85 % | 9.720 | 13.659 | 49.13 |
| 2 - 1 Fusions | Thermal + Voice | 660 | 324 | 49.09 % | 9.021 | 15.465 | 77.13 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 660 | 282 | 42.73 % | 8.211 | 11.323 | 46.40 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 660 | 268 | 40.61 % | 7.222 | 9.230 | 32.57 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 660 | 321 | 48.64 % | 7.107 | 10.013 | 39.92 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 660 | 236 | 35.76 % | 9.562 | 12.918 | 44.71 |
| | **All 16 models** | **10,560** | **4,008** | **38.0 %** | **9.63** | **13.72** | |

The eleven models that use mmWave got 2,503 of 7,260 chirps right (34.5 %,
mean error 9.90); the five that do not got 1,505 of 3,300 (45.6 %, mean error
9.04). That is the reverse of the
[test split of 2026-12-10](#test-split-2026-12-10), where the mmWave models got
90.8 % and the others 33.3 %; that split held out chirps of positions the
models were trained on.

The Pi gives the test results the notebooks got in Colab for the same
checkpoints (each run's `test_predictions.csv`). The count of right chirps is
equal for 15 models; the 1 - 2 - 1 three-modal model reads 321 here against
322 in Colab. All 16 mean errors agree to 0.001. Chirp by chirp, the largest
difference between an estimate here and the notebook's estimate is 0.126
points; 1 of the 10,560 estimates differs by more than 0.1 and 278 by more
than 0.01, and the nearest level differs for 2. The app therefore prepares
every input the way the notebooks did.

The three recording sessions do not come out alike:

| Session | Right, all 16 models | Accuracy | Mean error |
|---|---|---|---|
| 1 | 1,833 of 3,520 | 52.1 % | 5.87 |
| 2 | 1,411 of 3,520 | 40.1 % | 8.62 |
| 3 | 764 of 3,520 | 21.7 % | 14.41 |

By battery level, all 16 models together (960 estimates per level):

| Battery level | Right | Accuracy | Mean error | Mean estimate |
|---|---|---|---|---|
| 0 % | 375 | 39.06 % | 8.17 | 8.2 |
| 10 % | 308 | 32.08 % | 12.12 | 21.2 |
| 20 % | 432 | 45.00 % | 6.61 | 20.2 |
| 30 % | 277 | 28.85 % | 9.90 | 37.4 |
| 40 % | 397 | 41.35 % | 7.16 | 39.6 |
| 50 % | 246 | 25.62 % | 8.52 | 43.1 |
| 60 % | 448 | 46.67 % | 7.44 | 54.4 |
| 70 % | 359 | 37.40 % | 12.15 | 61.0 |
| 80 % | 295 | 30.73 % | 10.66 | 70.0 |
| 90 % | 337 | 35.10 % | 12.45 | 77.9 |
| 100 % | 534 | 55.62 % | 10.79 | 89.2 |

The mean estimate rises with the battery level, from 8.2 at 0 % to 89.2 at
100 %; only 10 % and 20 % are the wrong way round (21.2 and 20.2).

What these figures do not show: position 6 is new to the models, but its
chirps were recorded in the same three sessions on 2026-12-11 as the training
chirps. They measure how a model reads a position it has not seen in sessions
it has seen, not how it does on a new recording day.

The summary, the tables by model and battery level and all 10,560 estimates,
each with the notebook's estimate for the same chirp, are in the Drive folder
`Results/CoBas Mini Portable 11 Batteries Indoor Lab 6 Positions/Regressional Learning/In-App Inference Results/Local Test Dataset Inference`,
as `test_split_results_20261213_130507.txt`,
`test_split_predictions_20261213_130507.csv`, `test_split_table_by_model.csv`,
`test_split_table_by_battery_level.csv` and
`test_split_table_model_by_battery_level.csv`.

### Real-time results of the six-position models (2026-12-13)

On 2026-12-13, between 14:02 and 19:04, the eleven batteries (0 % to 100 %)
were each run through
[Automated Real World Inference](#automated-real-world-inference-2026-12-10)
three times with the 16 checkpoints of 2026-12-12, 10 chirps per model:
16 models × 10 chirps × 11 batteries × 3 passes = 5,280 chirps. This was two
days after the training recordings were made, on the same device. None of
these chirps existed when the models were trained.

The operator named the three passes by the temperature of the batteries: hot
in the first, room temperature in the second and cold in the third. The logs
record no temperature, so the names rest on the operator's word. "Session"
below means one of these passes over the eleven batteries, not one of the
three recording sessions of 2026-12-11 that the models were trained on.

- All 5,280 chirps were estimated, and every chirp passed the input check with
  no note: each model was given exactly its own inputs at the trained sizes.
  Each battery took 5 min 55 s to 6 min 3 s.
- In every session the batteries were run from 100 % down to 0 %. Three runs
  that the operator stopped within 30 seconds (100 % at 14:01 and at 17:21,
  70 % at 18:10) are left out.
- A chirp is right when the battery level nearest to its estimate is the
  battery's level. Errors are in percentage points.

**Result: the models do not follow the battery level at any of the three
temperatures.** 620 of the 5,280 chirps were right (11.7 %), where one level in
eleven is 9.1 %. The mean error was 31.4 points; answering "50 %" for every
chirp would give 27.3. 75.0 % of all estimates lie between 30 % and 70 %,
whichever battery was measured.

| Session | Batteries | Runs started | Chirps | Right | Accuracy | Mean error | Estimates between 30 % and 70 % | Slope |
|---|---|---|---|---|---|---|---|---|
| 1 | Hot | 14:02 to 15:18 | 1,760 | 197 | 11.2 % | 28.08 | 73.0 % | 0.11 |
| 2 | Room temperature | 15:51 to 17:03 | 1,760 | 264 | 15.0 % | 29.65 | 76.5 % | −0.07 |
| 3 | Cold | 17:42 to 18:57 | 1,760 | 159 | 9.0 % | 36.51 | 75.6 % | −0.25 |
| | **All three** | | **5,280** | **620** | **11.7 %** | **31.42** | 75.0 % | −0.07 |

"Slope" is the slope of a line fitted through the eleven average readings, one
per battery level; a model that followed the level would give 1. In the cold
session the readings run the wrong way: the 0 % battery reads 62.5 % on average
and the 100 % battery 42.0 %.

![Estimate against true battery level in the three sessions](../Screenshots/Results/real_time_predicted_vs_true.png)

Every chirp of the three sessions against the level of its battery, with the
mean estimate at each level in blue. A model that followed the battery would
lie on the grey line.

Models, highest accuracy first, with the chirps right in each session and the
accuracy on the
[test split](#test-split-of-the-six-position-recordings-2026-12-13) beside it:

| Model | Hot, of 110 | Room, of 110 | Cold, of 110 | Right of 330 | Accuracy | Mean error | Lowest–highest average reading | Slope | Test split accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Three-modal 2 - 1 - 1 | 15 | 22 | 19 | 56 | 17.0 % | 31.58 | 28.3–48.4 % | −0.10 | 35.8 % |
| Three-modal 1 - 1 - 1 | 19 | 22 | 15 | 56 | 17.0 % | 33.70 | 23.3–54.1 % | −0.17 | 42.7 % |
| Thermal + Voice 1 - 1 | 29 | 15 | 5 | 49 | 14.8 % | 27.75 | 48.2–63.1 % | 0.07 | 48.8 % |
| Thermal | 21 | 12 | 14 | 47 | 14.2 % | 26.10 | 45.4–62.9 % | 0.12 | 38.2 % |
| mmWave + Thermal 2 - 1 | 9 | 26 | 9 | 44 | 13.3 % | 30.55 | 37.8–54.3 % | −0.06 | 22.9 % |
| mmWave + Voice 1 - 1 | 7 | 24 | 13 | 44 | 13.3 % | 37.76 | 21.2–65.9 % | −0.28 | 34.7 % |
| mmWave + Thermal 1 - 2 | 10 | 21 | 9 | 40 | 12.1 % | 29.89 | 33.0–51.6 % | −0.03 | 41.5 % |
| Voice | 20 | 11 | 8 | 39 | 11.8 % | 29.59 | 56.3–69.2 % | −0.01 | 40.0 % |
| Three-modal 1 - 1 - 2 | 10 | 16 | 13 | 39 | 11.8 % | 35.16 | 24.8–55.0 % | −0.18 | 40.6 % |
| mmWave + Voice 2 - 1 | 10 | 22 | 4 | 36 | 10.9 % | 36.23 | 24.7–57.0 % | −0.22 | 29.8 % |
| Three-modal 1 - 2 - 1 | 13 | 14 | 6 | 33 | 10.0 % | 33.42 | 26.0–54.6 % | −0.14 | 48.6 % |
| Thermal + Voice 2 - 1 | 17 | 12 | 2 | 31 | 9.4 % | 26.71 | 46.3–65.9 % | 0.12 | 49.1 % |
| mmWave + Thermal 1 - 1 | 11 | 10 | 10 | 31 | 9.4 % | 29.89 | 39.1–56.0 % | −0.04 | 39.5 % |
| Thermal + Voice 1 - 2 | 4 | 15 | 11 | 30 | 9.1 % | 27.37 | 50.5–65.7 % | 0.08 | 52.0 % |
| mmWave + Voice 1 - 2 | 1 | 14 | 11 | 26 | 7.9 % | 38.16 | 19.1–63.0 % | −0.27 | 33.5 % |
| mmWave | 1 | 8 | 10 | 19 | 5.8 % | 28.80 | 39.8–53.4 % | 0.00 | 9.5 % |
| **All 16 models** | **197** | **264** | **159** | **620 of 5,280** | **11.7 %** | **31.42** | | −0.07 | 38.0 % |

The ratio after a model's name is its models sub-folder (2 - 1 is the folder
`2 - 1 Fusions`), and "Three-modal" is mmWave + Thermal + Voice. Models with
the same number right are ordered by the lower mean error. "Average reading"
is the mean of a model's thirty estimates for one battery
level, ten in each session; the column gives the lowest and the highest of its
eleven averages. A model that followed the level would run from about 0 % to
about 100 %. Session by session, the slopes of the 16 models run from −0.27 to
0.39 in the hot session, from −0.26 to 0.16 at room temperature and from −0.48
to −0.02 in the cold one.

The models do not keep their order from one session to the next. Thermal +
Voice 1 - 1 is the best model of the hot session (29 of 110, 26.4 %) and has 5
right in the cold one; mmWave + Thermal 2 - 1 is the best at room temperature
(26 of 110, 23.6 %) and has 9 in each of the other two. The ten chirps of a run
agree, so one battery read right or wrong moves a model's count by about ten:
differences of that size between two cells of the table are not reliable.

![Mean estimate against true battery level for each model, one line per session](../Screenshots/Results/real_time_predicted_vs_true_by_model.png)

One panel per model and one line per session. Each point is the mean of the
ten chirps the model gave for one battery in that session.

The five models without mmWave (thermal, voice and the three Thermal + Voice
ratios) against the eleven with it:

| Session | Five models without mmWave | Eleven models with mmWave |
|---|---|---|
| 1, hot | 91 of 550 (16.5 %) | 106 of 1,210 (8.8 %) |
| 2, room temperature | 65 of 550 (11.8 %) | 199 of 1,210 (16.4 %) |
| 3, cold | 40 of 550 (7.3 %) | 119 of 1,210 (9.8 %) |
| All three | 196 of 1,650 (11.9 %) | 424 of 3,630 (11.7 %) |

By battery level, all 16 models together:

| Battery | Average reading, hot | Room temperature | Cold | All three | Lowest–highest model average | Right of 480 | Mean error |
|---|---|---|---|---|---|---|---|
| 0 % | 34.3 % | 52.9 % | 62.5 % | 49.9 % | 40.8–65.1 % | 0 | 49.91 |
| 10 % | 43.2 % | 41.7 % | 60.3 % | 48.4 % | 38.5–62.2 % | 6 | 38.42 |
| 20 % | 41.8 % | 54.8 % | 62.6 % | 53.1 % | 45.8–65.9 % | 33 | 33.20 |
| 30 % | 33.0 % | 39.4 % | 47.2 % | 39.8 % | 25.6–62.8 % | 175 | 13.56 |
| 40 % | 44.7 % | 57.3 % | 56.5 % | 52.8 % | 45.7–65.5 % | 84 | 13.92 |
| 50 % | 36.3 % | 52.6 % | 51.5 % | 46.8 % | 35.3–60.7 % | 156 | 9.61 |
| 60 % | 30.7 % | 62.9 % | 35.8 % | 43.2 % | 29.5–64.7 % | 94 | 21.10 |
| 70 % | 34.0 % | 62.7 % | 37.7 % | 44.8 % | 29.4–69.2 % | 72 | 25.39 |
| 80 % | 41.8 % | 33.4 % | 37.4 % | 37.5 % | 19.1–62.3 % | 0 | 42.45 |
| 90 % | 46.4 % | 44.6 % | 46.7 % | 45.9 % | 24.7–65.8 % | 0 | 44.09 |
| 100 % | 57.5 % | 38.7 % | 42.0 % | 46.1 % | 26.7–65.9 % | 0 | 53.93 |
| **All** | 40.4 % | 49.2 % | 49.1 % | 46.2 % | | **620 of 5,280** | **31.42** |

581 of the 620 right answers are at 30 % to 70 %, where a mid-range reading
happens to be the battery's level. No chirp was right at 0 %, 80 %, 90 % or
100 % in any session. In 420 of the 528 combinations of model, battery and
session no chirp was right; 24 had all ten right, all of them between 20 % and
70 %.

What the runs show:

- **Not the app.** Every chirp was estimated from the inputs its model was
  trained on, and on the test split the same Pi gives the notebooks' own
  figures (above).
- **Not noise.** The ten chirps of one model on one battery in one session
  agree with one another: their standard deviation has a median of 1.9 points.
- **The session moves a reading more than the battery does.** The same model
  on the same battery level reads differently in the three sessions: its three
  session averages differ by a median of 24.0 points, and by up to 59.0.
- **Three recording sessions were not enough.** These models were trained on
  three sessions and got 38.0 % right on a position they had not seen. On a new
  day they are at chance, as the models of 2026-12-10 were.

Each temperature was run once, so these figures cannot tell the effect of the
temperature from the effect of a different session.

Compared with the
[real-time run of 2026-12-10](#real-time-results-on-unseen-data-2026-12-10),
which used the 16 models trained on the four-position recordings:

| | Models of 2026-12-10 (four positions) | Models of 2026-12-12 (six positions) |
|---|---|---|
| Test split, all 16 models | 1,362 of 1,848 right (73.7 %) | 4,008 of 10,560 right (38.0 %) |
| Real-time chirps | 1,760, one pass | 5,280, three passes |
| Real-time chirps right | 189 (10.7 %) | 620 (11.7 %) |
| Real-time mean error | 25.64 | 31.42 |
| Estimates between 30 % and 70 % | 86.6 % | 75.0 % |
| Slope of the average reading, all 16 models | 0.13 | −0.07 |
| Models whose average reading rises with the level | 14 of 16 | 4 of 16 |
| Best model | mmWave + Voice 2 - 1, 21.8 % | Three-modal 2 - 1 - 1 and 1 - 1 - 1, 17.0 % |
| mmWave standalone | 3.6 % | 5.8 % |

Accuracy is at chance in both runs. The mean error is larger now for 14 of the
16 models, and larger than the 27.3 of a constant "50 %"; on 2026-12-10 it was
slightly smaller. The four models whose readings still rise with the level are
the ones without mmWave except the voice standalone (slopes 0.07 to 0.12). The
order of the models does not carry over: the rank correlation between the 16
accuracies of the two runs is 0.15. The two runs differ in more than the
training dataset (retrained models, and one pass at room temperature against
three passes at three temperatures), so the comparison does not show what the
six-position recordings themselves changed.

**Room temperature only.** The operator states that the run of 2026-12-10 was
made with the batteries at room temperature; its logs record no temperature
either. The like-for-like comparison is therefore with session 2 alone. Both
runs have 1,760 chirps: 16 models, 11 batteries and 10 chirps per model.

| | 2026-12-10, four-position models | 2026-12-13 session 2, six-position models |
|---|---|---|
| Chirps right | 189 of 1,760 (10.7 %) | 264 of 1,760 (15.0 %) |
| Mean error | 25.64 | 29.65 |
| RMSE | 30.44 | 37.59 |
| Estimates between 30 % and 70 % | 86.6 % | 76.5 % |
| Slope of the average reading, all 16 models | 0.13 | −0.07 |
| Models whose average reading rises with the level | 14 of 16 | 4 of 16 |
| Combinations of model and battery with a chirp right | 38 of 176 | 46 of 176 |

The six-position models got 75 more chirps right, with a mean error about 4
points larger. Always answering "50 %" gives a mean error of 27.3: the run of
2026-12-10 was slightly better than that and session 2 is slightly worse. The
ten chirps of a run agree, so the chirps come in blocks of ten; counted as
combinations of model and battery with any chirp right, the gain is 46 against
38 of 176.

![Bar charts of the run of 2026-12-10 against session 2, by model and by battery level](../Screenshots/Results/real_time_comparison_room_temperature_bar_charts.png)

The run of 2026-12-10 in grey and session 2 in green: chirps right and mean
error, by model and by battery level. The tables below hold the same figures.

Model by model, highest count in session 2 first:

| Models sub-folder | Model | Right of 110, 2026-12-10 | Session 2 | Mean error, 2026-12-10 | Session 2 |
|---|---|---|---|---|---|
| 2 - 1 Fusions | mmWave + Thermal | 17 (15.5 %) | 26 (23.6 %) | 24.80 | 26.51 |
| 1 - 1 Fusions | mmWave + Voice | 12 (10.9 %) | 24 (21.8 %) | 26.96 | 30.75 |
| 2 - 1 Fusions | mmWave + Voice | 24 (21.8 %) | 22 (20.0 %) | 24.54 | 27.06 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 22 (20.0 %) | 22 (20.0 %) | 21.96 | 27.26 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 9 (8.2 %) | 22 (20.0 %) | 23.85 | 31.24 |
| 1 - 2 Fusions | mmWave + Thermal | 6 (5.5 %) | 21 (19.1 %) | 26.85 | 31.32 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 7 (6.4 %) | 16 (14.5 %) | 24.36 | 33.49 |
| 1 - 2 Fusions | Thermal + Voice | 13 (11.8 %) | 15 (13.6 %) | 26.72 | 31.13 |
| 1 - 1 Fusions | Thermal + Voice | 14 (12.7 %) | 15 (13.6 %) | 25.10 | 31.32 |
| 1 - 2 Fusions | mmWave + Voice | 16 (14.5 %) | 14 (12.7 %) | 25.60 | 30.31 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 10 (9.1 %) | 14 (12.7 %) | 25.14 | 33.18 |
| Standalone | Thermal | 5 (4.5 %) | 12 (10.9 %) | 25.40 | 26.82 |
| 2 - 1 Fusions | Thermal + Voice | 17 (15.5 %) | 12 (10.9 %) | 23.11 | 26.97 |
| Standalone | Voice | 8 (7.3 %) | 11 (10.0 %) | 31.63 | 30.78 |
| 1 - 1 Fusions | mmWave + Thermal | 5 (4.5 %) | 10 (9.1 %) | 24.40 | 31.98 |
| Standalone | mmWave | 4 (3.6 %) | 8 (7.3 %) | 29.82 | 24.26 |
| | **All 16 models** | **189 of 1,760 (10.7 %)** | **264 of 1,760 (15.0 %)** | **25.64** | **29.65** |

12 models have more chirps right in session 2, 3 have fewer and 1 the same.
The mean error is larger for 14 of the 16; only the voice and mmWave
standalones improved. The eleven models with mmWave went from 132 of 1,210
right (10.9 %) to 199 (16.4 %), and the five without it from 57 of 550 (10.4 %)
to 65 (11.8 %). The order of the models carries over in part: the rank
correlation between the 16 counts of the two runs is 0.56.

By battery level, all 16 models together:

| Battery | Right of 160, 2026-12-10 | Session 2 | Average reading, 2026-12-10 | Session 2 | Mean error, 2026-12-10 | Session 2 |
|---|---|---|---|---|---|---|
| 0 % | 4 | 0 | 36.5 % | 52.9 % | 36.47 | 52.95 |
| 10 % | 0 | 6 | 51.4 % | 41.7 % | 41.37 | 31.75 |
| 20 % | 0 | 0 | 48.5 % | 54.8 % | 28.50 | 34.82 |
| 30 % | 4 | 53 | 54.5 % | 39.4 % | 24.61 | 15.22 |
| 40 % | 63 | 7 | 32.0 % | 57.3 % | 10.60 | 17.33 |
| 50 % | 42 | 82 | 56.7 % | 52.6 % | 10.10 | 7.04 |
| 60 % | 48 | 64 | 54.6 % | 62.9 % | 8.64 | 6.29 |
| 70 % | 24 | 52 | 54.4 % | 62.7 % | 16.64 | 7.48 |
| 80 % | 4 | 0 | 60.9 % | 33.4 % | 19.16 | 46.61 |
| 90 % | 0 | 0 | 49.9 % | 44.6 % | 40.15 | 45.36 |
| 100 % | 0 | 0 | 54.2 % | 38.7 % | 45.80 | 61.28 |
| **All** | **189** | **264** | 50.3 % | 49.2 % | **25.64** | **29.65** |

In both runs the right answers are in the middle: 181 of the 189 of 2026-12-10
and 258 of the 264 of session 2 are at 30 % to 70 %, and neither run has one at
20 %, 90 % or 100 %. The six-position models spread their estimates wider, so
they land on a mid-range battery more often and read the ends worse: the 80 %
battery reads 33.4 % on average (60.9 % on 2026-12-10) and the 100 % battery
38.7 % (54.2 %). The slight rise of the average reading with the level that the
run of 2026-12-10 showed is gone. The two runs use different checkpoints and
were made on different days, so this comparison still does not show what the
six-position recordings themselves changed.

The sensor inputs of these runs were not kept: Inference Mode deletes them
after every estimate. The 33 reports and per-chirp tables
(`automated_inference_<level>_Percent_20261213_<time>.txt` and `.csv`) are in
the Drive folder
`Results/CoBas Mini Portable 11 Batteries Indoor Lab 6 Positions/Regressional Learning/In-App Inference Results/Real-Time Inference`,
in one folder per session (`Session 1 - Hot Temperature`,
`Session 2 - Room Temperature`, `Session 3 - Cold Temperature`). Beside them
are five tables made from them (`real_time_table_by_session.csv`,
`real_time_table_by_model.csv`, `real_time_table_model_by_session.csv`,
`real_time_table_by_battery_level.csv` and
`real_time_table_model_by_battery_level.csv`) and two figures of the estimate
against the true level: `real_time_predicted_vs_true.png`, one panel per
session, and `real_time_predicted_vs_true_by_model.png`, one panel per model.
Three more tables hold the comparison of session 2 with the run of 2026-12-10:
`real_time_comparison_room_temperature_overall.csv`,
`real_time_comparison_room_temperature_by_model.csv` and
`real_time_comparison_room_temperature_by_battery_level.csv`, with the same
comparison as bar charts in
`real_time_comparison_room_temperature_bar_charts.png`. The logs and tables
are not kept on the Pi. The three figures are also in this repository, in
`CoBas/Screenshots/Results`.

### Checkpoints of the ten-position recordings (2026-12-18)

On 2026-12-18 the 16 regression checkpoints of 2026-12-12 were replaced by the
16 "With 6 Positions" checkpoints of the ten-position notebooks, one for each
model and ratio (684 MB together). The notebooks in the Drive folder
"Regression-Based Learning - Indoor Lab 10 Positions Room Temperature" trained
them in Colab that day between 00:19 and 15:48 UTC, and the files were
downloaded from
`Models/CoBas Mini Portable 11 Batteries Indoor Lab 10 Positions Room Temperature Model/Regressional Learning`.
The 16 checkpoints of 2026-12-12 were deleted from the Pi after a listing
showed all 16 in their Drive folder with the same names and sizes.
All 16 load with `torch.load(..., weights_only=True)`, say
`"task": "regression"` and have one output neuron.

Each of these notebooks trains three models, and the name of the training
stands in the file name between the notebook name and `_Run_`:

| Training | Trains and validates on | Tests on |
|---|---|---|
| `One_Session` | session 4 of the ten-position recordings: positions 4 to 10 train, 2 and 3 validate | position 1 of session 4 |
| `All_Sessions` | sessions 1 to 3: positions 4 to 10 train, 1 and 2 validate | positions 1 to 3 of session 4 |
| `With_6_Positions` | as All Sessions, and the three sessions of the six-position recordings of 2026-12-11: positions 1 to 5 train, 6 validates (5,610 and 1,320 chirps in all) | the same 330 chirps of session 4 |

Only the `With_6_Positions` models were installed; the other 32 checkpoints of
that day are on Drive. Session 4 was recorded on 2026-12-16 with the battery
levels in a mixed order, and no `All_Sessions` or `With_6_Positions` model saw
it in training.

**What changed in the code.** `specs.regression_run` reads the training out of
the file name; before, a name with a training in it was not taken for a
regression model and the picker did not list the file. Any training name is
accepted, because the notebook decides the recipe and the training only says
which recordings the model learned from. The model picker shows the training
in place of the word "Regression" ("With 6 Positions · run of 2026-12-18
01:57"), and the logs carry it in the model's name. The app's default models
and Automated Real World Inference take the newest checkpoint of each model
and ratio, so both use the new models without a change.

**The notebooks' preprocessing.** All 16 notebooks were compared, definition by
definition, with the six-position notebooks of 2026-12-12 that the recipes
were last checked against. In 15 of them every function, transform and
constant that prepares an input is the same text. What changed is the reading
of the dataset, the split, the three trainings and the checks of the results.
The mmWave - Thermal notebooks for 1 - 2 and 2 - 1 now store what they do
(each image divided by 255, no normalization of the tensor), so their
checkpoints no longer make the loader warn.

The thermal standalone notebook trains a different model. Its network does not
see the thermal picture. The notebook reads the 24 x 32 sensor temperatures
back from the frame's colors (the app draws 15 to 30 °C with the 1,201 colors
of its heat map, every sensor pixel as a 20 x 20 block), cuts out the battery
(sensor rows 6 to 20, columns 4 to 13) in °C above the median of the surface
beside it (rows 5 to 19, columns 13 to 16), subtracts the average of that crop
over all thermal frames of the session, scales -1 to 1 °C to 0 to 1 and
enlarges the 15 x 10 crop to 224 x 224. `cobas_inference/thermal.py` does the
same steps. The file name is the same as the older thermal model's, so
`resolve_spec` takes this recipe when the checkpoint's `model_input` describes
a battery crop, and warns if the rows, columns or range stored there differ
from `specs.ThermalCropSpec`. The heat map stored in the notebook is equal to
the app's `CelsiusHeatMap.COLOR_STOPS`, and in all 4,400 thermal frames of the
dataset every 20 x 20 block holds one color of it.

**The session average.** The notebook takes the average over every thermal
frame of a session, all battery levels together, so one frame cannot be scored
without its session. A live estimate has no session, so the model is given a
stored average: `models/Standalone/thermal_session_average.json`, made on
2026-12-18 from the 1,100 thermal frames of session 4 with the
`thermal-reference` command above. A live estimate therefore compares the
battery with the batteries of that session, not with the other batteries of
the day. Without the file the model does not load, and the message names the
command. The model needs frames saved in the colored display from 15 to 30 °C,
the app's settings under "Thermal display": a grey frame is refused, and
another range gives wrong temperatures. Automated Real World Inference notes
in its log what the frames were compared with. The thermal model of 2026-12-24
needs no such file: see "Checkpoints trained with all datasets" below.

Which average is used makes no measurable difference to this model yet. On the
330 test chirps its mean error was 31.7 points with session 4's own average
(the notebook's way), 29.3 to 29.8 with the average of session 1, 2 or 3, 28.7
with no average and 31.7 with a running average in the order of recording.
Always answering 50 % is off by 27.3.

**Test on session 4 (2026-12-18).** Every model estimated the 330 test chirps
of its notebook on the Pi (positions 1 to 3 of session 4, ten chirps each, for
every battery level) through `Predictor.predict_paths` on one core. "Notebook"
is the "Test regression report" each notebook printed in Colab for the same
chirps, and "Validation error" is the notebook's mean error on its validation
split. Errors are in percentage points.

| Models sub-folder | Model | Run (UTC) | Validation error | Notebook: right of 330 | Notebook: mean error | Pi: right of 330 | Pi: mean error | Pi: time per chirp |
|---|---|---|---|---|---|---|---|---|
| Standalone | Thermal only | 00:19 | 14.3 | 15 | 31.657 | 15 | 31.657 | 122 ms |
| Standalone | mmWave only | 00:40 | 14.1 | 9 | 28.003 | 9 | 28.003 | 427 ms |
| Standalone | Voice only | 01:11 | 8.1 | 33 | 33.942 | 33 | 33.942 | 135 ms |
| 1 - 1 Fusions | mmWave + Thermal | 02:06 | 9.1 | 26 | 27.895 | 26 | 27.895 | 128 ms |
| 1 - 1 Fusions | mmWave + Voice | 02:43 | 10.1 | 46 | 29.001 | 46 | 29.001 | 141 ms |
| 1 - 1 Fusions | Thermal + Voice | 01:43 | 6.1 | 36 | 31.289 | 36 | 31.288 | 142 ms |
| 1 - 2 Fusions | mmWave + Thermal | 05:38 | 8.4 | 9 | 27.479 | 9 | 27.479 | 130 ms |
| 1 - 2 Fusions | mmWave + Voice | 06:14 | 9.1 | 46 | 27.728 | 46 | 27.728 | 140 ms |
| 1 - 2 Fusions | Thermal + Voice | 05:06 | 6.1 | 36 | 30.858 | 36 | 30.858 | 145 ms |
| 2 - 1 Fusions | mmWave + Thermal | 03:54 | 9.4 | 20 | 28.336 | 20 | 28.336 | 129 ms |
| 2 - 1 Fusions | mmWave + Voice | 04:30 | 9.9 | 27 | 28.474 | 27 | 28.474 | 140 ms |
| 2 - 1 Fusions | Thermal + Voice | 03:20 | 6.1 | 33 | 31.025 | 33 | 31.025 | 148 ms |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 06:57 | 7.7 | 15 | 29.591 | 15 | 29.591 | 147 ms |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 15:48 | 6.8 | 20 | 28.984 | 20 | 28.984 | 150 ms |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 15:08 | 8.0 | 18 | 28.724 | 18 | 28.724 | 150 ms |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 08:03 | 8.3 | 38 | 29.211 | 38 | 29.211 | 154 ms |

The Pi gives the figures the notebooks got in Colab: all 16 counts are equal
and all 16 mean errors agree to 0.001. Together 427 of the 5,280 estimates
were right (8.1 %, where one level in eleven is 9.1 %), and the mean error was
29.5 points, against 27.3 for answering "50 %" every time. No model follows
the battery level on this session. The validation errors are small because the
validation chirps come from the sessions the models were trained on.

The estimates follow the order in which session 4 was recorded instead.
Sessions 1 to 3 and the six-position sessions were all recorded from 100 %
down to 0 %, so in the training data a battery recorded early is a full one.
Session 4 was recorded in the order below, and the estimates, averaged over
the 16 models, fall along it: the rank correlation of the eleven mean
estimates is -0.94 with the place in the order and +0.17 with the true level.

| Place in the order of recording | True level | Right, of 480 | Mean estimate | Mean error |
|---|---|---|---|---|
| 1 | 50 % | 6 | 82.6 % | 32.6 |
| 2 | 90 % | 114 | 80.2 % | 11.4 |
| 3 | 30 % | 0 | 75.6 % | 45.6 |
| 4 | 100 % | 0 | 59.3 % | 40.7 |
| 5 | 0 % | 2 | 37.9 % | 37.9 |
| 6 | 70 % | 49 | 46.3 % | 24.0 |
| 7 | 10 % | 37 | 34.3 % | 24.6 |
| 8 | 40 % | 143 | 32.4 % | 10.8 |
| 9 | 80 % | 0 | 31.0 % | 49.0 |
| 10 | 20 % | 74 | 36.7 % | 17.1 |
| 11 | 60 % | 2 | 29.1 % | 30.9 |

"Pi: time per chirp" is the inference latency: the time from a chirp's files
to the estimate, that is, preparing the inputs and running the network. It was
timed after the test on 33 of the 330 chirps (one per battery level and
position) with two threads, as in the app; the test itself shared the prepared
inputs between models, so its own times would mislead. The mean over the 16
models is 158 ms. The mmWave standalone takes 427 ms because it runs on the
radar frame at its full size (724 x 256). The Pi was at 81 to 85 °C during the
timing, with its soft temperature limit active, so a cool Pi is somewhat
faster. No sensor ran in this test: the chirps are recordings.

The result files are on Google Drive, in
`Results/CoBas Mini Portable 11 Batteries Indoor Lab 10 Positions Room Temperature/Regressional Learning/In-App Inference/Test Dataset Run In CoBas App`:
`test_split_results_20261218_170345.txt`,
`test_split_predictions_20261218_170345.csv` (one row per model and chirp) and
the tables `test_split_table_by_model.csv` (with the latency of every model),
`test_split_table_by_battery_level.csv` and
`test_split_table_model_by_battery_level.csv`. They are not kept on the Pi.

**On the panel (2026-12-18).** The app was run on the touch panel in landscape
(480 x 320) and in portrait (320 x 480) while the checkpoints of 2026-12-12
were still installed too. It listed 32 models, on 11 pages of three in
landscape and 7 pages of five in portrait, and started on the three-modal
1 - 1 - 1 model of 2026-12-18. Every picker button was measured on every page:
the widest text is 250 pixels, in buttons of 466 and 306 pixels, and no button
is cut or overlaps another. In both orientations the thermal standalone loaded
in 1.5 s and gave a live estimate from the thermal camera, and the three-modal
model gave one from all three sensors. After the older checkpoints were
deleted the app was run again in landscape: it lists 16 models on 6 pages and
starts on the same model.

### Checkpoints trained with all datasets (2026-12-25)

On 2026-12-25 the 16 "With 6 Positions" checkpoints of 2026-12-18 were
replaced by the 16 "All Datasets" checkpoints, one for each model and ratio
(684 MB together). The notebooks in the Drive folder
"Regression-Based Learning - Indoor Lab 10 Positions Room Temperature with
Diverse Inputs/Training with All Datasets" trained them in Colab between
2026-12-24 05:32 and 2026-12-25 17:22 UTC, and the files were downloaded from
`Models/CoBas Mini Portable 11 Batteries Indoor Lab 10 Positions Room Temperature with Diverse Inputs Model/Regressional Learning/Training with All Datasets`.
The "2 - 1 Fusions" folder there holds two mmWave + Voice runs; the later one
(18:14 UTC) was installed, which is the one the notebooks' table of results
names. The 16 checkpoints of 2026-12-18 were deleted from the Pi after a
listing showed all 16 in their Drive folder with the same names and sizes. All
16 new files load with `torch.load(..., weights_only=True)`, say
`"task": "regression"` and have one output neuron.

**The training.** Each notebook trains one model, named `All_Datasets` in the
file name, on nine sessions: the three sessions of the six-position recordings
of 2026-12-11 (positions 1 to 5 train, position 6 validates) and sessions 1 to
6 of the ten-position recordings (positions 3 to 10 train, positions 1 and 2
validate). That is 8,580 training and 1,980 validation chirps. The test is the
whole of session 7, recorded on 2026-12-23 with the battery levels in a mixed
order: 1,100 chirps that no training, validation or reference used. No
training input is changed at random any more.

**The notebooks use this package.** They no longer carry preprocessing code of
their own. A notebook clones this repository at commit `8be271e`, imports
`cobas_inference` from it and makes every training, validation and test input
with its functions, so a model is trained on what the app gives it. The
checkpoint records the commit (`cobas_inference_commit`), the notebook, the
training and the split. Before training a notebook checks that its input
tensor is the app's on sample chirps; after training, that the saved file
loads in the app's code and gives the same estimates. Its test figures come
from `Predictor.predict_paths`, chirp by chirp, as on the Pi. A recipe in this
package must therefore not change for a checkpoint that is already trained.

**The thermal standalone's reference.** The model of 2026-12-18 compared every
frame with the average of its own session, the test session included. This
model compares every frame with one average, made from its 8,580 training
frames only. The notebook stores it twice: as `thermal_session_average.json`
beside the model, and in the checkpoint (`thermal_reference_celsius`, with the
number of frames and the SHA-256 of the file). `thermal.load_reference` now
takes the checkpoint's own reference first (`thermal.reference_from_checkpoint`)
and looks for the file only when a checkpoint carries none, as the model of
2026-12-18 does. So a model can no longer be read against a file that another
model left in its folder: on 2026-12-25 the folder still held the session 4
average of the older model. That file was then replaced by the new model's
own, whose SHA-256 is the one in the checkpoint. `inspect` prints what a model
will be compared with, `thermal-reference` refuses to write a file for a model
that carries its own reference, and the logs note "thermal is compared with
the average of 8,580 thermal frames (the model's training frames, stored in
its checkpoint)".

**Nothing else changed in the code for these models.** `specs.regression_run`
reads "All Datasets" out of the file name as it reads any training. The model
picker shows "All Datasets · run of 2026-12-24 15:08", and the app's default
models and Automated Real World Inference take the newest checkpoint of each
model and ratio. The metadata of the 16 checkpoints was compared with that of
the checkpoints of 2026-12-18: the task, the levels, the scale and the clip
range are the same, and no checkpoint makes the loader warn.

**The notebooks' test and the Pi.** The notebook columns are the notebooks' own
figures on the 1,100 chirps of session 7. On 2026-12-25 the Pi read 110 of
those chirps with every model, one of each battery level and position, and
each estimate was compared with the one in the notebook's
`Session 7 estimates.csv`.

| Models sub-folder | Model | Run (UTC) | Validation error | Notebook: right of 1,100 | Notebook: within ±10% | Notebook: mean error | Pi against notebook: largest difference, 110 chirps |
|---|---|---|---|---|---|---|---|
| Standalone | mmWave | 12-24 05:32 | 16.5 | 126 (11.5 %) | 299 (27.2 %) | 27.1 | 0.0001 |
| Standalone | Thermal | 12-24 15:06 | 17.8 | 83 (7.5 %) | 283 (25.7 %) | 30.4 | 0.0002 |
| Standalone | Voice | 12-24 13:57 | 11.9 | 96 (8.7 %) | 243 (22.1 %) | 34.9 | 0.0213 |
| 1 - 1 Fusions | mmWave + Thermal | 12-24 15:56 | 11.5 | 135 (12.3 %) | 362 (32.9 %) | 26.6 | 0.0000 |
| 1 - 1 Fusions | mmWave + Voice | 12-24 15:25 | 12.5 | 117 (10.6 %) | 342 (31.1 %) | 28.9 | 0.0083 |
| 1 - 1 Fusions | Thermal + Voice | 12-24 16:16 | 9.2 | 98 (8.9 %) | 309 (28.1 %) | 27.1 | 0.0236 |
| 1 - 2 Fusions | mmWave + Thermal | 12-24 18:42 | 10.6 | 148 (13.5 %) | 336 (30.5 %) | 26.2 | 0.0000 |
| 1 - 2 Fusions | mmWave + Voice | 12-24 19:04 | 12.5 | 104 (9.5 %) | 331 (30.1 %) | 29.7 | 0.0096 |
| 1 - 2 Fusions | Thermal + Voice | 12-24 19:35 | 9.5 | 102 (9.3 %) | 266 (24.2 %) | 27.3 | 0.0353 |
| 2 - 1 Fusions | mmWave + Thermal | 12-24 17:53 | 12.6 | 123 (11.2 %) | 338 (30.7 %) | 27.4 | 0.0000 |
| 2 - 1 Fusions | mmWave + Voice | 12-24 18:14 | 13.0 | 84 (7.6 %) | 311 (28.3 %) | 29.2 | 0.0068 |
| 2 - 1 Fusions | Thermal + Voice | 12-25 17:22 | 9.0 | 116 (10.5 %) | 348 (31.6 %) | 25.9 | 0.0239 |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 12-24 20:08 | 9.8 | 157 (14.3 %) | 340 (30.9 %) | 26.4 | 0.0158 |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 12-24 21:25 | 9.6 | 158 (14.4 %) | 368 (33.5 %) | 25.6 | 0.0134 |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 12-24 20:52 | 9.1 | 225 (20.5 %) | 393 (35.7 %) | 25.4 | 0.0099 |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 12-24 20:41 | 11.2 | 145 (13.2 %) | 385 (35.0 %) | 27.7 | 0.0070 |
| | **All 16 models** | | | **2,017 of 17,600 (11.5 %)** | **5,254 (29.9 %)** | **27.8** | **0.0353** |

The Pi gives the notebooks' estimates: the largest difference is 0.035 points,
and for all 16 models it counts the same chirps right and within ±10% as the
notebook does on those 110.

A chirp is right when the battery level nearest to the estimate is the true
one, and within ±10% when it is the true one or the one next to it. Together
2,017 of the 17,600 estimates were right (11.5 %, where one level in eleven is
9.1 %) and 5,254 were within ±10% (29.9 %, where guessing a level gives
25.6 %). The mean error was 27.8 points, against 27.3 for answering "50 %"
every time. The notebooks read a result against two lines: no skill (9.1 %,
25.6 %, 27.3 points) and a real signal (25 % right, 50 % within ±10%, a mean
error of 15 points or less). No model reaches the second line on any measure;
the nearest is the three-modal 1 - 2 - 1 model with 20.5 %, 35.7 % and 25.4
points. The validation errors are small because the validation chirps come
from the sessions the models were trained on.

Over the 16 models the mean estimate lies between 35.3 % and 54.3 % for every
battery level, so 1,489 of the 2,017 right answers are at 30 %, 40 % and 50 %
and none is at 0 % or 100 %. Session 7 was recorded in the order 40, 90, 20,
80, 50, 10, 70, 30, 0, 100, 60 %, and the rank correlation of the eleven mean
estimates is -0.69 with the place in that order and +0.40 with the true level.

**Session 7 on the Pi (2026-12-25).** After the check above the Pi read
session 7 with all 16 models the way the app reads a chirp:
`Predictor.check_inputs`, `model_input` and `predict_input`, one chirp and one
model at a time. The test took three chirps of every placement, chirps 1, 5
and 10 of each of the 10 positions of the 11 battery levels. That is 330 of the
session's 1,100 chirps per model and 5,280 estimates, the size of the test of
2026-12-18. All 1,100 chirps with all 16 models are 17,600 estimates, which
would take about 100 minutes on this Pi: it has no fan and pauses to cool, and
the first five models took 37 minutes. The test was cut to this size after
those five had read the whole session.

| Models sub-folder | Model | Notebook: right of 330 | Notebook: within ±10% | Notebook: mean error | Pi: right of 330 | Pi: within ±10% | Pi: mean error | Pi against notebook: largest difference | Pi: time per chirp |
|---|---|---|---|---|---|---|---|---|---|
| Standalone | mmWave | 39 | 90 | 27.048 | 39 | 90 | 27.048 | 0.0001 | 454 ms |
| Standalone | Thermal | 22 | 86 | 30.636 | 22 | 86 | 30.636 | 0.0002 | 102 ms |
| Standalone | Voice | 22 | 70 | 35.738 | 22 | 70 | 35.738 | 0.0275 | 148 ms |
| 1 - 1 Fusions | mmWave + Thermal | 40 | 112 | 26.510 | 40 | 112 | 26.510 | 0.0001 | 131 ms |
| 1 - 1 Fusions | mmWave + Voice | 34 | 104 | 28.677 | 34 | 104 | 28.677 | 0.0220 | 154 ms |
| 1 - 1 Fusions | Thermal + Voice | 37 | 96 | 26.779 | 37 | 96 | 26.779 | 0.0312 | 154 ms |
| 1 - 2 Fusions | mmWave + Thermal | 46 | 103 | 26.103 | 46 | 103 | 26.103 | 0.0000 | 126 ms |
| 1 - 2 Fusions | mmWave + Voice | 33 | 98 | 29.773 | 33 | 98 | 29.773 | 0.0140 | 135 ms |
| 1 - 2 Fusions | Thermal + Voice | 28 | 91 | 26.646 | 28 | 91 | 26.646 | 0.0691 | 143 ms |
| 2 - 1 Fusions | mmWave + Thermal | 35 | 106 | 27.237 | 35 | 106 | 27.237 | 0.0001 | 127 ms |
| 2 - 1 Fusions | mmWave + Voice | 24 | 98 | 28.992 | 24 | 98 | 28.993 | 0.0116 | 136 ms |
| 2 - 1 Fusions | Thermal + Voice | 39 | 111 | 25.100 | 39 | 111 | 25.100 | 0.0353 | 141 ms |
| 1 - 1 - 1 Fusions | mmWave + Thermal + Voice | 50 | 107 | 26.017 | 50 | 107 | 26.017 | 0.0072 | 148 ms |
| 1 - 1 - 2 Fusions | mmWave + Thermal + Voice | 51 | 114 | 25.376 | 51 | 114 | 25.377 | 0.0463 | 146 ms |
| 1 - 2 - 1 Fusions | mmWave + Thermal + Voice | 69 | 119 | 25.365 | 69 | 119 | 25.365 | 0.0072 | 148 ms |
| 2 - 1 - 1 Fusions | mmWave + Thermal + Voice | 43 | 117 | 27.607 | 43 | 117 | 27.607 | 0.0057 | 147 ms |
| | **All 16 models** | **612** | **1,622** | **27.73** | **612** | **1,622** | **27.73** | **0.0691** | **159 ms** |

The Pi gives the figures the notebooks got in Colab on the same chirps: all 16
counts of right chirps and all 16 counts within ±10% are equal, the mean errors
agree to 0.001, and the largest difference between the two estimates of one
chirp is 0.069 points. Together 612 of the 5,280 estimates were right (11.6 %)
and 1,622 were within ±10% (30.7 %), with a mean error of 27.7 points, which
is the picture of the notebooks' whole session above. No chirp's files differed
from what a model was trained on.

The five models that had read the whole session before the test was cut gave
the notebooks' figures on all 1,100 chirps as well:

| Models sub-folder | Model | Pi: right of 1,100 | Pi: within ±10% | Pi: mean error | Notebook: right | Notebook: within ±10% | Notebook: mean error | Largest difference |
|---|---|---|---|---|---|---|---|---|
| Standalone | mmWave | 126 | 299 | 27.073 | 126 | 299 | 27.073 | 0.0001 |
| Standalone | Thermal | 83 | 283 | 30.380 | 83 | 283 | 30.380 | 0.0002 |
| Standalone | Voice | 96 | 243 | 34.878 | 96 | 243 | 34.878 | 0.1175 |
| 1 - 1 Fusions | mmWave + Thermal | 135 | 362 | 26.632 | 135 | 362 | 26.632 | 0.0001 |
| 1 - 1 Fusions | mmWave + Voice | 117 | 342 | 28.914 | 117 | 342 | 28.914 | 0.0260 |

By battery level, over the 16 models and the 330 chirps of each:

| Battery level | Right, of 480 | Within ±10% | Mean estimate | Mean error |
|---|---|---|---|---|
| 0 % | 0 | 10 | 36.3 % | 36.3 |
| 10 % | 4 | 40 | 44.0 % | 34.0 |
| 20 % | 28 | 96 | 49.4 % | 29.5 |
| 30 % | 219 | 403 | 34.9 % | 8.2 |
| 40 % | 78 | 258 | 48.5 % | 16.4 |
| 50 % | 142 | 352 | 51.2 % | 10.7 |
| 60 % | 18 | 110 | 36.9 % | 23.2 |
| 70 % | 82 | 181 | 48.8 % | 21.7 |
| 80 % | 37 | 148 | 54.5 % | 25.6 |
| 90 % | 4 | 24 | 50.5 % | 39.5 |
| 100 % | 0 | 0 | 40.2 % | 59.8 |

The mean estimate lies between 34.9 % and 54.5 % for every level, so 439 of
the 612 right answers are at 30 %, 40 % and 50 % and none is at 0 % or 100 %.

"Pi: time per chirp" is the inference latency: the time from a chirp's files
to the estimate, that is, preparing the inputs and running the network. It was
timed after the test on 33 chirps per model (three per battery level) as the
app runs a model: its thread limits (`CpuLimits`) set first and two threads
for the network. The mean over the 16 models is 159 ms, where the timing of
2026-12-18 gave 158 ms. Preparing the inputs takes 6 to 32 ms and the network
97 to 131 ms. The mmWave standalone takes 454 ms (413 ms at the median)
because it runs on the radar frame at its full size (724 x 256). The Pi was at
60 to 81 °C during the timing. A first timing that evening gave a mean of
184 ms and was replaced: it ran without the app's thread limits, held to two
cores, on a Pi at 79 to 85 °C, and there the models that read voice took 155
to 161 ms in the network, which they do not in the app. No sensor ran in this
test: the chirps are recordings.

The result files are on Google Drive, in
`Results/CoBas Mini Portable 11 Batteries Indoor Lab 10 Positions Room Temperature with Diverse Inputs/Regressional Learning/In-App Inference/Test Dataset Run In CoBas App`:
`test_split_results_20261225_200206.txt`,
`test_split_predictions_20261225_200206.csv` (one row per model and chirp) and
the tables `test_split_table_by_model.csv` (with the latency of every model),
`test_split_table_by_battery_level.csv` and
`test_split_table_model_by_battery_level.csv`. They have the columns of the
files of 2026-12-18 and, last, the counts within ±10%. They are not kept on
the Pi.

**On the panel (2026-12-25).** The app was run on the touch panel in portrait
(320 x 480) after the older checkpoints were deleted. It lists 16 models on 4
pages of five and starts on the three-modal 1 - 1 - 1 model of 2026-12-24. One
battery went through Automated Real World Inference with one chirp per model:
all 16 models gave an estimate from the live sensors in 1 min 11 s, in 3.0 to
3.3 s per model run and 5.3 s for the first, which also loads the audio
libraries. The thermal standalone loaded in 0.4 s. An estimate with a ground
truth and two chirps followed on the default model. The battery's log, the
session's log and the match log of that run carry the counts within ±10%. The
level entered was a stand-in for a battery whose charge was not known, so the
run shows that the models and the logs work, not how right the estimates are.

## Inference report

[INFERENCE_REPORT.md](INFERENCE_REPORT.md) is the latest full test of the app's
inference (2026-11-09): 1,731 of the 1,760 files of the CoBas Latest Dataset
read correctly (98.4 %) across the 16 `.pth` models, with accuracy by model,
model type and battery level, one file per model opened on the
real screen (16 of 16), and a live estimate on the real sensors.

## Phase 1 results (2026-11-07, Raspberry Pi 5)

The ONNX figures below are a record of the 2026-11-07 runs. ONNX loading and
export were removed on 2026-11-09, when every model became a PyTorch
checkpoint; the one ONNX copy in use gave the same answers as its `.pth`
(largest probability difference 5.75e-08 over 110 files).

Since 2026-11-09 the device holds only the latest dataset, Oct 21 "10 Battery
4 Positions Outside Dataset", and all testing uses it. The Oct 16 "ELB
Outside" dataset was removed from the device that day, so the Oct 16 figures
below are a record of the 2026-11-07 runs and cannot be re-run here.

**Parity.** Regenerating the training images from the raw chirp files matches
the notebook output byte for byte for every resize, the floor-quantized
spectrogram and all fusion arithmetic; the round-to-nearest spectrograms
differ by one grey level on 8 of 65,536 pixels.
The device therefore feeds the network what it was trained on.

**Speed.** ResNet-18 forward pass, 4 threads: PyTorch ≈ 175 ms median, ONNX
Runtime ≈ 190 ms. Whole chirp (spectrogram + resizes + fusion + network) ≈
250–450 ms, well inside the 2 s chirp period. ONNX export works
(`export-onnx`) and agrees with PyTorch to 1e-11, but gives no speedup here.

**Accuracy by dataset** (three-modal 1-1-1 model, 25 chirps per session):

| Dataset | Relationship to training | Per-chirp accuracy | Session votes |
|---|---|---|---|
| Oct 21 "4 Positions" | the sessions the model was trained on | 100 % (275/275, every 8th chirp so all four positions are covered) | all correct, confidence ≈ 1.0 |
| Oct 16 "ELB Outside" | different day, never seen | **8.4 % (23/275), chance is 9.1 %** | every session votes "100 %" |

The two-modal 1-1 models behave the same way on the unseen Oct 16 sessions
(25 chirps per session, 275 chirps):

| Model | Per-chirp accuracy | Session votes |
|---|---|---|
| mmWave-Thermal | 9.8 % (27/275) | every session votes "60 %" |
| mmWave-Voice | 9.1 % (25/275) | every session votes "10 %" |
| Thermal-Voice | 9.1 % (25/275) | every session votes "60 %" at confidence ≈ 0.99 |

On the unseen day the models are confidently wrong (three-modal mean
confidence 0.69 when wrong; mmWave-Voice and Thermal-Voice above 0.9), so
confidence is not a usable reliability signal either.

**Full check (2026-11-07, every 8th chirp, 12 per session, both datasets).**
All 16 checkpoints load, run on the fixture chirp and predict its true label
(100 %); per-chirp latency including preprocessing is 106–322 ms on the Pi 5
with four threads, and the ONNX export agrees with PyTorch to 1e-11. A real
chirp on the device through the three-modal model returned "Battery Level:
50%" (`Screenshots/8.png`). Accuracy per model:

| Model | Oct 21 sessions (trained on) | Oct 16 sessions (unseen) | Unseen-day votes |
|---|---|---|---|
| Three-modal 1-1-1 | 100 % (132/132) | 9.1 % | all "100 %" |
| mmWave-Thermal 1-1 | 100 % (132/132) | 9.8 % | all "60 %" |
| mmWave-Voice 1-1 | 99.2 % (131/132) | 9.1 % | all "10 %" |
| Thermal-Voice 1-1 | 96.2 % (127/132) | 9.1 % | all "60 %" |
| Standalone thermal | 99.2 % (131/132) | 9.8 % | all "50 %" |
| Standalone mmWave | 98.5 % (130/132) | 5.3 % | "60 %" or "10 %" |
| Standalone voice | 97.7 % (129/132) | 8.3 % | mostly "40 %" |

Chance is 9.1 %. The integration is correct (every model reproduces its
training-day behaviour through the device pipeline); the models themselves do
not transfer to a different recording day, and the standalone models are no
exception. The clearest
measurable shift between the two days is the thermal channel: mean thermal
frame colour is (0, 134, 233) on Oct 16 versus (2, 213, 208) on Oct 21 while
the logged temperatures differ by only 1–2 °C, which is what the absolute
temperature-to-colour mapping of the thermal renderer predicts. mmWave
brightness and audio level are similar between the days.

Conclusion for deployment: the current checkpoints recognise the recording
session, not the battery level, and must be retrained with several sessions
per class (and validated leave-one-session-out) before Inference Mode can show
a trustworthy number. The pipeline itself is ready; `replay` is the harness for
that validation.

## Local File Inference check (2026-11-09, latest dataset only)

Eleven files per model: the first chirp of each battery level's session in
the Oct 21 "4 Positions" dataset, opened through the Local File Inference
recipe with `replay --as-files --stride 200 --limit 1`.

| Model | File opened | Correct |
|---|---|---|
| Standalone thermal | thermal frame | 11/11 |
| Standalone mmWave | mmWave frame | 10/11 (40 % read as 30 %) |
| Standalone voice | voice recording, converted to its spectrogram | 11/11 |
| Three-modal 1-1-1 | fused PNG | 11/11 |
| mmWave-Thermal 1-1 | fused PNG | 11/11 |
| mmWave-Voice 1-1 | fused PNG | 10/11 (40 % read as 30 %) |
| Thermal-Voice 1-1 | fused PNG | 10/11 (90 % read as 80 %) |

On all 77 chirps the file gives the same answer as the raw chirp through
`replay`, so the three misses are the models' own, not the file path.

The screen itself was also driven on the Pi: for each battery level one
thermal frame and one mmWave frame (a different chirp per level) were opened
by tapping through the file browser, and all 22 read-outs matched the
recorded level.

These are sessions the models were trained on, so this checks that the screen
and its recipe work; it says nothing about a new recording day.

### CoBas Latest Dataset (2026-11-09)

`/home/tailab/Datasets/CoBas/CoBas Latest Dataset` was built from the same Oct
21 dataset with `build-latest-dataset`: 16 checkpoints × 11 battery levels × 10
files = 110 files per model, 1,760 in total (140 MB). Each level's ten chirps
are numbers 11, 31, … 191 of its session, so all four positions are covered.
The standalone models' folders hold unchanged copies of the saved thermal
frames, mmWave frames and voice recordings (the voice model's 110 files are
the WAV recordings, which the app converts to spectrograms); the fusion
models' folders hold fused images. `check-latest-dataset` reads 1,731 of
1,760 correctly:

| Models sub-folder | Model folder | Correct of 110 |
|---|---|---|
| Standalone | CoBas Thermal Model | 107 |
| Standalone | CoBas mmWave Model | 110 |
| Standalone | CoBas Voice Reflection Recognition Model | 110 |
| 1 - 1 - 1, 1 - 1 - 2, 1 - 2 - 1 and 2 - 1 - 1 Fusions | CoBas mmWave Thermal Voice Fusion Model | 110 each |
| 1 - 1, 1 - 2 and 2 - 1 Fusions | CoBas mmWave Thermal Fusion Model | 110 each |
| 1 - 1 Fusions | CoBas mmWave and Voice Fusion Model | 109 |
| 1 - 2 Fusions | CoBas mmWave and Voice Fusion Model | 110 |
| 2 - 1 Fusions | CoBas mmWave and Voice Fusion Model | 107 |
| 1 - 1 Fusions | CoBas Thermal and Voice Model | 106 |
| 1 - 2 Fusions | CoBas Thermal and Voice Model | 102 |
| 2 - 1 Fusions | CoBas Thermal and Voice Model | 100 |

The misses are the models' own: the Thermal and Voice ratio folders give the
same 102 and 100 from the raw chirps, and reading their folder ratio the other
way round drops them to chance (10 and 12 of 110). The misses and the date are
kept beside the files in `check_results_2026-11-09.txt`. The three standalone
models were checked on the final build; the fusion models' images are
byte-identical to the build that was checked earlier the same day.

On the Pi, a thermal image, a mmWave frame, a voice recording and a fused
image from this dataset were each opened through the Local File Inference
screen with their own model, and all four were read correctly.

The 1 - 2 and 2 - 1 mmWave Thermal checkpoints make the loader warn that their
stored description (mmWave min-max, ImageNet normalization) differs from the
registry recipe. The registry recipe is the one that fits them: it reads
110/110 on these chirps, while the stored description reads 10 and 13 of 110.
