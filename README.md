# CoBas

CoBas is a contactless battery sensing prototype. It combines near-ultrasonic
acoustic signals, IWR6843AOP mmWave range-angle responses and synchronized
thermal imaging to estimate the state of charge of a lithium-ion battery
without touching it.

This repository holds the Raspberry Pi app that records and reads a battery,
the inference package behind it, the training notebooks, and the signal
processing tools. The latest test of the app's inference is the
[inference report](#inference-report) below: 1,731 of 1,760 files read
correctly (98.4 %) across the 16 models.

## The Battery Reader app

The app runs on a Raspberry Pi 5 with a touchscreen (today a 3.5-inch SPI panel
of 480×320 pixels standing upright next to an HDMI monitor; the app finds the
panel, turns it to portrait and lays itself out for 320×480, see
[the panel's orientation](#the-touch-panels-orientation)), a TI IWR6843AOP
mmWave radar, a Melexis MLX90642 thermal camera (on the Pi's I2C header,
through an MCP2221A USB-to-I2C bridge, or on an Arduino Nano ESP32 over USB,
see [below](#the-thermal-camera-over-usb)), a USB speaker and a USB
microphone. Start it from the repository root:

```bash
./run-cobas.sh
```

It asks how it will be used:

- **Data Collection** records labelled chirps for training. For each chirp it
  saves a voice recording, a thermal frame and a mmWave frame under
  `Captures/<N>_Percent_Battery/Session_…/`, optionally pausing between battery
  positions.
- **Inference** plays a chirp, runs the selected model on what the sensors
  captured, and shows "Battery Level: N%". A classifier names one of eleven
  levels; a regression model gives the level to one decimal. The captures are
  not kept on disk.
  A ground truth (the battery's real level) can be set on the Inference setup
  tab; each session then writes how many chirps matched it, and how many were
  within ±10% (the level nearest to the estimate is the real one or the one
  next to it), to `Inference Logs/inference_matches_<session name>.txt` in the
  app folder.
- **Automated Real World Inference**, an option on the Inference setup tab,
  takes one battery through every model without further taps. Turned on, it
  asks for the battery's real level and the chirps per model (10 by default,
  which is 160 chirps for the 16 models), runs a live estimate with each model
  in turn, writes the results to
  `Inference Logs/automated_inference_<level>_Percent_<date>_<time>.txt` and
  `.csv`, and asks whether to repeat with another battery. "No" turns the
  option off. The logs count the chirps each model got right and, since
  2026-12-25, the chirps within ±10%. They give the latency of every model
  run, from the start of its sensor run to its estimate, and its average over
  the battery; when the option goes off, a session log averages it over all
  the batteries. They also give the model's own time (preparing the inputs,
  the network, loading), the processor's temperature and the app's memory. The
  [inference README](CoBas/Inference/README.md#automated-real-world-inference-2026-12-10)
  describes it.
- **Local File Inference**, a tab in Inference mode, estimates the battery
  level of one file already on disk: a thermal image, a mmWave frame, a fused
  image, or a voice recording, which is converted to its spectrogram first.

Set `COBAS_APP_MODE=collect` or `COBAS_APP_MODE=infer` to skip the question.

| | |
|---|---|
| ![Startup](CoBas/Screenshots/1.png) Choosing the mode | ![Live sensors](CoBas/Screenshots/7.png) Live sensors during a chirp |
| ![Live result](CoBas/Screenshots/8.png) Result of a live estimate | ![Thermal image](CoBas/Screenshots/9.png) Local File Inference: a thermal image |
| ![Voice recording](CoBas/Screenshots/17.png) A voice recording converted and read | ![File browser](CoBas/Screenshots/13.png) The touch file browser |

All 21 screenshots are in [`CoBas/Screenshots`](CoBas/Screenshots) and are
described in the [inference README](CoBas/Inference/README.md#screenshots).

## Setting up

The launcher expects a Python virtual environment in `.venv` at the repository
root. Install PyTorch for the CPU, then the packages listed in the two
requirements files:

```bash
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/bin/python -m pip install -r "CoBas/requirements.txt" -r "CoBas/Inference/requirements.txt"
```

`ffmpeg` and `gcc` must be on the system: the app uses `ffmpeg` for the thermal
video and compiles the thermal camera driver with `gcc`.

### Power

Power the Pi from a 5 V 5 A USB-C supply (the official 27 W one). With a 3 A
supply the Pi 5 allows its four USB ports 600 mA in total, and a model run
makes the 5 V rail dip. The radar board then resets in the middle of a
capture: it drops off USB and comes back unconfigured, and the kernel log
shows `usb 1-1: USB disconnect` and `hwmon: Undervoltage detected!`. This is
what "the mmWave shuts down mid-chirp" turned out to be on the lab's Pi, which
reports a 3 A supply. A powered USB hub for the radar is the other remedy.

```bash
vcgencmd get_config usb_max_current_enable
```

prints `1` when the Pi has found a 5 A supply and `0` otherwise, and

```bash
vcgencmd get_throttled
```

has bit 16 set (`0x10000`) once an under-voltage has happened since boot.

The app also copes with a weak supply by itself:

- NumPy, OpenCV and PyTorch are held to two worker threads each
  (`CpuLimits.py`). Four busy cores were what dipped the rail; with two an
  estimate is no slower (about 170 ms a chirp instead of 240 ms on the Pi).
- The radar driver reconnects on its own. When the board resets it reopens
  both serial ports, sends the configuration again and carries on, so a reset
  costs a second or two of radar frames instead of the capture. The status
  line reads "mmWave radar reset; reconnecting. Check its USB power" while it
  does. After six resets within a minute the capture stops with that advice.

### The thermal camera over USB

The camera is an I2C sensor. It can sit on the Pi's I2C header (`/dev/i2c-1`,
the default) or hang off an **MCP2221A** USB-to-I2C bridge, which frees the
header and lets the camera be placed on a longer USB lead. Wire the camera's
SDA, SCL, VDD and GND to the bridge's SDA, SCL, 3.3 V and GND. The camera is a
3.3 V part, so the bridge's I/O must run at 3.3 V. SDA and SCL need pull-up
resistors to 3.3 V somewhere on the bus; if neither board carries them, 4.7 kΩ
resistors do.

The app talks to the bridge directly through its USB HID node, so no kernel
module is needed, but that node is root-only by default. Install the udev rule
once, then unplug and replug the bridge:

```bash
sudo install -m 0644 CoBas/Hardware/99-mcp2221a.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger
```

The user running the app must be in the `plugdev` group (the default user on
Raspberry Pi OS and Ubuntu is). With the rule in place the app finds the bridge
by itself: `lsusb` lists it as `04d8:00dd`, and the info panel reads
"Thermal live (MCP2221A)" once frames arrive. Without a bridge the app uses the
I2C header as before.

| Variable | Effect |
|---|---|
| `MLX90642_TRANSPORT` | `auto` (default: an Arduino if plugged in, else a bridge, else the header), `serial`, `mcp2221` or `i2c` |
| `MLX90642_SERIAL_PORT` | the Arduino's port, for example `/dev/ttyACM1`, when there are several |
| `MLX90642_MCP2221_HIDRAW` | the bridge's node, for example `/dev/hidraw3`, when there are several bridges |
| `MLX90642_I2C_BUS` | the header bus, for example `/dev/i2c-0`, when the camera is not on `/dev/i2c-1` |

The standalone camera viewer in `CoBas/Hardware` takes the same choice as
`--transport auto|serial|mcp2221|i2c`. On a kernel that ships the `hid_mcp2221`
driver the bridge appears as an ordinary I2C adapter instead; the app notices
that too and reads it through the I2C transport.

### The thermal camera on an Arduino

The third way to attach the camera is an **Arduino Nano ESP32** (ABX00083)
running the sketch in [`CoBas/Hardware/arduino-mlx90642`](CoBas/Hardware/arduino-mlx90642).
The board reads the sensor itself with the same Melexis driver and streams
every frame to the Pi over its USB-C port, where it appears as a serial port.
Wire the camera to the board with four jumpers: SDA to **A4**, SCL to **A5**,
GND to **GND**, and the camera board's VCC to **VBUS** (the 5 V from USB; the
sensor itself is a 3.3 V part and the Nano ESP32 speaks 3.3 V on A4/A5).

Flashing needs [`arduino-cli`](https://arduino.github.io/arduino-cli/) with the
`arduino:esp32` core, and the board's DFU interface made accessible once:

```bash
sudo install -m 0644 CoBas/Hardware/99-arduino-nano-esp32.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger
```

```bash
arduino-cli core update-index && arduino-cli core install arduino:esp32
```

```bash
CoBas/Hardware/arduino-mlx90642/build.sh
```

The build script compiles the sketch against the driver in
`CoBas/Hardware/mlx90642-library` and flashes the board it finds by Arduino's
USB vendor ID. With the board plugged in the app picks it before the bridge
and the header (`MLX90642_TRANSPORT=serial` forces it, `MLX90642_SERIAL_PORT`
names the port), and the info panel reads "Thermal live (Arduino)". The
board prints its own state as `#` lines on the same port, for example when
the sensor does not acknowledge, and the app shows the last of them in its
error message.

The models are not in the repository (about 45 MB each). Copy them to
`CoBas/Inference/models/<folder>/<name>.pth`, keeping the folder names
(`Standalone`, `1 - 1 Fusions`, `1 - 1 - 1 Fusions`, and so on): the folder name
is the fusion ratio. Every model is a PyTorch checkpoint, `.pth` or `.pt`.
The regression checkpoints go in the same folders under the file names the
training notebooks gave them.

## Starting at boot

To have the app start whenever the Pi boots to its desktop, run this once from
the repository root:

```bash
./install-autostart.sh
```

It writes `~/.config/autostart/cobas.desktop`, which the desktop session runs
at login; `./install-autostart.sh --remove` undoes it. The app keeps covering
the touch panel if the screen layout changes after it has started, for example
when an HDMI monitor is detected a little later than the panel at boot.

## The touch panel's orientation

The panel stands upright: the app starts it in portrait (320×480) and stacks
the two sensor views, the capture controls and the thermal controls instead of
placing them side by side, with About and Window on the System tab. Until a
rotation is chosen it uses "Portrait, upside down" (the panel turned by 270
degrees; the default since 2026-12-18, plain portrait before). **Settings
→ Screen** offers Landscape, Portrait and the two upside-down variants;
applying one turns the panel and relaunches the app in the same mode (and, in
Data Collection, for the same battery), laid out for the new shape. The choice
is kept in `~/.config/cobas/display.json` and the app turns the panel again
every time it starts, so it survives a reboot. In the app folder,
`python Display.py` prints the panel and the saved rotation, and
`python Display.py 0` turns the panel to landscape without starting the app.

How it works, for whoever maintains the Pi:

- The rotation is a compositor transform that the app sets with `wlr-randr` on
  the panel's output (`SPI-1`); the `piscreen` overlay in
  `/boot/firmware/config.txt` stays at `rotate=0`. The kanshi profiles in
  `~/.config/kanshi/config` name no transform for `SPI-1`, so kanshi keeps
  whatever the app set when it re-applies a profile (at login, and when the
  HDMI monitor is detected).
- labwc turns touch input with the output the touchscreen is mapped to
  (`<touch mapToOutput="SPI-1">` in `~/.config/labwc/rc.xml`), so the touch
  calibration stays as the udev rule sets it
  (`/etc/udev/rules.d/99-hosyond-touch-calibration.rules`, fitted in
  landscape) and needs no change for any rotation.

## Models

The app runs 16 ResNet-18 regression checkpoints, one for each model and
ratio below. Each gives the battery level as a number such as 57.3 %, and the
app starts on the three-modal 1 - 1 - 1 model. They were trained on 2026-12-24
and 2026-12-25 on nine recording sessions: the three sessions of the
six-position recordings of 2026-12-11 and sessions 1 to 6 of the ten-position
recordings (2026-12-15 to 2026-12-21). Their file names carry `All_Datasets`,
the name of that training in the notebooks, and the model picker shows it.
Their notebooks make every training input with this repository's own inference
code (`cobas_inference`, at a commit the checkpoint names), so a model is
trained on what the app gives it.

They were installed on 2026-12-25 in place of the 16 `With_6_Positions`
checkpoints of 2026-12-18, which were trained on six of those sessions. Those,
the 16 of 2026-12-12 (trained on the six-position recordings alone) and the 16
of 2026-12-10 before them (trained on the four-position recordings of
2026-12-09) are now on Google Drive only.

| Model | What it reads | Ratios |
|---|---|---|
| CoBas Thermal Model | a thermal camera image | standalone |
| CoBas mmWave Model | a mmWave range-angle frame | standalone |
| CoBas Voice Reflection Recognition Model | the spectrogram of a voice recording | standalone |
| CoBas mmWave Thermal Fusion Model | mmWave and thermal, fused into one image | 1 - 1, 1 - 2, 2 - 1 |
| CoBas mmWave and Voice Fusion Model | mmWave and voice, fused | 1 - 1, 1 - 2, 2 - 1 |
| CoBas Thermal and Voice Model | thermal and voice, fused | 1 - 1, 1 - 2, 2 - 1 |
| CoBas mmWave Thermal Voice Fusion Model | all three, fused | 1 - 1 - 1, 1 - 1 - 2, 1 - 2 - 1, 2 - 1 - 1 |

The thermal model does not read the picture, as the first thermal models did.
It reads the battery's temperatures out of the frame's colors and compares
them with one average of its training frames, which its checkpoint carries.

Until 2026-12-10 the device held 16 older checkpoints as well, one for each
model and ratio above: classifiers trained on the recordings of 2026-10-21,
which read the level as one of 11 classes (0 % to 100 % in steps of 10 %).
They were removed from the device that day, so the model lists show
regression models only. The app and the inference package still load a
classifier if its file is put back.

**The installed checkpoints (2026-12-25).** Their notebooks test on session 7
of the ten-position recordings, recorded on 2026-12-23 with the battery levels
in a mixed order, which no training, validation or reference used: 1,100
chirps per model. In the notebooks' own test the nearest battery level was the
true one for 2,017 of the 17,600 estimates (11.5 %, where one level in eleven
is 9.1 %). For 5,254 (29.9 %) it was the true one or the one next to it, which
the notebooks call within ±10%; guessing a level gives 25.6 %. The mean errors
run from 25.4 to 34.9 points, against 27.3 for answering "50 %" every time.
The three-modal 1 - 2 - 1 model does best (20.5 % right, 35.7 % within ±10%,
mean error 25.4). On 2026-12-25 the Pi read three chirps of every placement of
that session with every model, 330 chirps per model and 5,280 estimates, and
gave the notebooks' figures on the same chirps: all 16 counts of right and
within-±10% chirps are equal and the mean errors agree to 0.001 (612 right,
1,622 within ±10%, mean error 27.7 points). Five of the models read all 1,100
chirps and gave the notebooks' counts on those too. One chirp takes a model
159 ms on average, from its files to the estimate. The tables are in the
[inference README](CoBas/Inference/README.md#checkpoints-trained-with-all-datasets-2026-12-25).

**The checkpoints of 2026-12-18.** Their notebooks test on session 4
of the ten-position recordings, recorded on 2026-12-16 with the battery levels
in a mixed order, which no training used: 330 chirps per model. In the
notebooks' own test reports the nearest battery level was the true one for 427
of the 5,280 estimates (8.1 %, where one level in eleven is 9.1 %), and the
mean errors run from 27.5 to 33.9 points, against 27.3 for answering "50 %"
every time. No model follows the battery level on a session it has not seen.
On 2026-12-18 all 16 read that test on the Pi and gave the same figures: all
16 counts are equal and all 16 mean errors agree to 0.001. The estimates
follow the order in which session 4 was recorded, not the charge (rank
correlation -0.94 against +0.17 with the true level); every training session
was recorded from 100 % down to 0 %. One chirp takes a model 158 ms on
average, from its files to the estimate.
All 16 notebooks were compared with those of 2026-12-12: 15 prepare their
inputs with the same code, and the thermal standalone is a new model, described
in the
[inference README](CoBas/Inference/README.md#checkpoints-of-the-ten-position-recordings-2026-12-18).

**The checkpoints of 2026-12-12.** Their notebooks train on positions
1 to 4, choose the best epoch on position 5 and test on position 6, which the
models never saw: 660 chirps per model. On 2026-12-13 all 16 read that test
split on the Pi. For 4,008 of the 10,560 estimates the nearest battery level
was the true one (38.0 %), with a mean error of 9.6 percentage points. The
three Thermal + Voice ratios did best (48.8 % to 52.0 % right) and the mmWave
standalone worst (9.5 %, where one level in eleven is 9.1 %). The three
recording sessions differ: 52.1 % of the chirps of session 1 were right,
40.1 % of session 2 and 21.7 % of session 3. The Pi gives the figures the
notebooks got in Colab: 15 of the 16 counts are equal (one model reads 321
right against 322), all 16 mean errors agree to 0.001, and no estimate differs
from the notebook's own by more than 0.13 points. The test position is new to
the models, but it comes from the same three sessions as the training chirps,
so this is not a test on a new day; the real-time runs below are. The tables
are in the
[inference README](CoBas/Inference/README.md#test-split-of-the-six-position-recordings-2026-12-13).

**Real-time results of the checkpoints of 2026-12-12 (2026-12-13).** The same day,
two days after the training recordings, the eleven batteries were each run
through Automated Real World Inference three times with 10 chirps per model:
5,280 chirps that did not exist when the models were trained. The operator
named the three passes by the temperature of the batteries (hot, room
temperature and cold); the logs record no temperature. The models did not
follow the battery level in any of them. 620 chirps were right (11.7 %, where
one level in eleven is 9.1 %), and the mean error was 31.4 points, against
27.3 for answering "50 %" every time. 75.0 % of all estimates lie between
30 % and 70 % whichever battery was measured.

| | Test split (unseen position) | Real time (new day) |
|---|---|---|
| Chirps right, all 16 models | 4,008 of 10,560 (38.0 %) | 620 of 5,280 (11.7 %) |
| Mean error, all 16 models | 9.6 points | 31.4 points |
| Best model | Thermal + Voice 1 - 2, 52.0 % | Three-modal 2 - 1 - 1 and 1 - 1 - 1, 17.0 % |
| mmWave standalone | 9.5 % | 5.8 % |
| Lowest model | mmWave standalone, 9.5 % | mmWave standalone, 5.8 % |

| Session | Batteries | Chirps right | Mean error |
|---|---|---|---|
| 1 | Hot | 197 of 1,760 (11.2 %) | 28.08 points |
| 2 | Room temperature | 264 of 1,760 (15.0 %) | 29.65 points |
| 3 | Cold | 159 of 1,760 (9.0 %) | 36.51 points |

![Estimate against true battery level in the three sessions](CoBas/Screenshots/Results/real_time_predicted_vs_true.png)

Every chirp of the three sessions against the level of its battery, with the
mean estimate at each level in blue. A model that followed the battery would
lie on the grey line.

The ten chirps of one model on one battery agree with one another, but the
same model on the same battery level reads differently from one session to the
next, by 24 points in the median. Each temperature was run once, so the
figures cannot tell the temperature from the session. Against the real-time
run of 2026-12-10 below, accuracy is still at chance (10.7 % then) and the
mean error is larger (25.6 points then). The operator states that the run of
2026-12-10 was made at room temperature. Against session 2 alone, 1,760 chirps
in each, the checkpoints of 2026-12-12 got 264 chirps right where the earlier ones
got 189 (15.0 % against 10.7 %), with a mean error of 29.65 points against
25.64. The tables by session, model and battery level and this comparison are
in the
[inference README](CoBas/Inference/README.md#real-time-results-of-the-six-position-models-2026-12-13),
with a third figure that shows every model on its own.

![Bar charts of the run of 2026-12-10 against session 2, by model and by battery level](CoBas/Screenshots/Results/real_time_comparison_room_temperature_bar_charts.png)

The two runs at room temperature: the run of 2026-12-10 in grey and session 2
of 2026-12-13 in green, with chirps right and mean error by model and by
battery level.

**The earlier checkpoints (2026-12-10).** The figures in the rest of this
section were measured with the 16 regression checkpoints of 2026-12-10, before
they were replaced, and are kept as a record of them.

On 2026-12-10 those 16 regression models read the test split their training notebooks held out,
10 % of the dataset (110 or 118 chirps per model). For 1,362 of the 1,848
estimates the nearest battery level was the true one (73.7 %); that is what
"right" means here. The eleven models that use mmWave got
80.5 % to 99.2 % of their chirps right, with a mean error of 1.0 to 2.8
percentage points. The five that do not (thermal, voice and thermal with
voice) got 23.6 % to 40.9 % right, with a mean error of 9.7 to 12.8. The Pi
gives the same figures as the notebooks did in Colab. The test chirps come
from the same recording day and positions as the training chirps, so this is
not a test on a new day. The tables are in the
[inference README](CoBas/Inference/README.md#test-split-2026-12-10), with the
checks on the touch panel
[above them](CoBas/Inference/README.md#trained-checkpoints-2026-12-10).

**Real-time results on unseen data.** The same day, a day after the training
recordings, the eleven batteries were each run through Automated Real World
Inference with 10 chirps per model: 1,760 chirps that did not exist when the
models were trained. The models did not follow the battery level. 189 chirps
were right (10.7 %, where one level in eleven is 9.1 %), and the mean error
was 25.6 points, against 27.3 for answering "50 %" every time. 86.6 % of all
estimates lie between 30 % and 70 % whichever battery was measured.

| | Test split (same recordings) | Real time (new session) |
|---|---|---|
| Chirps right, all 16 models | 1,362 of 1,848 (73.7 %) | 189 of 1,760 (10.7 %) |
| Mean error, all 16 models | 4.7 points | 25.6 points |
| Best model | mmWave standalone, 99.2 % | mmWave + Voice 2 - 1, 21.8 % |
| mmWave standalone | 99.2 % | 3.6 % |
| Lowest model | Voice standalone, 23.6 % | mmWave standalone, 3.6 % |

Every chirp was estimated from the right inputs, and the ten chirps of one
model on one battery agree with one another, so the app and noise are not the
cause. The tables by model and by battery level are in the
[inference README](CoBas/Inference/README.md#real-time-results-on-unseen-data-2026-12-10).

**What the accuracy figures mean.** The inference report below is the test of
the 16 older classifiers and is kept as a record of them. They were trained on
recordings made on one day (2026-10-21), and the report tests them on files
from those same recordings. On recordings from a different day, tested on
2026-11-07, they were at chance (about 9 %); the figures are in the
[inference README](CoBas/Inference/README.md#phase-1-results-2026-11-07-raspberry-pi-5).
The regression models of 2026-12-10 did the same: good on the test split of
their own recordings, at chance on a new session the next day. The app and its
pipeline work; the models need more recording sessions before their readings
can be trusted outside the recordings they were trained on. The checkpoints of
2026-12-12 are the first trained on three sessions and tested on a position
they never saw. They got 38.0 % right on that position, and on a new day,
2026-12-13, they were at chance too (11.7 %). The checkpoints of 2026-12-18
were trained on six sessions and tested on a seventh: they were at chance on
it as well (8.1 %). The checkpoints of 2026-12-24 and 2026-12-25 were trained
on nine sessions and tested on a tenth: 11.5 % right and 29.9 % within one
level, a little above guessing (9.1 % and 25.6 %), with a mean error of 27.8
points, where answering "50 %" every time gives 27.3.

## Inference report

Test of the Battery Reader app's inference on the CoBas Latest Dataset, run on
2026-11-09 on the Raspberry Pi 5 (aarch64, Python 3.13.5, PyTorch 2.15.0 CPU, 4 threads)
after every model was made a PyTorch checkpoint.

### Result

- **1,731 of 1,760 files read correctly (98.4 %)**, with 0 errors, across 16 models.
  The 29 misses are 1.6 % of the files.
- 10 of the 16 models read every one of their files (100.0 %); the lowest is 90.9 %.
- On the real app screen, one file per model: **16 of 16 (100.0 %)** read-outs matched.
- All 110 voice recordings (100.0 %) were converted to spectrograms by the app and read correctly.
- A live estimate on the real sensors ran end to end with the default model and showed "Battery Level: 50%".

The models were trained on the same Oct 21 recordings this dataset is made from,
so these figures show that the app runs every model correctly on them. They do
not show how the models would do on a new recording day.

### Model files

All 16 models are PyTorch checkpoints with the `.pth` extension (`.pt` is accepted
as well). Before this test the 1 - 1 - 1 folder also held an ONNX copy of its
checkpoint, and the app used that copy for live estimates by default. It was
compared with the `.pth` beside it on that model's 110 dataset files (the same
answer on all 110; largest probability difference 5.75e-08) and then removed,
together with the ONNX loading and export code. The default model for live
estimates is now the `.pth` checkpoint.

### What was tested

The dataset is `~/Datasets/CoBas/CoBas Latest Dataset`: for each of the 16 models,
10 files for each of the 11 battery levels (0 % to 100 %), 110 per model. The
standalone models' files are unchanged copies of saved thermal frames, mmWave
frames and voice recordings; the fusion models' files are fused images made with
each checkpoint's own weights. The expected answer is the battery level in the
folder name.

1. **Every file.** All 1,760 files went through the app's Local File Inference
   code, the part behind the screen that loads the chosen model, converts a
   voice recording to its spectrogram and classifies the file. Each file was
   read by its own model.
2. **The screen.** The real app was run on the Pi's display. For each model the
   model was chosen with the picker's buttons and one file from its folder was
   opened with the file browser's buttons, each at a different battery level.
3. **A live estimate.** "Start Estimate" was pressed once with the default
   model: the radar, thermal camera, speaker and microphone captured one chirp
   and the app classified it.

### Results by model

| Models sub-folder | Model | Checkpoint | Correct of 110 | Accuracy | Time per file |
|---|---|---|---|---|---|
| Standalone | CoBas mmWave Model | `CoBas_mmWave_model.pth` | 110 | 100.0 % | 433 ms |
| Standalone | CoBas Thermal Model | `CoBas_thermal_model.pth` | 107 | 97.3 % | 161 ms |
| Standalone | CoBas Voice Reflection Recognition Model | `CoBas_voice_reflection_recognition_model.pth` | 110 | 100.0 % | 241 ms |
| 1 - 1 Fusions | CoBas mmWave Thermal Fusion Model | `CoBas_mmwave_thermal_fusion_model.pth` | 110 | 100.0 % | 145 ms |
| 1 - 1 Fusions | CoBas mmWave and Voice Fusion Model | `CoBas_mmwave_and_voice_fusion_model.pth` | 109 | 99.1 % | 149 ms |
| 1 - 1 Fusions | CoBas Thermal and Voice Model | `CoBas_thermal_and_voice_model.pth` | 106 | 96.4 % | 153 ms |
| 1 - 2 Fusions | CoBas mmWave Thermal Fusion Model | `CoBas_mmwave_thermal_fusion_model.pth` | 110 | 100.0 % | 150 ms |
| 1 - 2 Fusions | CoBas mmWave and Voice Fusion Model | `CoBas_mmwave_and_voice_fusion_model.pth` | 110 | 100.0 % | 149 ms |
| 1 - 2 Fusions | CoBas Thermal and Voice Model | `CoBas_thermal_and_voice_model.pth` | 102 | 92.7 % | 152 ms |
| 2 - 1 Fusions | CoBas mmWave Thermal Fusion Model | `CoBas_mmwave_thermal_fusion_model.pth` | 110 | 100.0 % | 155 ms |
| 2 - 1 Fusions | CoBas mmWave and Voice Fusion Model | `CoBas_mmwave_and_voice_fusion_model.pth` | 107 | 97.3 % | 154 ms |
| 2 - 1 Fusions | CoBas Thermal and Voice Model | `CoBas_thermal_and_voice_model.pth` | 100 | 90.9 % | 154 ms |
| 1 - 1 - 1 Fusions | CoBas mmWave Thermal Voice Fusion Model | `CoBas_mmwave_thermal_voice_fusion_model.pth` | 110 | 100.0 % | 154 ms |
| 1 - 1 - 2 Fusions | CoBas mmWave Thermal Voice Fusion Model | `CoBas_mmwave_thermal_voice_fusion_model.pth` | 110 | 100.0 % | 154 ms |
| 1 - 2 - 1 Fusions | CoBas mmWave Thermal Voice Fusion Model | `CoBas_mmwave_thermal_voice_fusion_model.pth` | 110 | 100.0 % | 164 ms |
| 2 - 1 - 1 Fusions | CoBas mmWave Thermal Voice Fusion Model | `CoBas_mmwave_thermal_voice_fusion_model.pth` | 110 | 100.0 % | 155 ms |
| | **All 16 models** | | **1,731 of 1,760** | **98.4 %** | |

Time per file is the whole step on the Pi: reading the file, preparing it
(for a voice recording, computing the spectrogram) and running the network.

### Results by model type

The same results with the fusion ratios of each model type added together.

| Model type | Models | Correct | Accuracy |
|---|---|---|---|
| CoBas Thermal Model | 1 | 107 of 110 | 97.3 % |
| CoBas mmWave Model | 1 | 110 of 110 | 100.0 % |
| CoBas Voice Reflection Recognition Model | 1 | 110 of 110 | 100.0 % |
| CoBas mmWave Thermal Fusion Model | 3 | 330 of 330 | 100.0 % |
| CoBas mmWave and Voice Fusion Model | 3 | 326 of 330 | 98.8 % |
| CoBas Thermal and Voice Model | 3 | 308 of 330 | 93.3 % |
| CoBas mmWave Thermal Voice Fusion Model | 4 | 440 of 440 | 100.0 % |
| **All** | **16** | **1,731 of 1,760** | **98.4 %** |

### Results by battery level

| Battery level | Correct of 160 | Accuracy |
|---|---|---|
| 0 % | 160 | 100.0 % |
| 10 % | 160 | 100.0 % |
| 20 % | 149 | 93.1 % |
| 30 % | 159 | 99.4 % |
| 40 % | 160 | 100.0 % |
| 50 % | 160 | 100.0 % |
| 60 % | 149 | 93.1 % |
| 70 % | 159 | 99.4 % |
| 80 % | 157 | 98.1 % |
| 90 % | 158 | 98.8 % |
| 100 % | 160 | 100.0 % |
| **All levels** | **1,731 of 1,760** | **98.4 %** |

Each level has 160 files: 10 for each of the 16 models.

### The 29 misses

| Model | File | Recorded | Read as |
|---|---|---|---|
| Standalone / CoBas Thermal Model | `Thermal_Image_80_Percent_Position_2_001.png` | 80 % | 100 % |
| Standalone / CoBas Thermal Model | `Thermal_Image_80_Percent_Position_2_021.png` | 80 % | 100 % |
| Standalone / CoBas Thermal Model | `Thermal_Image_80_Percent_Position_2_041.png` | 80 % | 100 % |
| 1 - 1 Fusions / CoBas mmWave and Voice Fusion Model | `Fused_Image_20_Percent_Position_4_001.png` | 20 % | 30 % |
| 1 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_1_011.png` | 20 % | 10 % |
| 1 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_3_011.png` | 20 % | 10 % |
| 1 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_3_031.png` | 20 % | 30 % |
| 1 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_4_041.png` | 20 % | 30 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_2_001.png` | 60 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_2_041.png` | 60 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_3_011.png` | 60 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_4_001.png` | 60 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_4_021.png` | 60 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_70_Percent_Position_4_041.png` | 70 % | 80 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_90_Percent_Position_2_001.png` | 90 % | 100 % |
| 1 - 2 Fusions / CoBas Thermal and Voice Model | `Fused_Image_90_Percent_Position_4_001.png` | 90 % | 100 % |
| 2 - 1 Fusions / CoBas mmWave and Voice Fusion Model | `Fused_Image_20_Percent_Position_4_001.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas mmWave and Voice Fusion Model | `Fused_Image_20_Percent_Position_4_041.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas mmWave and Voice Fusion Model | `Fused_Image_30_Percent_Position_4_001.png` | 30 % | 20 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_1_011.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_3_011.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_4_001.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_20_Percent_Position_4_041.png` | 20 % | 30 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_2_001.png` | 60 % | 100 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_2_041.png` | 60 % | 100 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_3_011.png` | 60 % | 90 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_4_001.png` | 60 % | 100 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_4_021.png` | 60 % | 100 % |
| 2 - 1 Fusions / CoBas Thermal and Voice Model | `Fused_Image_60_Percent_Position_4_041.png` | 60 % | 100 % |

The Thermal and Voice models account for 22 of them (75.9 %), the mmWave and
Voice models for 4 (13.8 %) and the Thermal model for 3 (10.3 %). By battery
level, 11 are at 20 % and 11 at 60 % (75.9 % between them). These are the models' own errors: the two
weakest models give the same counts (102 and 100) when the raw chirps are
classified directly, and a fused image opened from disk reaches the network
exactly as the chirp would.

### The screen check

| Model chosen in the picker | File opened | Folder says | Screen showed | Seconds |
|---|---|---|---|---|
| Standalone · mmWave only (pth) | `mmWave_Frame_30_Percent_Position_1_011.jpg` | 30 % | 30 % | 0.8 |
| Standalone · Thermal only (pth) | `Thermal_Image_70_Percent_Position_2_021.png` | 70 % | 70 % | 0.2 |
| Standalone · Voice only (pth) | `Voice_Recording_0_Percent_Position_3_031.wav` | 0 % | 0 % | 1.4 |
| 1 - 1 Fusions · mmWave + Thermal (pth) | `Fused_Image_40_Percent_Position_4_041.png` | 40 % | 40 % | 0.6 |
| 1 - 1 Fusions · mmWave + Voice (pth) | `Fused_Image_80_Percent_Position_2_001.png` | 80 % | 80 % | 0.2 |
| 1 - 1 Fusions · Thermal + Voice (pth) | `Fused_Image_10_Percent_Position_3_011.png` | 10 % | 10 % | 0.2 |
| 1 - 2 Fusions · mmWave + Thermal (pth) | `Fused_Image_50_Percent_Position_4_021.png` | 50 % | 50 % | 0.2 |
| 1 - 2 Fusions · mmWave + Voice (pth) | `Fused_Image_90_Percent_Position_1_031.png` | 90 % | 90 % | 0.2 |
| 1 - 2 Fusions · Thermal + Voice (pth) | `Fused_Image_20_Percent_Position_2_041.png` | 20 % | 20 % | 0.2 |
| 2 - 1 Fusions · mmWave + Thermal (pth) | `Fused_Image_60_Percent_Position_4_001.png` | 60 % | 60 % | 0.2 |
| 2 - 1 Fusions · mmWave + Voice (pth) | `Fused_Image_100_Percent_Position_1_011.png` | 100 % | 100 % | 0.2 |
| 2 - 1 Fusions · Thermal + Voice (pth) | `Fused_Image_30_Percent_Position_2_021.png` | 30 % | 30 % | 0.3 |
| 1 - 1 - 1 Fusions · mmWave + Thermal + Voice (pth) | `Fused_Image_70_Percent_Position_3_031.png` | 70 % | 70 % | 0.2 |
| 1 - 1 - 2 Fusions · mmWave + Thermal + Voice (pth) | `Fused_Image_0_Percent_Position_4_041.png` | 0 % | 0 % | 0.2 |
| 1 - 2 - 1 Fusions · mmWave + Thermal + Voice (pth) | `Fused_Image_40_Percent_Position_2_001.png` | 40 % | 40 % | 0.2 |
| 2 - 1 - 1 Fusions · mmWave + Thermal + Voice (pth) | `Fused_Image_80_Percent_Position_3_011.png` | 80 % | 80 % | 0.2 |

All 16 read-outs matched (100.0 %). Seconds run from the file being tapped to
the read-out. In most rows the model was already in memory, because choosing a
model re-reads the file that is open, so these times are mostly the reading
itself. No pointer or keyboard input reached the app during the run.

### The live estimate

- Model: 1 - 1 - 1 Fusions · mmWave + Thermal + Voice (pth) (`CoBas_mmwave_thermal_voice_fusion_model.pth`), the app's default.
- Read-out: "Battery Level: 50%", 7.3 seconds after pressing Start Estimate.
- Nothing was left on disk: the temporary capture folder was removed.

The charge of the battery on the rig was not known to the test, so this shows
that the live path works with the `.pth` model, not that the reading is right.

### Repeating the test

```bash
.venv/bin/python -m cobas_inference check-latest-dataset "/home/tailab/Datasets/CoBas/CoBas Latest Dataset"
```

run from `CoBas/Inference` classifies every file with its own model and prints
the count and the misses for each model. It takes about five and a half minutes
on the Pi.

The same report is kept on its own in
[`CoBas/Inference/INFERENCE_REPORT.md`](CoBas/Inference/INFERENCE_REPORT.md).

## What is in this repository

| Folder | Contents |
|---|---|
| `CoBas/CoBas Battery Reader V1.0 App` | the touchscreen app: capture, live inference and Local File Inference |
| `CoBas/Inference` | the `cobas_inference` package and command line, its [README](CoBas/Inference/README.md) and the inference report |
| `CoBas/Screenshots` | screenshots of the app taken on the Pi; `Results` holds the figures of the real-time results |
| `CoBas/Machine Learning` | the training notebooks |
| `CoBas/mmWave` | radar configuration, raw I/Q logging and range-angle processing |
| `CoBas/Hardware` | the standalone thermal camera scripts, the MLX90642 driver with its I2C-header and MCP2221A transports, the Arduino Nano ESP32 sketch, and the udev rules for both USB paths |
| `CoBas/Pulse Generation` | the chirp generators |
| `CoBas/Voice Processing`, `CoBas/Video Processing`, `CoBas/Dataset Tools` | preprocessing pipelines |
| `Old Code` | code from the earlier papers |

The [inference README](CoBas/Inference/README.md) has the detail: the command
line (`replay`, `build-latest-dataset`, `check-latest-dataset`), each model's
preprocessing recipe, how Local File Inference treats each kind of file, and
the list of reliability fixes made to the app.

## Authors

Deniz Karya Acikbas, Pedro Callado de Paiva, Selase Doku, Nitin Shankar Madhu,
Chuka Ezeoke, Clark Friese, Ahmad Jayeb, Lucas Hammermeister, Ningyue Mao,
Xuan Zhou and Xiao Zhang.

© 2026 Trustworthy AIoT Lab, University of Michigan-Dearborn. All rights reserved.
