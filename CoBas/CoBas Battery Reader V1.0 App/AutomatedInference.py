"""Automated Real World Inference: one battery through every model, hands off.

An option on the Inference setup tab. Turned on, it asks for the battery's
real level and the number of chirps per model, then runs a live estimate with
each installed model in turn (its own chirps for every model, through the same
capture path as Start Estimate), writes one log for the battery to the
Inference Logs folder and asks whether to repeat for another battery. "No"
turns the option off again.

Every model reads its own inputs (one, two or all three of the mmWave frame,
the thermal frame and the voice recording). The inference engine checks each
chirp's files against the model that is about to read them
(``cobas_inference.preprocess.check_inputs``); what the model was given is
written beside its estimates.

The logs carry latencies. A model run's latency is the time from the start of
its sensor run to its estimate, that is, until its last chirp was estimated.
A battery's log gives it for every model and averages it over the battery's
model runs. From the moment the option is turned on until it goes off again is
one session: when it ends, a session log averages the latency over all its
model runs and lists the batteries.

Beside the chirps a model got right, the logs count the chirps within ±10%:
those whose level is the battery's or the one next to it, the training
notebooks' second measure (``InferenceMode.within_ten``).
"""

from __future__ import annotations

import csv
import subprocess
import time
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import ttk

from InferenceMode import (FAMILY_LABELS, GROUND_TRUTH_LEVELS, INFERENCE_THREADS, MATCH_LOGS_FOLDER, WITHIN_POINTS,
                           discover_models, level_of, run_latency, stage_text, stage_times, within_ten)
from Style import is_portrait, px
from TouchUI import NumberControl, TouchDialog, dialogs

TITLE = "Automated Real World Inference"
DEFAULT_CHIRPS_PER_MODEL = 10
MAX_CHIRPS_PER_MODEL = 50  # as for a single estimate
STOP_TEXT = "Stop Automated"
MODEL_POLL_MS = 150
NEXT_MODEL_DELAY_MS = 300
RETRY_DELAY_MS = 1500
MAX_ATTEMPTS = 2  # a model whose session gave no estimate at all is tried once more
RADAR_STOP_TIMEOUT_SECONDS = 30.0
SECONDS_PER_CHIRP = 2.0
SECONDS_AROUND_A_MODEL = 2.5  # loading the model, starting and stopping the sensors (measured 2.3 to 2.4)


def automated_models(choices):
    """One model for every model type and fusion ratio: its newest regression checkpoint, else its classifier.

    With the sixteen classifiers and the sixteen regression models installed
    this gives the sixteen regression models, the later training.
    """
    newest = {}
    for choice in choices:
        key = (choice.path.parent, choice.family)
        if key not in newest or (choice.regression, choice.run) > (newest[key].regression, newest[key].run):
            newest[key] = choice
    return [choice for choice in choices if newest[(choice.path.parent, choice.family)] is choice]


def estimated_minutes(model_count, chirps):
    return max(1, round(model_count * (chirps * SECONDS_PER_CHIRP + SECONDS_AROUND_A_MODEL) / 60.0))


def mean(values):
    """The mean of the values that are there; None when there is none."""
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def seconds_text(value):
    return "-" if value is None else f"{value:.1f} s"


# --------------------------------------------------------------------------- #
# The state of the device, for the conditions a battery was measured under
# --------------------------------------------------------------------------- #

# vcgencmd get_throttled: what the Pi holds back for now (bits 0 to 3) and has since it started (bits 16 to 19).
THROTTLE_BITS = ((0, "under-voltage"), (1, "frequency capped"), (2, "throttled"), (3, "soft temperature limit"))


def cpu_celsius():
    """The processor's temperature in °C; None where the system does not report one."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled_flags():
    """The Pi's throttling flags; None where they cannot be read (not a Pi, or no vcgencmd)."""
    try:
        output = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(output.strip().split("=")[1], 16)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def throttle_text(flags):
    """What the Pi was holding back for when the flags were read: 'none', or for example 'throttled'."""
    if flags is None:
        return "not reported"
    now = [name for bit, name in THROTTLE_BITS if flags >> bit & 1]
    before = [name for bit, name in THROTTLE_BITS if flags >> (bit + 16) & 1]
    return (", ".join(now) or "none") + (f" (since the Pi started: {', '.join(before)})" if before else "")


def app_memory_mb():
    """(what the app holds now, the most it has held since it started) in MB; None where /proc does not say."""
    held = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                held[line[:5]] = int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return held.get("VmRSS"), held.get("VmHWM")


def celsius_text(value):
    return "-" if value is None else f"{value:.1f} °C"


def megabytes_text(value):
    return "-" if value is None else f"{value:.0f} MB"


# --------------------------------------------------------------------------- #
# The dialog
# --------------------------------------------------------------------------- #

class AutomatedSetupDialog(TouchDialog):
    """Battery level and chirps per model for one run. Finishes with (level, chirps), or None when cancelled."""

    def __init__(self, parent, model_count, chirps=DEFAULT_CHIRPS_PER_MODEL):
        super().__init__(parent, TITLE, width=700, height=440)
        self.model_count = model_count
        self.level = None
        self.chirps = tk.StringVar(master=self, value=str(chirps))
        ttk.Label(self.body, text="Battery level (the real level of the battery under test)",
                  style="PanelText.TLabel", wraplength=self.text_width).pack(anchor="w")
        levels = ttk.Frame(self.body, style="Panel.TFrame")
        levels.pack(fill="x", pady=(px(2), px(6)))
        columns = 4 if is_portrait() else 6  # eleven levels: three rows on a portrait panel, two on a landscape one
        for column in range(columns):
            levels.columnconfigure(column, weight=1, uniform="level")
        self.level_buttons = {}
        for index, level in enumerate(GROUND_TRUTH_LEVELS):
            button = ttk.Button(levels, text=f"{level}%", style="Tool.TButton",
                                command=lambda value=level: self.select_level(value))
            button.grid(row=index // columns, column=index % columns, sticky="nsew", padx=2, pady=2)
            self.level_buttons[level] = button
        ttk.Label(self.body, text="Chirps per model", style="PanelText.TLabel").pack(anchor="w")
        NumberControl(self.body, self.chirps, "Chirps per model", minimum=1,
                      maximum=MAX_CHIRPS_PER_MODEL).pack(fill="x", pady=(0, px(4)))
        self.summary = ttk.Label(self.body, style="PanelText.TLabel", wraplength=self.text_width)
        self.summary.pack(anchor="w", pady=(0, px(6)))
        actions = ttk.Frame(self.body, style="Panel.TFrame")
        actions.pack(side="bottom", fill="x")
        ttk.Button(actions, text="Cancel", style="Tool.TButton", command=self.cancel).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        self.start = ttk.Button(actions, text="Start", style="Primary.TButton", command=self.accept, state="disabled")
        self.start.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.chirps.trace_add("write", lambda *_: self.refresh_summary())
        self.refresh_summary()

    def chirp_count(self):
        try:
            count = int(self.chirps.get())
        except ValueError:
            return None
        return count if 1 <= count <= MAX_CHIRPS_PER_MODEL else None

    def select_level(self, level):
        self.level = level
        for value, button in self.level_buttons.items():
            button.configure(style="Primary.TButton" if value == level else "Tool.TButton")
        self.refresh_summary()

    def refresh_summary(self):
        count = self.chirp_count()
        if count is None:
            self.summary.configure(text=f"Chirps per model must be 1 to {MAX_CHIRPS_PER_MODEL}.")
        else:
            total = self.model_count * count
            self.summary.configure(text=(
                f"{self.model_count} models × {count} chirps = {total} chirps for this battery, "
                f"about {estimated_minutes(self.model_count, count)} min."
            ))
        self.start.configure(state="normal" if count is not None and self.level is not None else "disabled")

    def accept(self):
        count = self.chirp_count()
        if count is not None and self.level is not None:
            self.finish((self.level, count))


# --------------------------------------------------------------------------- #
# The log of one battery
# --------------------------------------------------------------------------- #

@dataclass
class ModelRun:
    """What one model made of its chirps."""
    choice: object  # InferenceMode.ModelChoice
    outcomes: list = field(default_factory=list)  # InferenceMode.ChirpOutcome, one per chirp
    final_label: str | None = None  # the combined estimate's level, e.g. '50%'
    final_text: str | None = None  # what the screen showed: '50%' or '47.9%'
    problem: str | None = None  # why the session ended early or gave nothing
    seconds: float = 0.0
    attempts: int = 1
    load_seconds: float | None = None  # how long the model took to load before its run

    @property
    def kind(self):
        return "Regression" if self.choice.regression else "Classifier"

    @property
    def estimated(self):
        return [outcome for outcome in self.outcomes if outcome.label is not None]

    @property
    def latency(self):
        """Seconds from the start of this model's sensor run to its estimate; None when no chirp was estimated."""
        return run_latency(self.outcomes)


def outcome_value(outcome):
    """A chirp's estimate as a number: a regression model's percent, or the level a classifier named."""
    if outcome.percent is not None:
        return float(outcome.percent)
    level = level_of(outcome.label)
    return None if level is None else float(level)


@dataclass
class AutomatedLog:
    """One battery: every model's chirps against the level the operator entered."""
    level: int
    chirps_per_model: int
    model_count: int
    started_at: datetime
    runs: list = field(default_factory=list)
    finished_at: datetime | None = None
    end_reason: str | None = None  # None when every model ran
    # The conditions the battery was measured under: the processor's temperature at the start and the end,
    # the Pi's throttling flags and the app's memory at the end (see read_device_state).
    celsius_start: float | None = None
    celsius_end: float | None = None
    throttled: int | None = None
    memory_mb: float | None = None
    memory_peak_mb: float | None = None

    def read_device_state(self):
        """Take the readings of the end of the run; called once, just before the log is written."""
        self.celsius_end = cpu_celsius()
        self.throttled = throttled_flags()
        self.memory_mb, self.memory_peak_mb = app_memory_mb()

    # -- counting --------------------------------------------------------------

    def is_right(self, outcome):
        return outcome.label is not None and level_of(outcome.label) == self.level

    def right(self, run):
        return sum(1 for outcome in run.outcomes if self.is_right(outcome))

    def is_within(self, outcome):
        """Within ±10%: the chirp's level is the battery's or the one next to it."""
        return within_ten(outcome.label, self.level)

    def within(self, run):
        return sum(1 for outcome in run.outcomes if self.is_within(outcome))

    def errors(self, run):
        values = [outcome_value(outcome) for outcome in run.estimated]
        return [abs(value - self.level) for value in values if value is not None]

    @property
    def requested(self):
        return self.model_count * self.chirps_per_model

    @property
    def estimated(self):
        return sum(len(run.estimated) for run in self.runs)

    @property
    def total_right(self):
        return sum(self.right(run) for run in self.runs)

    @property
    def total_within(self):
        return sum(self.within(run) for run in self.runs)

    @property
    def latencies(self):
        """The latency of every model run that gave an estimate, in seconds."""
        return [run.latency for run in self.runs if run.latency is not None]

    @property
    def average_latency(self):
        """The battery's average latency per model run; None when no model gave an estimate."""
        return mean(self.latencies)

    @property
    def stem(self):
        """The name of this battery's log files, without the extension."""
        return f"automated_inference_{self.level}_Percent_{self.started_at:%Y%m%d_%H%M%S}"

    def summary(self):
        """One line for the screen."""
        text = f"{self.estimated} of {self.requested} chirps estimated, {self.total_right} right for {self.level}%"
        return text + (f" ({self.end_reason})" if self.end_reason else "")

    # -- text ------------------------------------------------------------------

    @staticmethod
    def model_name(run):
        return FAMILY_LABELS.get(run.choice.family, run.choice.family)

    @staticmethod
    def inputs_of(run):
        """(what the model was given, notes) over the run's chirps, each distinct text once."""
        given = list(dict.fromkeys(outcome.inputs for outcome in run.estimated if outcome.inputs))
        notes = list(dict.fromkeys(note for outcome in run.estimated for note in outcome.notes))
        return given, notes

    def text(self):
        finished = self.finished_at or datetime.now().astimezone()
        seconds = int((finished - self.started_at).total_seconds())
        share = f" ({self.total_right / self.estimated:.0%})" if self.estimated else ""
        within_share = f" ({self.total_within / self.estimated:.0%})" if self.estimated else ""
        near = (max(GROUND_TRUTH_LEVELS[0], self.level - WITHIN_POINTS), min(GROUND_TRUTH_LEVELS[-1], self.level + WITHIN_POINTS))
        lines = [
            "CoBas automated real world inference",
            f"Date: {self.started_at:%Y-%m-%d %H:%M:%S}",
            f"Battery level: {self.level}%",
            f"Chirps per model: {self.chirps_per_model}",
            f"Models: {self.model_count} (the newest checkpoint of every model type and fusion ratio)",
            f"Chirps requested: {self.requested}",
            f"Chirps estimated: {self.estimated}",
            f"Chirps right: {self.total_right} of {self.estimated}{share}",
            f"Chirps within ±10%: {self.total_within} of {self.estimated}{within_share}",
            f"Outcome: {'ended early: ' + self.end_reason if self.end_reason else 'every model ran'}",
            f"Duration: {seconds // 60} min {seconds % 60} s",
            f"Average latency per model run: {seconds_text(self.average_latency)} ({len(self.latencies)} model runs)",
            f"Processor: {celsius_text(self.celsius_start)} at the start, {celsius_text(self.celsius_end)} at the end; "
            f"{INFERENCE_THREADS} threads for the model; held back at the end: {throttle_text(self.throttled)}",
            f"Memory: the app holds {megabytes_text(self.memory_mb)}, {megabytes_text(self.memory_peak_mb)} at most since it started",
            "",
            "Every model got its own chirps. A regression model's chirp is right when the battery level nearest",
            f"to its estimate is {self.level}%; a classifier's when it names {self.level}%. Errors are in percentage",
            "points. Estimate is the mean of a regression model's chirps, or a classifier's vote.",
            f"A chirp is within ±10% when that level is {near[0]}% to {near[1]}%: the battery's level or the one next to it.",
            "Latency is the time from the start of a model's sensor run to its estimate, that is, until its last",
            "chirp was estimated. A chirp's latency counts from the start of the same sensor run.",
            "",
            f"{'Models folder':<19}{'Model':<26}{'Kind':<12}{'Chirps':>7}{'Right':>7}{'±10%':>7}{'Estimate':>10}{'Mean error':>12}{'Largest':>9}{'Latency':>10}",
        ]
        for run in self.runs:
            errors = self.errors(run)
            mean_error = f"{sum(errors) / len(errors):.1f}" if errors else "-"
            largest = f"{max(errors):.1f}" if errors else "-"
            done = f"{len(run.estimated)}/{self.chirps_per_model}"
            lines.append(
                f"{run.choice.path.parent.name:<19}{self.model_name(run):<26}{run.kind:<12}{done:>7}{self.right(run):>7}"
                f"{self.within(run):>7}{run.final_text or '-':>10}{mean_error:>12}{largest:>9}{seconds_text(run.latency):>10}"
            )
        for number, run in enumerate(self.runs, start=1):
            given, notes = self.inputs_of(run)
            lines += [
                "",
                f"[{number}] {run.choice.path.parent.name} · {self.model_name(run)} · {run.kind}",
                f"Checkpoint: {run.choice.path.name}",
                f"Reads: {', '.join(run.choice.modalities)}",
                f"Inputs received: {'; '.join(given) if given else 'none'}",
            ]
            lines += [f"Note: {note}" for note in notes]
            if run.latency is not None:
                lines.append(f"Latency: {seconds_text(run.latency)} from the start of the sensor run to the estimate")
            own = ([f"per chirp, {stage_text(run.outcomes)}"] if stage_times(run.outcomes) else []) + (
                [f"loading the model took {run.load_seconds:.1f} s"] if run.load_seconds is not None else [])
            if own:
                lines.append("Model's own time: " + "; ".join(own))
            if run.problem:
                lines.append(f"Problem: {run.problem}")
            if run.attempts > 1:
                lines.append(f"Attempts: {run.attempts} (the first gave no estimate)")
            if not run.outcomes:
                continue
            regression = any(outcome.percent is not None for outcome in run.outcomes)
            header = (f"{'Chirp':<7}{'Estimate':<10}{'Nearest':<9}{'Error':<7}{'Right':<7}{'±10%':<7}Latency" if regression
                      else f"{'Chirp':<7}{'Estimate':<10}{'Confidence':<12}{'Error':<7}{'Right':<7}{'±10%':<7}Latency")
            lines.append(header)
            for outcome in sorted(run.outcomes, key=lambda outcome: outcome.chirp):
                right = (f"{'yes' if self.is_right(outcome) else 'no':<7}{'yes' if self.is_within(outcome) else 'no':<7}"
                         f"{seconds_text(outcome.latency)}")
                if outcome.label is None:
                    lines.append(f"{outcome.chirp:<7}no estimate: {outcome.problem}")
                    continue
                error = abs(outcome_value(outcome) - self.level) if outcome_value(outcome) is not None else float("nan")
                if outcome.percent is not None:
                    estimate = f"{outcome.percent:.1f}%"
                    lines.append(f"{outcome.chirp:<7}{estimate:<10}{outcome.label:<9}{error:<7.1f}{right}")
                else:
                    confidence = "-" if outcome.confidence is None else f"{outcome.confidence:.0%}"
                    lines.append(f"{outcome.chirp:<7}{outcome.label:<10}{confidence:<12}{error:<7.1f}{right}")
        return "\n".join(lines) + "\n"

    # -- table -----------------------------------------------------------------

    COLUMNS = ("date", "battery_level", "models_folder", "model", "kind", "checkpoint", "chirp", "estimate_percent",
               "nearest_level", "error", "right", "confidence", "inputs", "notes", "problem",
               "latency_seconds", "preprocessing_ms", "network_ms", "model_run_latency_seconds", "model_load_seconds",
               "within_10")

    def rows(self):
        """One row per chirp, for a spreadsheet."""
        for run in self.runs:
            common = {
                "date": f"{self.started_at:%Y-%m-%d %H:%M:%S}", "battery_level": self.level,
                "models_folder": run.choice.path.parent.name, "model": self.model_name(run), "kind": run.kind,
                "checkpoint": run.choice.path.name,
                "model_run_latency_seconds": "" if run.latency is None else f"{run.latency:.3f}",
                "model_load_seconds": "" if run.load_seconds is None else f"{run.load_seconds:.3f}",
            }
            if not run.outcomes:
                yield {**common, "problem": run.problem or "no chirp ran"}
            for outcome in sorted(run.outcomes, key=lambda outcome: outcome.chirp):
                value = outcome_value(outcome)
                yield {
                    **common, "chirp": outcome.chirp,
                    "estimate_percent": "" if value is None else f"{value:.2f}",
                    "nearest_level": "" if outcome.label is None else outcome.label.rstrip("%"),
                    "error": "" if value is None else f"{abs(value - self.level):.2f}",
                    "right": "yes" if self.is_right(outcome) else "no",
                    "confidence": "" if outcome.confidence is None else f"{outcome.confidence:.4f}",
                    "inputs": outcome.inputs or "", "notes": "; ".join(outcome.notes),
                    "problem": outcome.problem or "",
                    "latency_seconds": "" if outcome.latency is None else f"{outcome.latency:.3f}",
                    "preprocessing_ms": "" if outcome.preprocessing_ms is None else f"{outcome.preprocessing_ms:.1f}",
                    "network_ms": "" if outcome.network_ms is None else f"{outcome.network_ms:.1f}",
                    "within_10": "yes" if self.is_within(outcome) else "no",
                }

    def write(self, directory):
        """Save the report and the per-chirp table in ``directory``; returns the report's path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        report = directory / f"{self.stem}.txt"
        report.write_text(self.text(), encoding="utf-8")
        with (directory / f"{self.stem}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(self.rows())
        return report


# --------------------------------------------------------------------------- #
# The log of one session: every battery from turning the option on to turning it off
# --------------------------------------------------------------------------- #

@dataclass
class SessionLog:
    """The batteries of one automated session and the latency averaged over all their model runs."""
    started_at: datetime
    finished_at: datetime
    batteries: list  # AutomatedLog, in the order they ran

    COLUMNS = ("session_started", "battery_started", "battery_level", "chirps_per_model", "model_runs",
               "model_runs_with_estimate", "chirps_estimated", "chirps_right", "average_latency_seconds",
               "session_average_latency_seconds", "log", "cpu_celsius_start", "cpu_celsius_end", "throttled",
               "app_memory_mb", "app_memory_peak_mb", "chirps_within_10")

    @property
    def latencies(self):
        return [latency for battery in self.batteries for latency in battery.latencies]

    @property
    def average_latency(self):
        """The session's average latency per model run; None when no model gave an estimate."""
        return mean(self.latencies)

    @property
    def model_runs(self):
        return sum(len(battery.runs) for battery in self.batteries)

    @property
    def stem(self):
        return f"automated_inference_session_{self.started_at:%Y%m%d_%H%M%S}"

    def summary(self):
        """One line of a small panel."""
        count = len(self.batteries)
        return (f"Auto session: {count} {'battery' if count == 1 else 'batteries'}, "
                f"latency {seconds_text(self.average_latency)}")

    def text(self):
        seconds = int((self.finished_at - self.started_at).total_seconds())
        temperatures = [value for battery in self.batteries for value in (battery.celsius_start, battery.celsius_end)
                        if value is not None]
        peaks = [battery.memory_peak_mb for battery in self.batteries if battery.memory_peak_mb is not None]
        lines = [
            "CoBas automated real world inference session",
            f"Started: {self.started_at:%Y-%m-%d %H:%M:%S}",
            f"Ended: {self.finished_at:%Y-%m-%d %H:%M:%S}",
            f"Duration: {seconds // 60} min {seconds % 60} s",
            f"Batteries: {len(self.batteries)}",
            f"Model runs: {self.model_runs} ({len(self.latencies)} with an estimate)",
            f"Average latency per model run, whole session: {seconds_text(self.average_latency)}",
            f"Processor: {celsius_text(min(temperatures, default=None))} to {celsius_text(max(temperatures, default=None))} "
            f"over the session; the app held at most {megabytes_text(max(peaks, default=None))}",
            "",
            "A session runs from turning Automated Real World Inference on to turning it off. Latency is the time",
            "from the start of a model's sensor run to its estimate, that is, until its last chirp was estimated.",
            "A battery's average is over its model runs; the session's is over the model runs of all batteries.",
            "A chirp is right when the battery level nearest to its estimate is the battery's level, and within",
            "±10% when it is that level or the one next to it.",
            "",
            f"{'Battery':<9}{'Started':<10}{'Chirps per model':>17}{'Model runs':>12}{'Chirps right':>16}{'Within ±10%':>16}{'Average latency':>17}  Log",
        ]
        for battery in self.batteries:
            right = f"{battery.total_right} of {battery.estimated}"
            within = f"{battery.total_within} of {battery.estimated}"
            lines.append(
                f"{str(battery.level) + '%':<9}{battery.started_at:%H:%M:%S}  {battery.chirps_per_model:>17}"
                f"{len(battery.runs):>12}{right:>16}{within:>16}{seconds_text(battery.average_latency):>17}  {battery.stem}.txt"
            )
        return "\n".join(lines) + "\n"

    def rows(self):
        """One row per battery, for a spreadsheet."""
        average = self.average_latency
        for battery in self.batteries:
            yield {
                "session_started": f"{self.started_at:%Y-%m-%d %H:%M:%S}",
                "battery_started": f"{battery.started_at:%Y-%m-%d %H:%M:%S}", "battery_level": battery.level,
                "chirps_per_model": battery.chirps_per_model, "model_runs": len(battery.runs),
                "model_runs_with_estimate": len(battery.latencies), "chirps_estimated": battery.estimated,
                "chirps_right": battery.total_right,
                "average_latency_seconds": "" if battery.average_latency is None else f"{battery.average_latency:.3f}",
                "session_average_latency_seconds": "" if average is None else f"{average:.3f}",
                "log": f"{battery.stem}.txt",
                "cpu_celsius_start": "" if battery.celsius_start is None else f"{battery.celsius_start:.1f}",
                "cpu_celsius_end": "" if battery.celsius_end is None else f"{battery.celsius_end:.1f}",
                "throttled": "" if battery.throttled is None else f"0x{battery.throttled:x}",
                "app_memory_mb": "" if battery.memory_mb is None else f"{battery.memory_mb:.0f}",
                "app_memory_peak_mb": "" if battery.memory_peak_mb is None else f"{battery.memory_peak_mb:.0f}",
                "chirps_within_10": battery.total_within,
            }

    def write(self, directory):
        """Save the session's report and its table of batteries in ``directory``; returns the report's path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        report = directory / f"{self.stem}.txt"
        report.write_text(self.text(), encoding="utf-8")
        with (directory / f"{self.stem}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(self.rows())
        return report


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

class AutomatedInference:
    """Drive the app through one estimate per model and keep the option's on/off state.

    The app calls ``toggle`` (the option's button), ``request_stop`` (the Stop
    button while a run is going), ``session_finished`` (after every estimate)
    and ``status_text`` (to mark the status line). Everything runs on the Tk
    thread; timers carry the run's generation so that a stopped run's timers do
    nothing.
    """

    def __init__(self, app):
        self.app = app
        self.enabled = False
        self.running = False
        self.button = None
        self.generation = 0
        self.stop_requested = False
        self.ask_repeat_afterwards = True
        self.models = []
        self.index = 0
        self.attempt = 1
        self.session_began = 0.0
        self.log = None
        self.session_started_at = None  # when the option was turned on
        self.session_logs = []  # the logs of the batteries run since then
        self.saved_chirps = None
        self.saved_model = None
        self.chirps = DEFAULT_CHIRPS_PER_MODEL

    # -- the option's button ---------------------------------------------------

    def build_button(self, parent):
        self.button = ttk.Button(parent, command=self.toggle)
        self.refresh_button()
        return self.button

    def refresh_button(self):
        if self.button is None:
            return
        if self.running:
            state = f"{min(self.index + 1, len(self.models))}/{len(self.models)}"
        else:
            state = "On" if self.enabled else "Off"
        self.button.configure(text=f"{TITLE}: {state}", style="Primary.TButton" if self.enabled else "Tool.TButton")

    def toggle(self):
        app = self.app
        if self.enabled and self.running:
            if dialogs.askyesno(TITLE, "Stop the automated run and turn this option off?\n\n"
                                       "What was estimated so far is saved in the log.", parent=app.root):
                self.ask_repeat_afterwards = False
                self.request_stop()
            return
        if self.enabled:
            self.disable()
            return
        if app.pulse_sequence_active or app.export_in_progress or app.is_preparing_tracking:
            dialogs.showwarning("Estimate running", "Wait for the current estimate to finish before turning this on.",
                                parent=app.root)
            return
        self.enabled = True
        self.session_started_at = datetime.now().astimezone()
        self.session_logs = []
        self.refresh_button()
        self.ask_and_start()

    def disable(self):
        self.enabled = False
        self.refresh_button()
        self.app.refresh_info_panel()
        self.save_session()

    def save_session(self, announce=True):
        """The option went off: write the session's log when at least one battery ran. Returns its path or None."""
        logs, self.session_logs = self.session_logs, []
        if not logs:
            return None
        session = SessionLog(self.session_started_at or logs[0].started_at, datetime.now().astimezone(), logs)
        try:
            report = session.write(Path(self.app.base_dir) / MATCH_LOGS_FOLDER)
        except OSError as error:
            print(f"[WARNING] Automated inference session log could not be saved: {error}")
            return None
        if announce and not self.app.is_closing:
            self.app.update_status(f"Status: {session.summary()}. Log saved.", "● IDLE")
        return report

    # -- one battery -----------------------------------------------------------

    def ask_and_start(self):
        app = self.app
        models = automated_models(discover_models())
        if not models:
            dialogs.showwarning("No model", "No models found, so there is nothing to run.", parent=app.root)
            self.disable()
            return
        answer = AutomatedSetupDialog(app.root, len(models), self.chirps).show()
        if answer is None or app.is_closing:
            self.disable()
            return
        self.start_run(models, *answer)

    def start_run(self, models, level, chirps):
        app = self.app
        self.generation += 1
        self.models, self.index, self.attempt = list(models), 0, 1
        self.stop_requested = False
        self.ask_repeat_afterwards = True
        self.chirps = chirps
        self.saved_chirps = app.pulse_count_text.get()
        self.saved_model = app.selected_model
        self.log = AutomatedLog(level, chirps, len(self.models), datetime.now().astimezone(),
                                celsius_start=cpu_celsius())
        self.running = True
        app.set_capture_options_state(False)
        app.refresh_info_panel()
        app.notebook.select(0)  # the live sensors, as for a single estimate
        self.load_next()

    def after(self, delay_ms, callback, *args):
        generation = self.generation

        def run():
            if generation == self.generation and self.running and not self.app.is_closing:
                callback(*args)

        self.app.root.after(delay_ms, run)

    def show_stop_button(self):
        self.app.track_button.configure(text=STOP_TEXT, style="Stop.TButton", state="normal")

    def load_next(self):
        app = self.app
        if self.stop_requested or self.index >= len(self.models):
            self.finish_run()
            return
        choice = self.models[self.index]
        app.selected_model = choice
        app.refresh_model_button()
        self.refresh_button()
        self.show_stop_button()
        app.inference.select_model(choice)
        self.after(MODEL_POLL_MS, self.wait_for_model, choice)

    def wait_for_model(self, choice):
        engine = self.app.inference
        if self.stop_requested:
            self.finish_run()
        elif engine.is_loading:
            self.after(MODEL_POLL_MS, self.wait_for_model, choice)
        elif not engine.is_ready or engine.choice is not choice:
            self.log.runs.append(ModelRun(choice, problem="the model could not be loaded"))
            self.index += 1
            self.after(NEXT_MODEL_DELAY_MS, self.load_next)
        else:
            self.start_session(choice, time.monotonic())

    def start_session(self, choice, waiting_since):
        app = self.app
        if self.stop_requested:
            self.finish_run()
            return
        if app.mmwave_capture.is_running or app.export_in_progress or app.pulse_sequence_active:
            # The sensors of the model before are still stopping.
            if time.monotonic() - waiting_since > RADAR_STOP_TIMEOUT_SECONDS:
                self.log.runs.append(ModelRun(choice, problem="the radar did not stop after the model before"))
                self.finish_run("the radar did not stop after a model")
            else:
                self.after(NEXT_MODEL_DELAY_MS, self.start_session, choice, waiting_since)
            return
        app.pulse_count_text.set(str(self.chirps))
        self.session_began = time.monotonic()
        app.start_tracking()
        if app.pulse_sequence_active:
            self.show_stop_button()  # the button ends the battery's run, so it says so during an estimate too
        if not app.pulse_sequence_active and not app.export_in_progress:
            # start_tracking explained why on screen; nothing is running, so the run cannot go on.
            self.log.runs.append(ModelRun(choice, problem="the estimate could not start"))
            self.finish_run("an estimate could not start")

    def session_finished(self):
        """The app finished one estimate (its inputs are deleted): keep the result and go on."""
        if not self.running:
            return
        app = self.app
        choice = self.models[self.index]
        outcomes, combined = app.inference.session_outcomes()
        run = ModelRun(
            choice, outcomes,
            final_label=combined.label if combined is not None else None,
            final_text=combined.text if combined is not None else None,
            problem=app.inference_notice, seconds=time.monotonic() - self.session_began, attempts=self.attempt,
            load_seconds=app.inference.load_seconds,
        )
        app.set_capture_options_state(False)
        self.show_stop_button()
        app.update_status(f"Status: {len(run.estimated)} of {self.chirps} chirps estimated",
                          "● IDLE" if run.estimated else "● WARNING")
        if self.stop_requested:
            self.log.runs.append(run)
            self.finish_run()
        elif not run.estimated and self.attempt < MAX_ATTEMPTS:
            # A sensor that did not start often does on a second try.
            self.attempt += 1
            self.after(RETRY_DELAY_MS, self.start_session, choice, time.monotonic())
        else:
            self.log.runs.append(run)
            if not run.estimated:
                self.finish_run(f"no chirp could be estimated with {choice.short_label}"
                                + (f": {run.problem}" if run.problem else ""))
                return
            self.index += 1
            self.attempt = 1
            self.after(NEXT_MODEL_DELAY_MS, self.load_next)

    def request_stop(self):
        """Stop the run: now between two models, else as soon as the running estimate has finished."""
        if not self.running:
            return
        app = self.app
        self.stop_requested = True
        if app.pulse_sequence_active:
            app.stop_tracking()  # its chirps so far arrive through session_finished
        elif not app.export_in_progress:
            self.finish_run()

    def finish_run(self, reason=None):
        app = self.app
        log = self.log
        self.running = False
        self.generation += 1
        log.finished_at = datetime.now().astimezone()
        if reason:
            log.end_reason = reason
        elif self.stop_requested:
            log.end_reason = f"stopped by the operator at model {min(self.index + 1, len(self.models))} of {len(self.models)}"
        # Give the operator's own settings back.
        app.pulse_count_text.set(self.saved_chirps)
        app.selected_model = self.saved_model
        app.refresh_model_button()
        if self.saved_model is not None and app.inference.choice is not self.saved_model:
            app.inference.select_model(self.saved_model)
        app.set_capture_options_state(True)
        app.track_button.configure(text=app.start_button_text(), style="Start.TButton", state="normal")
        if log.runs:
            self.session_logs.append(log)  # for the session's log, written when the option goes off
            log.read_device_state()
            try:
                log.write(Path(app.base_dir) / MATCH_LOGS_FOLDER)
                saved, fine = f"Log saved in {MATCH_LOGS_FOLDER}", True
            except OSError as error:
                print(f"[WARNING] Automated inference log could not be saved: {error}")
                saved, fine = f"The log could not be saved ({error})", False
            message = f"{log.summary()}. {saved}."
            # One line of a small panel; the question that follows and the log say the rest.
            line = (f"Auto {log.level}%: {log.estimated}/{log.requested} chirps, {log.total_right} right"
                    + (", ended early" if log.end_reason else "") + (". Log saved." if fine else ". Log not saved."))
        else:
            message, fine = "Stopped before any model ran; no log was written.", False
            line = "Automated run stopped before any model ran."
        self.refresh_button()
        app.refresh_info_panel()
        self.announce(self.generation, message, f"Status: {line}", "● IDLE" if fine and not log.end_reason else "● WARNING")

    def announce(self, generation, message, line, indicator, settled=False):
        """Show the result once the operator's model is loaded again; loading writes to the status line too."""
        app = self.app
        if app.is_closing or generation != self.generation:
            return
        if app.inference.is_loading or not settled:
            # One more turn after loading ends lets the engine's own "Model ready" line arrive first.
            app.root.after(MODEL_POLL_MS, self.announce, generation, message, line, indicator, not app.inference.is_loading)
            return
        app.update_status(line, indicator)
        if self.ask_repeat_afterwards:
            self.ask_repeat(message)
        else:
            self.disable()

    def ask_repeat(self, message):
        app = self.app
        if app.is_closing or not self.enabled or self.running:
            return
        if dialogs.askyesno(TITLE, f"Battery {self.log.level}%: {message}\n\nRepeat with another battery?",
                            parent=app.root):
            self.ask_and_start()
        else:
            self.disable()

    def close(self):
        """The app is closing: keep what a running battery has so far."""
        if self.running and self.log is not None and self.log.runs:
            self.log.finished_at = datetime.now().astimezone()
            self.log.end_reason = "the app was closed"
            self.session_logs.append(self.log)
            self.log.read_device_state()
            try:
                self.log.write(Path(self.app.base_dir) / MATCH_LOGS_FOLDER)
            except OSError as error:
                print(f"[WARNING] Automated inference log could not be saved: {error}")
        self.running = False
        self.generation += 1
        self.save_session(announce=False)

    # -- what the app shows ------------------------------------------------------

    def status_text(self, message):
        """The status line during a run, 'Auto 3/16: Position 1/1, chirp 2/10', kept to one line of a small panel."""
        if not self.running:
            return message
        text = message[len("Status: "):] if message.startswith("Status: ") else message
        text = text.replace("; finishing the estimate", "")  # the run goes on to the next model
        return f"Auto {min(self.index + 1, len(self.models))}/{len(self.models)}: {text}"
