"""Inference Mode for the CoBas Battery Reader.

Data Collection Mode is the app as it always was. Inference Mode reuses the
exact same chirp capture path, then hands each finished chirp (thermal PNG,
mmWave JPG, voice WAV) to the selected fusion model from ``CoBas/Inference``
and shows the estimated battery level on screen.

The model is either a classifier (one of eleven levels, shown as '60%') or a
regression model (the level as a number, shown as '57.3%'); the checkpoint
says which, and ``cobas_inference.Predictor`` hides the difference.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tkinter import ttk

from CpuLimits import MAX_NUMERIC_THREADS
from Style import COLORS, is_portrait, px
from TouchUI import TouchDialog

APP_DIRECTORY = Path(__file__).resolve().parent
INFERENCE_PACKAGE_DIRECTORY = APP_DIRECTORY.parent / "Inference"
DEFAULT_MODELS_DIRECTORY = Path(
    os.environ.get("COBAS_MODELS_DIR", str(INFERENCE_PACKAGE_DIRECTORY / "models"))
)

MODE_COLLECT = "collect"
MODE_INFER = "infer"
MODE_ENVIRONMENT_VARIABLE = "COBAS_APP_MODE"

# Long enough for a radar that resets mid-chirp to reconnect and deliver the frame.
MMWAVE_FRAME_TIMEOUT_SECONDS = 6.0
# Not one per core: see CpuLimits for what four busy cores do to the radar.
INFERENCE_THREADS = MAX_NUMERIC_THREADS

FAMILY_LABELS = {
    "mmwave_thermal_voice": "mmWave + Thermal + Voice",
    "mmwave_thermal": "mmWave + Thermal",
    "mmwave_voice": "mmWave + Voice",
    "thermal_voice": "Thermal + Voice",
    "thermal": "Thermal only",
    "mmwave": "mmWave only",
    "voice": "Voice only",
}

if str(INFERENCE_PACKAGE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(INFERENCE_PACKAGE_DIRECTORY))


# --------------------------------------------------------------------------- #
# Startup mode chooser
# --------------------------------------------------------------------------- #

class ModeDialog(TouchDialog):
    """Two large buttons: Data Collection or Inference. Cancel closes the app."""

    def __init__(self, parent):
        super().__init__(parent, "How will CoBas be used?", width=640, height=330)
        ttk.Label(
            self.body,
            text=(
                "Data Collection records labelled chirps for training, exactly as before.\n"
                "Inference plays one chirp, runs the selected model on the thermal, "
                "mmWave and voice captures, and shows the estimated battery level."
            ),
            style="PanelText.TLabel",
            wraplength=self.text_width,
        ).pack(anchor="w", pady=(0, 12))
        choices = ttk.Frame(self.body, style="Panel.TFrame")
        choices.pack(fill="both", expand=True)
        for column in range(2):
            choices.columnconfigure(column, weight=1, uniform="mode")
        choices.rowconfigure(0, weight=1)
        ttk.Button(
            choices, text="Data Collection", style="Primary.TButton",
            command=lambda: self.finish(MODE_COLLECT),
        ).grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ttk.Button(
            choices, text="Inference", style="Start.TButton",
            command=lambda: self.finish(MODE_INFER),
        ).grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        ttk.Button(
            self.body, text="Close CoBas", style="Tool.TButton", command=self.cancel,
        ).pack(fill="x", pady=(10, 0))


def choose_app_mode(parent):
    """Return MODE_COLLECT or MODE_INFER, honouring COBAS_APP_MODE; None means close."""
    preset = os.environ.get(MODE_ENVIRONMENT_VARIABLE, "").strip().lower()
    if preset in ("collect", "collection", "data", "data-collection"):
        return MODE_COLLECT
    if preset in ("infer", "inference"):
        return MODE_INFER
    return ModeDialog(parent).show()


# --------------------------------------------------------------------------- #
# Model catalogue and picker
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ModelChoice:
    path: Path
    family: str
    modalities: tuple
    label: str
    regression: bool = False  # judged from the file name; the checkpoint has the last word when it loads
    run: str = ""  # a regression notebook's run time, e.g. '20261210T015012_123456Z'
    training: str = ""  # which of a notebook's trainings, e.g. 'With 6 Positions'; '' when it has only one

    @property
    def short_label(self) -> str:
        """Compact form for a touch button: '1-1-1 · mmWave+Thermal+Voice', with ' · Regr.' for a regression model."""
        ratio = self.path.parent.name.replace(" Fusions", "").replace(" - ", "-").strip()
        family = FAMILY_LABELS.get(self.family, self.family).replace(" + ", "+")
        return f"{ratio} · {family}" + (" · Regr." if self.regression else "")

    @property
    def picker_label(self) -> str:
        """The label for the model picker: a regression model gets a second line, which a narrow panel would cut off."""
        if not self.regression:
            return self.label
        family = FAMILY_LABELS.get(self.family, self.family)
        trained = f" · run of {format_run(self.run)}" if self.run else ""
        # The training's name stands for "Regression": both would not fit the panel's width.
        return f"{self.path.parent.name} · {family}\n{self.training or 'Regression'}{trained}"


def format_run(run):
    """A regression notebook's run time in local time: '20261210T015012_123456Z' -> '2026-12-09 20:50' in Detroit."""
    try:
        started = datetime.strptime(run[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return run  # a renamed file: show what is there
    return started.astimezone().strftime("%Y-%m-%d %H:%M")


def discover_models(models_directory=DEFAULT_MODELS_DIRECTORY):
    """List PyTorch checkpoints (.pth or .pt) with a known recipe: classifiers and regression models."""
    from cobas_inference.specs import is_model_file, regression_run, spec_for_model_file

    models_directory = Path(models_directory)
    if not models_directory.is_dir():
        return []
    choices = []
    for path in sorted(models_directory.rglob("*")):
        if not is_model_file(path) or not path.is_file():
            continue
        try:
            spec = spec_for_model_file(path)
        except KeyError:
            continue
        family_label = FAMILY_LABELS.get(spec.family, spec.family)
        run = regression_run(path)
        if run is None:
            label = f"{path.parent.name} · {family_label} ({path.suffix[1:]})"
        else:  # the training and the run time tell two models of one notebook apart
            training = f", {run.training}" if run.training else ""
            trained = f", run of {format_run(run.run)}" if run.run else ""
            label = f"{path.parent.name} · {family_label} · Regression ({path.suffix[1:]}{training}{trained})"
        choices.append(ModelChoice(path, spec.family, spec.modalities, label, run is not None,
                                   run.run if run else "", run.training if run else ""))
    # Three-modal first, then two-modal, then standalone; within a group by folder name.
    # A family's classifier comes before its regression models, and those are oldest run first.
    choices.sort(key=lambda choice: (-len(choice.modalities), choice.path.parent.name, choice.family,
                                     choice.regression, choice.run))
    return choices


def default_model(choices):
    """Prefer the equal-weight three-modal checkpoint; otherwise the first choice.

    When that folder holds regression models too, the newest of them is taken:
    they are the later training.
    """
    preferred = [choice for choice in choices
                 if choice.family == "mmwave_thermal_voice" and choice.path.parent.name.startswith("1 - 1 - 1")]
    if preferred:
        return max(preferred, key=lambda choice: (choice.regression, choice.run))
    return choices[0] if choices else None


class ModelPickerDialog(TouchDialog):
    PAGE_SIZE = 3  # landscape; a portrait panel has room for more
    PORTRAIT_PAGE_SIZE = 5  # five two-line regression entries still fit above the page row

    def __init__(self, parent, choices, selected=None):
        super().__init__(parent, "Choose a model", width=740, height=440)
        self.choices = list(choices)
        self.selected = selected
        self.page_size = self.PORTRAIT_PAGE_SIZE if is_portrait() else self.PAGE_SIZE
        self.page = 0
        if self.selected in self.choices:
            self.page = self.choices.index(self.selected) // self.page_size
        ttk.Label(
            self.body,
            text="Models are read from the Inference models folder. The folder name is the fusion ratio.",
            style="PanelText.TLabel", wraplength=self.text_width,
        ).pack(anchor="w", pady=(0, 6))
        self.list_frame = ttk.Frame(self.body, style="Panel.TFrame")
        self.list_frame.pack(fill="both", expand=True)
        page_row = ttk.Frame(self.body, style="Panel.TFrame")
        page_row.pack(fill="x", pady=6)
        self.previous = ttk.Button(page_row, text="Previous", style="Tool.TButton", command=lambda: self.change_page(-1))
        self.previous.pack(side="left")
        self.page_label = ttk.Label(page_row, style="PanelText.TLabel", anchor="center")
        self.page_label.pack(side="left", fill="x", expand=True)
        self.next = ttk.Button(page_row, text="Next", style="Tool.TButton", command=lambda: self.change_page(1))
        self.next.pack(side="right")
        actions = ttk.Frame(self.body, style="Panel.TFrame")
        actions.pack(fill="x")
        ttk.Button(actions, text="Cancel", style="Tool.TButton", command=self.cancel).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(actions, text="Use model", style="Primary.TButton", command=self.accept).pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.render()

    def change_page(self, delta):
        self.page += delta
        self.render()

    def render(self):
        for child in self.list_frame.winfo_children():
            child.destroy()
        pages = max(1, (len(self.choices) + self.page_size - 1) // self.page_size)
        self.page = max(0, min(self.page, pages - 1))
        if not self.choices:
            ttk.Label(
                self.list_frame,
                text=f"No models found. Copy checkpoints into:\n{DEFAULT_MODELS_DIRECTORY}",
                style="PanelText.TLabel", wraplength=self.text_width,
            ).pack(anchor="w")
        for choice in self.choices[self.page * self.page_size:(self.page + 1) * self.page_size]:
            selected = choice == self.selected
            text = ("✓  " if selected else "") + choice.picker_label
            ttk.Button(
                self.list_frame, text=text,
                style="Primary.TButton" if selected else "Tool.TButton",
                command=lambda c=choice: self.select(c),
            ).pack(fill="x", pady=3)
        self.page_label.configure(text=f"{self.page + 1} / {pages}")
        self.previous.configure(state="disabled" if self.page == 0 else "normal")
        self.next.configure(state="disabled" if self.page >= pages - 1 else "normal")

    def select(self, choice):
        self.selected = choice
        self.render()

    def accept(self):
        self.finish(self.selected)


# --------------------------------------------------------------------------- #
# Ground truth and the match log
# --------------------------------------------------------------------------- #

GROUND_TRUTH_LEVELS = tuple(range(0, 101, 10))  # the levels the models tell apart
NO_GROUND_TRUTH = "none"
MATCH_LOGS_FOLDER = "Inference Logs"  # beside Captures, in the app folder


def format_ground_truth(level):
    return "Not set" if level is None else f"{level}%"


def level_of(label):
    """The percentage in a class label: '60%' gives 60; None when the label is not a level."""
    text = str(label).strip().rstrip("%").strip()
    return int(text) if text.isdigit() else None


WITHIN_POINTS = 10  # "within ±10%": one battery level either way


def within_ten(label, level):
    """True when the level a chirp counts as is the real level or the one next to it.

    The training notebooks' second measure ("Accuracy within ±10%"): like their
    exact accuracy it goes by the battery level nearest to the estimate, so an
    estimate of 64.9% for a 50% battery counts (its nearest level is 60%) and
    one of 65.1% does not.
    """
    named = None if label is None else level_of(label)
    return named is not None and abs(named - level) <= WITHIN_POINTS


class GroundTruthDialog(TouchDialog):
    """One tap picks the battery's real level. Finishes with the level, NO_GROUND_TRUTH, or None when cancelled."""

    def __init__(self, parent, selected=None):
        super().__init__(parent, "Ground truth", width=640, height=400)
        ttk.Label(
            self.body,
            text=(
                "The real level of the battery under test. Each chirp's estimate is compared "
                f"with it and the count is saved in {MATCH_LOGS_FOLDER}. None saves nothing."
            ),
            style="PanelText.TLabel", wraplength=self.text_width,
        ).pack(anchor="w", pady=(0, px(6)))
        levels = ttk.Frame(self.body, style="Panel.TFrame")
        levels.pack(fill="both", expand=True)
        columns = 3 if is_portrait() else 4  # eleven levels and None fill the grid either way
        for column in range(columns):
            levels.columnconfigure(column, weight=1, uniform="level")
        for index, level in enumerate((*GROUND_TRUTH_LEVELS, None)):
            levels.rowconfigure(index // columns, weight=1)
            ttk.Button(
                levels, text="None" if level is None else f"{level}%",
                style="Primary.TButton" if level == selected else "Tool.TButton",
                command=lambda value=level: self.finish(NO_GROUND_TRUTH if value is None else value),
            ).grid(row=index // columns, column=index % columns, sticky="nsew", padx=3, pady=3)
        ttk.Button(self.body, text="Cancel", style="Tool.TButton", command=self.cancel).pack(fill="x", pady=(px(8), 0))


@dataclass
class ChirpOutcome:
    """What one chirp of an estimate came to: a level, or the reason there is none.

    ``label`` is the level it counts as ('50%'). A regression model also gives
    ``percent``, its estimate as a number; a classifier gives ``confidence``.
    ``inputs`` says what the model was given ('mmWave 724x256, voice 48000 Hz
    2.00 s') and ``notes`` where that differs from its training recordings.
    ``latency`` is the time from the start of the sensor run to this chirp's
    estimate, in seconds. ``preprocessing_ms`` and ``network_ms`` are the
    model's own part of it: preparing the chirp's files, and running the
    network.
    """
    chirp: int
    label: str | None = None
    confidence: float | None = None
    problem: str | None = None
    percent: float | None = None
    inputs: str | None = None
    notes: tuple = ()
    latency: float | None = None
    preprocessing_ms: float | None = None
    network_ms: float | None = None


def run_latency(outcomes):
    """Seconds from the start of a sensor run to the model's estimate; None when no chirp was estimated.

    A run's estimate is complete when its last chirp has been estimated, so this
    is the latency of the chirp that was estimated last.
    """
    times = [outcome.latency for outcome in outcomes if outcome.label is not None and outcome.latency is not None]
    return max(times) if times else None


def stage_times(outcomes):
    """(preparing the inputs, running the network) in ms per chirp, averaged over the chirps estimated; None when none."""
    timed = [outcome for outcome in outcomes if outcome.label is not None and outcome.network_ms is not None]
    if not timed:
        return None
    return (sum(outcome.preprocessing_ms or 0.0 for outcome in timed) / len(timed),
            sum(outcome.network_ms for outcome in timed) / len(timed))


def stage_text(outcomes):
    """'preparing the inputs 31 ms, network 118 ms' for a log, or '' when no chirp was timed."""
    times = stage_times(outcomes)
    return "" if times is None else f"preparing the inputs {times[0]:.0f} ms, network {times[1]:.0f} ms"


@dataclass
class MatchLog:
    """One estimate session compared with the ground truth the operator entered."""
    session_name: str
    ground_truth: int
    model: str
    requested_chirps: int
    started_at: datetime
    outcomes: list = field(default_factory=list)
    final_label: str | None = None
    final_text: str | None = None  # a regression model's combined estimate as a number, e.g. '47.9%'

    def is_match(self, label):
        return label is not None and level_of(label) == self.ground_truth

    @property
    def matched(self):
        return sum(1 for outcome in self.outcomes if self.is_match(outcome.label))

    def is_within(self, label):
        return within_ten(label, self.ground_truth)

    @property
    def within(self):
        """The chirps within ±10%: their level is the ground truth or the one next to it."""
        return sum(1 for outcome in self.outcomes if self.is_within(outcome.label))

    @property
    def errors(self):
        """Regression: how far each estimate is from the ground truth, in percentage points."""
        return [abs(outcome.percent - self.ground_truth) for outcome in self.outcomes if outcome.percent is not None]

    @property
    def mean_error(self):
        errors = self.errors
        return sum(errors) / len(errors) if errors else None

    def summary(self):
        text = f"{self.matched} of {len(self.outcomes)} chirps matched {self.ground_truth}%"
        if self.mean_error is not None:
            text += f", mean error {self.mean_error:.1f}"
        return text

    def text(self):
        total = len(self.outcomes)
        estimated = sum(1 for outcome in self.outcomes if outcome.label is not None)
        share = f" ({self.matched / total:.0%})" if total else ""
        within_share = f" ({self.within / total:.0%})" if total else ""
        regression = self.mean_error is not None
        final = "none"
        if self.final_label is not None:
            verdict = ("match" if self.is_match(self.final_label)
                       else "no match, within ±10%" if self.is_within(self.final_label) else "no match")
            final = f"{self.final_text}, nearest level {self.final_label} ({verdict})" if regression else f"{self.final_label} ({verdict})"
        lines = [
            "CoBas inference matches",
            f"Session: {self.session_name}",
            f"Date: {self.started_at:%Y-%m-%d %H:%M:%S}",
            f"Model: {self.model}",
            f"Ground truth: {self.ground_truth}%",
            f"Chirps requested: {self.requested_chirps}",
            f"Chirps estimated: {estimated}",
            f"Chirps matching ground truth: {self.matched} of {total}{share}",
            f"Chirps within ±10% of ground truth: {self.within} of {total}{within_share}",
        ]
        latency, own = run_latency(self.outcomes), stage_text(self.outcomes)
        if latency is not None:
            lines.append(f"Latency: {latency:.1f} s from the start of the sensor run to the estimate"
                         + (f" (per chirp: {own})" if own else ""))
        if regression:
            lines += [
                f"Mean absolute error: {self.mean_error:.1f} percentage points",
                f"Final estimate (mean of all chirps): {final}",
                "A chirp matches when the battery level nearest to its estimate is the ground truth.",
                "It is within ±10% when that level is the ground truth or the level next to it.",
                "",
                f"{'Chirp':<7}{'Estimate':<10}{'Nearest':<9}{'Error':<7}{'Match':<7}±10%",
            ]
        else:
            lines += [
                f"Final estimate (all chirps combined): {final}",
                "A chirp is within ±10% when the level it names is the ground truth or the level next to it.",
                "",
                f"{'Chirp':<7}{'Estimate':<10}{'Confidence':<12}{'Match':<7}±10%",
            ]
        for outcome in sorted(self.outcomes, key=lambda outcome: outcome.chirp):
            match = f"{'yes' if self.is_match(outcome.label) else 'no':<7}{'yes' if self.is_within(outcome.label) else 'no'}"
            if outcome.label is None:
                blank = f"{'-':<10}{'-':<9}{'-':<7}" if regression else f"{'-':<10}{'-':<12}"
                lines.append(f"{outcome.chirp:<7}{blank}{match:<14}no estimate: {outcome.problem}")
            elif outcome.percent is not None:
                estimate = f"{outcome.percent:.1f}%"
                error = abs(outcome.percent - self.ground_truth)
                lines.append(f"{outcome.chirp:<7}{estimate:<10}{outcome.label:<9}{error:<7.1f}{match}")
            else:
                confidence = "-" if outcome.confidence is None else f"{outcome.confidence:.0%}"
                lines.append(f"{outcome.chirp:<7}{outcome.label:<10}{confidence:<12}{match}")
        return "\n".join(lines) + "\n"

    def write(self, directory):
        """Save as inference_matches_<session name>.txt in ``directory`` and return the path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"inference_matches_{self.session_name}.txt"
        path.write_text(self.text(), encoding="utf-8")
        return path


# --------------------------------------------------------------------------- #
# File readiness helpers
# --------------------------------------------------------------------------- #

def wait_for_stable_file(path, timeout_seconds, poll_seconds=0.06):
    """Wait until ``path`` exists, stops growing and decodes as an image or WAV.

    The mmWave writer saves its JPEG from another thread after the chirp is
    reported, so the file can exist before it is complete.
    """
    path = Path(path)
    deadline = time.monotonic() + timeout_seconds
    last_size = -1
    while time.monotonic() < deadline:
        if path.is_file():
            size = path.stat().st_size
            if size > 0 and size == last_size and _decodes(path):
                return path
            last_size = size
        time.sleep(poll_seconds)
    return None


def _decodes(path):
    try:
        if path.suffix.lower() == ".wav":
            import wave

            with wave.open(str(path), "rb") as handle:
                return handle.getnframes() > 0
        from PIL import Image

        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Background engine
# --------------------------------------------------------------------------- #

@dataclass
class ChirpJob:
    token: int
    position: int
    index: int
    global_index: int
    thermal_path: str
    thermal_fallback_path: str
    voice_path: str
    mmwave_path: str


@dataclass
class ChirpResult:
    """One chirp's estimate and the running combination of the session's chirps so far.

    ``label`` and ``vote_label`` are levels ('50%'); ``text`` and ``vote_text``
    are what to show, which for a regression model is the number ('47.3%').
    ``percent`` is set for a regression model only; ``confidence``, ``top3``
    and ``vote_confidence`` for a classifier only.
    """
    token: int
    job: ChirpJob
    label: str
    confidence: float | None
    top3: list
    vote_label: str
    vote_confidence: float | None
    consistency: float
    count: int
    elapsed_ms: float
    text: str = ""
    vote_text: str = ""
    percent: float | None = None
    inputs: str = ""  # what the model was given, e.g. 'mmWave 724x256, thermal 640x480'
    input_notes: tuple = ()  # where that differs from the model's training recordings
    preprocessing_ms: float = 0.0  # preparing the chirp's files for the network
    network_ms: float = 0.0  # running the network


class InferenceEngine:
    """Load a model in the background and classify chirps as they complete."""

    def __init__(self, post_ui, on_result, on_status, on_error):
        self.post_ui = post_ui
        self.on_result = on_result
        self.on_status = on_status
        self.on_error = on_error
        self.choice = None
        self.predictor = None
        self.aggregator = None
        self.outcomes = []  # one ChirpOutcome per chirp of the current session, for the match log
        self.session_started = None  # time.monotonic() when the current session's sensor run began
        self.load_seconds = None  # how long the model that is loaded took to load
        self.session_directory = None
        self._jobs = queue.Queue()
        self._lock = threading.Lock()
        self._loading = False
        self._stopped = False
        self._pending = 0
        self._idle = threading.Condition()
        self._worker = threading.Thread(target=self._run, name="cobas-inference", daemon=True)
        self._worker.start()

    # -- model selection -----------------------------------------------------

    @property
    def is_ready(self):
        with self._lock:
            return self.predictor is not None and not self._loading

    @property
    def is_loading(self):
        with self._lock:
            return self._loading

    def select_model(self, choice):
        with self._lock:
            self.choice = choice
            self.predictor = None
            self._loading = True
        self.post_ui(self.on_status, f"Loading {choice.short_label}…")
        threading.Thread(target=self._load, args=(choice,), daemon=True).start()

    def _load(self, choice):
        try:
            from cobas_inference import Predictor

            began = time.monotonic()
            predictor = Predictor.from_model(choice.path, threads=INFERENCE_THREADS)
            load_seconds = time.monotonic() - began
        except Exception as error:  # Worker boundary: report, never crash the UI.
            with self._lock:
                if self.choice is choice:
                    self._loading = False
            self.post_ui(self.on_error, f"Model could not be loaded: {error}")
            return
        with self._lock:
            if self.choice is not choice:
                return  # A newer selection superseded this load.
            self.predictor = predictor
            self.load_seconds = load_seconds
            self._loading = False
        # The short label already names the inputs; a longer line is cut off on the portrait panel.
        self.post_ui(self.on_status, f"Model ready: {choice.short_label}")

    # -- sessions and jobs ---------------------------------------------------

    def start_session(self, session_directory):
        """Reset the running combination for a new estimate; the engine writes nothing to disk."""
        with self._lock:
            predictor = self.predictor
        if predictor is None:
            raise RuntimeError("No model is loaded")
        self.session_directory = Path(session_directory)
        with self._lock:
            # A classifier's chirps are combined by vote, a regression model's by their mean.
            self.aggregator = predictor.new_aggregator()
            self.outcomes = []
            # The app calls this as it starts the sensors, so latencies count from here.
            self.session_started = time.monotonic()

    def session_outcomes(self):
        """Every chirp of the session so far and the combined estimate (None before the first one).

        The estimate has ``label`` (its level) and ``text`` (what to show).
        Complete once wait_until_idle() has returned True.
        """
        with self._lock:
            outcomes = list(self.outcomes)
            combined = self.aggregator.result() if self.aggregator is not None else None
        return outcomes, combined

    def enqueue(self, job):
        with self._idle:
            self._pending += 1
        self._jobs.put(job)

    def wait_until_idle(self, timeout_seconds):
        """Block until every queued chirp has been classified (or the timeout passes)."""
        deadline = time.monotonic() + timeout_seconds
        with self._idle:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
        return True

    def stop(self):
        self._stopped = True
        self._jobs.put(None)

    # -- worker --------------------------------------------------------------

    def _run(self):
        # Drain every queued chirp; only the sentinel from stop() ends the loop.
        while True:
            job = self._jobs.get()
            if job is None:
                break
            with self._lock:
                outcomes = self.outcomes
                session_started = self.session_started
            try:
                result = self._process(job)
                latency = None if session_started is None else time.monotonic() - session_started
                outcomes.append(ChirpOutcome(job.global_index, result.label, result.confidence, percent=result.percent,
                                             inputs=result.inputs, notes=result.input_notes,
                                             latency=latency, preprocessing_ms=result.preprocessing_ms,
                                             network_ms=result.network_ms))
            except Exception as error:  # Worker boundary.
                outcomes.append(ChirpOutcome(job.global_index, problem=str(error)))
                self.post_ui(self.on_error, f"Chirp {job.global_index}: {error}")
                result = None
            finally:
                with self._idle:
                    self._pending = max(0, self._pending - 1)
                    self._idle.notify_all()
            if result is not None:
                self.post_ui(self.on_result, result)

    def _process(self, job):
        with self._lock:
            predictor = self.predictor
            aggregator = self.aggregator
        if predictor is None or aggregator is None:
            raise RuntimeError("No model is loaded for this session")

        paths = {}
        needs = predictor.requires()
        if "thermal" in needs:
            thermal = wait_for_stable_file(job.thermal_path, 1.0) or wait_for_stable_file(job.thermal_fallback_path, 1.0)
            if thermal is None:
                raise RuntimeError("thermal frame is missing")
            paths["thermal"] = thermal
        if "voice" in needs:
            voice = wait_for_stable_file(job.voice_path, 2.0)
            if voice is None:
                raise RuntimeError("voice recording is missing")
            paths["voice"] = voice
        if "mmwave" in needs:
            mmwave = wait_for_stable_file(job.mmwave_path, MMWAVE_FRAME_TIMEOUT_SECONDS)
            if mmwave is None:
                raise RuntimeError("mmWave frame was not written in time")
            paths["mmwave"] = mmwave

        # Every model reads its own inputs. Refuse a chirp whose files this model
        # cannot use, and keep what it was given for the logs.
        check = predictor.check_inputs(paths)
        # The two stages are timed apart: together they are what predict_paths does.
        started = time.perf_counter()
        model_input = predictor.model_input(paths)
        prepared = time.perf_counter()
        prediction = predictor.predict_input(model_input)
        finished = time.perf_counter()
        elapsed_ms = (finished - started) * 1000.0
        aggregator.add(prediction)
        vote = aggregator.result()
        consistency = aggregator.consistency()
        regression = predictor.is_regression
        return ChirpResult(
            token=job.token, job=job,
            label=prediction.label, confidence=prediction.confidence,
            top3=[] if regression else prediction.top(3),
            vote_label=vote.label, vote_confidence=vote.confidence,
            consistency=consistency, count=aggregator.count, elapsed_ms=elapsed_ms,
            text=prediction.text, vote_text=vote.text,
            percent=prediction.percent if regression else None,
            inputs=check.describe(), input_notes=check.notes,
            preprocessing_ms=(prepared - started) * 1000.0, network_ms=(finished - prepared) * 1000.0,
        )

def format_battery_level(label):
    """The read-out the device shows: 'Battery Level: 60%'."""
    return f"Battery Level: {label}"


def format_estimate(result):
    """Footer text: the session's combined estimate in the Battery Level form.

    A classifier's vote reads 'Battery Level: 60%'; a regression model's mean
    reads 'Battery Level: 57.3%'.
    """
    return format_battery_level(result.vote_text or result.vote_label)


def format_detail(result):
    """Two short lines under the read-out: confidence and top-3 (or the nearest level), then chirp agreement."""
    if result.percent is not None:
        first = f"Nearest level {result.vote_label}"
    else:
        top = ", ".join(f"{label} {p:.0%}" for label, p in result.top3)
        first = f"Confidence {result.vote_confidence:.0%} · top-3: {top}"
    return (
        f"{first}\n"
        f"Chirps: {result.count} · agreement {result.consistency:.0%} · last chirp {result.text or result.label}"
    )
