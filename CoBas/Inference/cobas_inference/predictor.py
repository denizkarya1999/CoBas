"""High-level API: one chirp triplet in, a battery level out.

A classifier answers with probabilities over the eleven levels
(``Prediction``); a regression model answers with one number in percent
(``LevelEstimate``). Both offer ``label`` (the level, e.g. '50%'), ``text``
(what to show: '50%' or '47.3%'), ``percent`` and ``confidence``, so callers
that only show or compare a level need not know which kind of model ran.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import preprocess, thermal
from .model import OutputHead, TorchRunner, load_model, softmax, to_percent
from .session import ChirpTriplet
from .specs import BATTERY_CROP, CLASSIFICATION, REGRESSION, VOICE, FusionSpec, is_model_file, resolve_spec


def level_number(label: str) -> float | None:
    """'60%' -> 60.0; None when a class name is not a battery level."""
    try:
        return float(str(label).strip().rstrip("%"))
    except ValueError:
        return None


def nearest_level_index(percent: float, level_values: Sequence[float]) -> int:
    """Index of the battery level closest to ``percent`` (the lower one on a tie, as np.argmin)."""
    return int(np.abs(np.asarray(level_values, dtype=float) - float(percent)).argmin())


@dataclass(frozen=True)
class Prediction:
    """A classifier's answer for one chirp (or for several, combined by ``VoteAggregator``)."""

    probabilities: np.ndarray
    class_names: tuple[str, ...]
    elapsed_ms: float = 0.0

    task = CLASSIFICATION

    @property
    def index(self) -> int:
        return int(np.argmax(self.probabilities))

    @property
    def label(self) -> str:
        return self.class_names[self.index]

    @property
    def text(self) -> str:
        """The read-out: a classifier can only name one of its levels."""
        return self.label

    @property
    def percent(self) -> float | None:
        return level_number(self.label)

    @property
    def confidence(self) -> float:
        return float(self.probabilities[self.index])

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        order = np.argsort(self.probabilities)[::-1][:k]
        return [(self.class_names[i], float(self.probabilities[i])) for i in order]

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "label": self.label,
            "confidence": round(self.confidence, 6),
            "probabilities": {
                name: round(float(p), 6) for name, p in zip(self.class_names, self.probabilities)
            },
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass(frozen=True)
class LevelEstimate:
    """A regression model's answer: the battery level as a number, clipped to the checkpoint's range.

    ``label`` is the nearest of the trained levels. The notebooks count a
    prediction as correct when that level is the true one.
    """

    percent: float
    level_names: tuple[str, ...]
    level_values: tuple[float, ...]
    elapsed_ms: float = 0.0

    task = REGRESSION
    confidence = None  # a single number carries no probability

    @property
    def index(self) -> int:
        return nearest_level_index(self.percent, self.level_values)

    @property
    def label(self) -> str:
        return self.level_names[self.index]

    @property
    def text(self) -> str:
        """The read-out, to one decimal as the notebooks print it: '47.3%'."""
        return f"{self.percent:.1f}%"

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "percent": round(self.percent, 4),
            "nearest_level": self.label,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class Predictor:
    """Load a CoBas model once, then estimate the battery level of chirp triplets."""

    def __init__(
        self,
        runner,
        spec: FusionSpec,
        head: OutputHead,
        model_path: Path,
        metadata: Mapping[str, Any],
        session_average: thermal.SessionAverage | None = None,
    ):
        self.runner = runner
        self.spec = spec
        self.head = head
        self.class_names = tuple(head.level_names)  # the eleven levels, for either kind of model
        self.model_path = Path(model_path)
        self.metadata = dict(metadata)
        # Thermal battery-crop models only: what every frame is compared with (see thermal.py).
        self.session_average = session_average

    @classmethod
    def from_model(
        cls,
        model_path: str | Path,
        *,
        weights_override: Sequence[float] | None = None,
        threads: int | None = None,
    ) -> "Predictor":
        model_path = Path(model_path)
        if not is_model_file(model_path):
            raise ValueError(f"{model_path.name} is not a PyTorch checkpoint (.pth or .pt)")
        model, head, metadata = load_model(model_path)
        runner = TorchRunner(model, threads=threads)
        spec = resolve_spec(model_path, metadata, weights_override=weights_override)
        session_average = None
        if spec.tensor_pipeline == BATTERY_CROP:
            session_average = thermal.load_reference(model_path, spec.thermal_crop, metadata)
        return cls(runner, spec, head, model_path, metadata, session_average)

    @property
    def task(self) -> str:
        return self.head.task

    @property
    def is_regression(self) -> bool:
        return self.head.is_regression

    def new_aggregator(self):
        """The right way to combine several chirps of one battery for this model."""
        if self.is_regression:
            return MeanAggregator(self.head.level_names, self.head.level_values)
        return VoteAggregator(self.class_names)

    # -- preprocessing -------------------------------------------------------

    def _average(self) -> np.ndarray | None:
        return None if self.session_average is None else self.session_average.celsius

    def fused_image(self, paths: Mapping[str, str | Path]) -> np.ndarray:
        return preprocess.fused_image(paths, self.spec, self._average())

    def model_input(self, paths: Mapping[str, str | Path]) -> np.ndarray:
        return preprocess.model_input(paths, self.spec, self._average())

    def check_inputs(self, paths: Mapping[str, str | Path]) -> preprocess.InputCheck:
        """Make sure one chirp's files are what this model reads; raises ValueError when not."""
        check = preprocess.check_inputs(paths, self.spec)
        if self.session_average is not None:  # say what the frame was compared with, once per log
            note = f"thermal is compared with {self.session_average.describe()}"
            check = preprocess.InputCheck(check.received, check.notes + (note,))
        return check

    # -- inference -----------------------------------------------------------

    def _run(self, x: np.ndarray, started: float):
        """Network input -> Prediction or LevelEstimate; ``started`` times the whole call."""
        output = self.runner(x)
        elapsed_ms = lambda: (time.perf_counter() - started) * 1000.0  # noqa: E731
        if self.is_regression:
            percent = float(to_percent(output, self.head)[0])
            return LevelEstimate(percent, self.head.level_names, self.head.level_values, elapsed_ms())
        return Prediction(softmax(output)[0], self.class_names, elapsed_ms())

    def predict_input(self, x: np.ndarray):
        return self._run(x, time.perf_counter())

    def predict_paths(self, paths: Mapping[str, str | Path]):
        started = time.perf_counter()
        return self._run(self.model_input(paths), started)

    def predict_file(self, path: str | Path):
        """Estimate from one picture or voice recording on disk (see ``preprocess.file_model_input``)."""
        started = time.perf_counter()
        return self._run(preprocess.file_model_input(path, self.spec, self._average()), started)

    def voice_spectrogram(self, path: str | Path) -> np.ndarray:
        """Voice recording -> the spectrogram picture this model reads (voice standalone only)."""
        preprocess.require_voice_model(self.spec)
        return self.fused_image({VOICE: path})

    def predict_picture(self, picture: np.ndarray):
        """Estimate from a picture already in memory, e.g. the result of ``voice_spectrogram``."""
        return self.predict_input(
            preprocess.to_model_input(picture, self.spec.tensor_norm, self.spec.tensor_pipeline)
        )

    def predict_triplet(self, triplet: ChirpTriplet):
        paths = triplet.paths()
        missing = [name for name in self.spec.modalities if name not in paths]
        if missing:
            raise FileNotFoundError(
                f"Chirp {triplet.name} is missing {', '.join(missing)} for model {self.spec.family}"
            )
        return self.predict_paths(paths)

    def requires(self) -> tuple[str, ...]:
        return self.spec.modalities


@dataclass
class VoteAggregator:
    """Combine several chirp predictions of a classifier by averaging log-probabilities."""

    class_names: tuple[str, ...]
    log_sum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    count: int = 0
    labels: list[str] = field(default_factory=list)

    def add(self, prediction: Prediction) -> None:
        if self.log_sum.size == 0:
            self.log_sum = np.zeros(len(self.class_names), dtype=np.float64)
        self.log_sum += np.log(np.clip(prediction.probabilities, 1e-12, 1.0))
        self.count += 1
        self.labels.append(prediction.label)

    def result(self) -> Prediction | None:
        if self.count == 0:
            return None
        mean_log = self.log_sum / self.count
        probabilities = np.exp(mean_log - mean_log.max())
        probabilities /= probabilities.sum()
        return Prediction(probabilities, self.class_names)

    def consistency(self) -> float:
        """Fraction of individual chirps that agree with the aggregated label."""
        result = self.result()
        if result is None:
            return 0.0
        return sum(1 for label in self.labels if label == result.label) / self.count


@dataclass
class MeanAggregator:
    """Combine several chirp estimates of a regression model: their mean, in percent."""

    level_names: tuple[str, ...]
    level_values: tuple[float, ...]
    percents: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.percents)

    def add(self, estimate: LevelEstimate) -> None:
        self.percents.append(float(estimate.percent))
        self.labels.append(estimate.label)

    def result(self) -> LevelEstimate | None:
        if not self.percents:
            return None
        return LevelEstimate(float(np.mean(self.percents)), self.level_names, self.level_values)

    def consistency(self) -> float:
        """Fraction of individual chirps whose nearest level is the combined estimate's nearest level."""
        result = self.result()
        if result is None:
            return 0.0
        return sum(1 for label in self.labels if label == result.label) / self.count
