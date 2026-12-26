"""The thermal standalone's input since the notebook of 2026-12-17.

The models of that notebook ("Thermal Image Regression Model Training", the
ten-position recordings) do not read the thermal picture. They read the
battery as temperatures: the frame's colors are turned back into the 24 x 32
sensor readings, the battery is cut out in °C above the surface beside it, the
average crop of the session is subtracted, and what is left is scaled from
-1..1 °C to 0..1 and enlarged to 224 x 224. Each function here mirrors one of
the notebook's (``read_celsius``, ``battery_crop``, ``difference_image``).

The session average is the one thing a frame does not carry. The notebook
takes it over every thermal frame of the session, all battery levels together,
so one frame can only be read against a session. ``SessionAverage`` stores one
on disk beside the models (``thermal_session_average.json``), and
``python -m cobas_inference thermal-reference`` makes it from a folder of
frames.

The notebooks of 2026-12-24 ("Training with All Datasets") compare every frame
with ONE average instead, made from the training frames only, and store it in
the checkpoint (``thermal_reference_celsius``). Such a model is read against
its own reference (``reference_from_checkpoint``): it needs no file, and a
file left beside it by another model cannot be taken for its own.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

from .specs import MODEL_INPUT_SIZE, THERMAL_FRAME_SIZE, ThermalCropSpec

# The session average a thermal battery-crop model is given, in the folder of the model.
REFERENCE_FILE_NAME = "thermal_session_average.json"

# The 1,201 colors of the app's heat map (Camera/thermal_camera/celsius_heat_map.py,
# CelsiusHeatMap.COLOR_STOPS), coldest first, stored as the notebook stores
# them: the step from each color to the next, int8, zlib, base64. Compared with
# the app's own table on 2026-12-18: equal. A frame drawn with another palette
# is refused by ``read_celsius``.
_HEAT_MAP_STEPS = (
    "eNrtVm2ywyAIBE/U+1+OCuIXqNU47Z/3pg2zAguLiW0AXgDI32hoZCchJKBE/Of+hhtNvCiabZzqYEM/tnfcouQUfyz+MfRMuXJv"
    "8NMdawcvNQ2YYlxR1tHNIo/7pofYT3c/7yxt3fdm3nKOQSrvLJMMxQmY5RF4ysWL6N/QHORXODDg39AEGmeNCp5GCxdHyzV3s/JO"
    "31IKryv/gLu5V3y8iK3+ZfKt6516BBVAGyW5SA5mvu2kluR/Vh8ZBQlxMfJc6xmmfYHbaYaqdq7ZTbRe7vT96l7lSE3IgKjLpOb4"
    "Um7UCqvdOTyq77i+L2/zXl87rNKrX+/UjmatUPseai7Oc82kn6lm/w5mXhQXIKaFABiQQVwyFoAofuj9nMZA/JoZUBNQ/WKxpOVk"
    "Teu72O6arH7b0Sh0+cM6iCOumU41175Zs+eGXLYZx2xIMzV0m5M2oZsI3W6IvJrzBv4DPxw="
)
_COLOR_WEIGHTS = np.array([65536, 256, 1], dtype=np.int64)  # one number per RGB color

_SESSION_IN_NAME = re.compile(r"(?:^|_)Session_(\d+)_")


@lru_cache(maxsize=1)
def heat_map() -> np.ndarray:
    """The app's heat map as int64 [1201, 3] RGB, coldest color first."""
    steps = np.frombuffer(zlib.decompress(base64.b64decode(_HEAT_MAP_STEPS)), dtype=np.int8)
    return steps.reshape(-1, 3).cumsum(axis=0, dtype=np.int64)


@lru_cache(maxsize=1)
def _color_lookup() -> tuple[np.ndarray, np.ndarray]:
    numbers = heat_map() @ _COLOR_WEIGHTS
    return numbers, np.argsort(numbers)


def read_celsius(path: str | Path, crop: ThermalCropSpec) -> np.ndarray:
    """Thermal frame -> the sensor temperatures in °C, float64 [24, 32], read from the frame's colors."""
    with Image.open(path) as image:
        if image.size != THERMAL_FRAME_SIZE:
            raise ValueError(
                f"the thermal frame {Path(path).name} is {image.size[0]}x{image.size[1]}; this model reads the "
                f"temperatures of a {THERMAL_FRAME_SIZE[0]}x{THERMAL_FRAME_SIZE[1]} frame"
            )
        pixels = np.asarray(image.convert("RGB"))
    numbers, order = _color_lookup()
    seen = pixels[:: crop.sensor_pixel, :: crop.sensor_pixel].astype(np.int64) @ _COLOR_WEIGHTS
    places = order[np.searchsorted(numbers, seen, sorter=order).clip(max=len(numbers) - 1)]
    if (numbers[places] != seen).any():
        raise ValueError(
            f"the thermal frame {Path(path).name} has a color that is not in the CoBas heat map; this model "
            "reads frames saved in the colored display"
        )
    return crop.coldest_celsius + crop.celsius_per_color * places


def battery_crop(celsius: np.ndarray, crop: ThermalCropSpec) -> np.ndarray:
    """The battery and a narrow strip around it, in °C above the median of the surface beside it."""
    surface = celsius[slice(*crop.surface_rows), slice(*crop.surface_columns)]
    return (celsius - np.median(surface))[slice(*crop.crop_rows), slice(*crop.crop_columns)]


def frame_crop(path: str | Path, crop: ThermalCropSpec) -> np.ndarray:
    return battery_crop(read_celsius(path, crop), crop)


def difference_input(difference: np.ndarray, crop: ThermalCropSpec) -> np.ndarray:
    """Crop minus session average (°C) -> float32 [1, 3, 224, 224], the notebook's ``difference_image``.

    The notebook enlarges with torchvision's ``resize`` on a float tensor,
    which is bilinear interpolation without aligned corners; so is this.
    """
    import torch

    low, high = crop.difference_range
    scaled = ((torch.from_numpy(np.ascontiguousarray(difference)).float() - low) / (high - low)).clamp(0, 1)
    picture = torch.nn.functional.interpolate(
        scaled.expand(1, 3, -1, -1), size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="bilinear", align_corners=False
    )
    return picture.numpy()


def difference_picture(difference: np.ndarray, crop: ThermalCropSpec) -> np.ndarray:
    """The same input as a uint8 [224, 224, 3] gray picture, for a file a person looks at."""
    return np.rint(difference_input(difference, crop)[0].transpose(1, 2, 0) * 255.0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# The session average
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SessionAverage:
    """The average battery crop of a session's thermal frames, in °C: what one frame is compared with."""

    celsius: np.ndarray
    frames: int
    source: str
    made: str = ""

    def describe(self) -> str:
        """One line for a log: 'the average of 1,100 frames (session 4 of ...)'."""
        return f"the average of {self.frames:,} thermal frames ({self.source})"

    def check(self, crop: ThermalCropSpec) -> None:
        expected = (crop.crop_rows[1] - crop.crop_rows[0], crop.crop_columns[1] - crop.crop_columns[0])
        if self.celsius.shape != expected:
            raise ValueError(
                f"the session average is {self.celsius.shape[0]}x{self.celsius.shape[1]} sensor pixels; "
                f"this model's battery crop is {expected[0]}x{expected[1]}"
            )

    def save(self, path: str | Path, crop: ThermalCropSpec) -> Path:
        path = Path(path)
        record = {
            "what": "Average battery crop of a session's thermal frames, in °C above the surface beside the battery",
            "source": self.source,
            "frames": self.frames,
            "made": self.made,
            "crop_rows": list(crop.crop_rows),
            "crop_columns": list(crop.crop_columns),
            "surface_rows": list(crop.surface_rows),
            "surface_columns": list(crop.surface_columns),
            "celsius": [[round(float(value), 6) for value in row] for row in self.celsius],
        }
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SessionAverage":
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
            celsius = np.asarray(record["celsius"], dtype=np.float64)
            frames, source = int(record["frames"]), str(record["source"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{Path(path).name} is not a usable session average") from error
        if celsius.ndim != 2 or not np.isfinite(celsius).all():
            raise ValueError(f"{Path(path).name} is not a usable session average")
        return cls(celsius, frames, source, str(record.get("made", "")))

    @classmethod
    def from_frames(cls, paths: Iterable[str | Path], crop: ThermalCropSpec, source: str) -> "SessionAverage":
        """Average the battery crops of the given frames, as the notebook does for a session."""
        total, count = None, 0
        for path in paths:
            one = frame_crop(path, crop)
            total = one if total is None else total + one
            count += 1
        if not count:
            raise ValueError("no thermal frame to average")
        return cls(total / count, count, source, datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"))


def reference_path(model_path: str | Path) -> Path:
    """Where the session average of a thermal battery-crop model is looked for: beside the model."""
    return Path(model_path).parent / REFERENCE_FILE_NAME


def reference_from_checkpoint(metadata: Mapping[str, Any], crop: ThermalCropSpec) -> SessionAverage | None:
    """The reference a checkpoint carries itself (``thermal_reference_celsius``); None when it carries none."""
    stored = metadata.get("thermal_reference_celsius")
    if stored is None:
        return None
    try:
        celsius = np.asarray(stored, dtype=np.float64)
        frames = int(metadata.get("thermal_reference_frames") or 0)
    except (TypeError, ValueError) as error:
        raise ValueError("the checkpoint's own thermal reference is not usable") from error
    if celsius.ndim != 2 or not np.isfinite(celsius).all():
        raise ValueError("the checkpoint's own thermal reference is not usable")
    reference = SessionAverage(celsius, frames, "the model's training frames, stored in its checkpoint")
    reference.check(crop)
    return reference


def load_reference(
    model_path: str | Path, crop: ThermalCropSpec, metadata: Mapping[str, Any] | None = None
) -> SessionAverage:
    """What a thermal battery-crop model compares every frame with: its checkpoint's own reference, else the file beside it."""
    own = reference_from_checkpoint(metadata or {}, crop)
    if own is not None:
        return own
    path = reference_path(model_path)
    if not path.is_file():
        raise ValueError(
            f"{Path(model_path).name} compares every thermal frame with the average of its session, and "
            f"{path.name} is not in the model's folder. Make it with: "
            "python -m cobas_inference thermal-reference FRAMES_FOLDER --model MODEL"
        )
    reference = SessionAverage.load(path)
    reference.check(crop)
    return reference


def session_frames(folder: str | Path, session: int | None = None) -> list[Path]:
    """The thermal PNG frames under a folder, sorted; with ``session``, only the files named 'Session_<n>_...'."""
    frames = []
    for path in sorted(Path(folder).rglob("*.png")):
        if session is not None:
            match = _SESSION_IN_NAME.search(path.name)
            if match is None or int(match.group(1)) != session:
                continue
        frames.append(path)
    return frames
