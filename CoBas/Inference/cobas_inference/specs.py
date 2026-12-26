"""Per-family preprocessing specifications for the CoBas fusion checkpoints.

Every number here was read from the Colab training notebooks in the Drive
"Training Pipelines" folder (October 2026). The four families differ in how
each modality image is resized, how the images are combined, and how the fused
image is normalized before ResNet-18. A wrong spec silently degrades accuracy,
so the registry is explicit and checkpoint metadata is used to cross-check it.

The regression notebooks ("Regression-Based Learning", December 2026) train the
same seven families on the same inputs: every recipe below was compared with
them on 2026-12-09 and none differs. Only the network's output changes (one
number instead of eleven classes, see ``model.OutputHead``) and the name of the
saved file (see ``REGRESSION_RUN_NAMES``).

The notebooks of the ten-position recordings (run on 2026-12-18) train three
models each and put the training into the file name (``regression_run``). All
16 were compared with the notebooks above on 2026-12-18: 15 prepare their
inputs with the same code. The thermal standalone does not: its model reads the
battery in °C compared with its session (``ThermalCropSpec``), and its
checkpoint says so in ``model_input``.

The notebooks of 2026-12-24 ("Training with All Datasets") no longer carry
recipes of their own: they import this package at a fixed commit and make every
training input with it, and the checkpoint names the commit
(``cobas_inference_commit``). A recipe here must not change for a checkpoint
that is already trained. Their thermal standalone is compared with one average
of its training frames, which its checkpoint carries (``thermal.py``).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

MMWAVE = "mmwave"
THERMAL = "thermal"
VOICE = "voice"
MODALITIES = (MMWAVE, THERMAL, VOICE)

CLASS_NAMES: tuple[str, ...] = tuple(f"{value}%" for value in range(0, 101, 10))

# What a checkpoint's output means. The checkpoint decides ("task" in its
# metadata, one output neuron); a file name only hints at it.
CLASSIFICATION = "classification"
REGRESSION = "regression"

# Models are PyTorch checkpoints; either extension is accepted.
MODEL_SUFFIXES = (".pth", ".pt")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FUSED_SIZE = 256
MODEL_INPUT_SIZE = 224

# What the Battery Reader app saves for one chirp, and so what every model was
# trained on (the same in the October and December 2026 datasets).
# ``preprocess.check_inputs`` compares a chirp's files with these before a
# model reads them.
MMWAVE_FRAME_SIZE = (724, 256)  # range-angle frame, width x height
THERMAL_FRAME_SIZE = (640, 480)  # rendered thermal frame, width x height
VOICE_SAMPLE_RATE = 48_000  # Hz, mono
CHIRP_SECONDS = 2.0  # length of one voice recording

# Fusion arithmetic modes (see preprocess.fuse).
PER_IMAGE_MINMAX = "per_image_minmax"  # each image min-max -> [0,1], weighted sum, x255
DIV255 = "div255"  # each image /255, weighted sum, clip [0,1], x255
RAW255 = "raw255"  # weighted sum on 0..255, clip, round

# Tensor normalization after the crop/resize (see preprocess.to_model_input).
IMAGENET = "imagenet"  # ToTensor then Normalize(ImageNet mean/std)
UNIT = "unit"  # ToTensor only (0..1)

# How the fused (or single) image becomes the network input.
RESIZE256_CROP224 = "resize256_crop224"  # fusion families: 256x256 image, center crop 224
RESIZE224 = "resize224"  # voice standalone: Resize((224, 224)) bilinear, no crop
NATIVE = "native"  # mmWave standalone: ToTensor on the raw frame, no resize
BATTERY_CROP = "battery_crop"  # thermal standalone since 2026-12-17: see ThermalCropSpec


@dataclass(frozen=True)
class VoiceSpec:
    """How a 2 s chirp recording becomes a spectrogram image."""

    fmin: float = 17_500.0
    fmax: float = 20_000.0
    n_mels: int = 224
    # "rint": np.rint(unit * 255); "floor": (255 * unit).astype(np.uint8)
    quantize: str = "rint"
    # Low frequencies must end up at the bottom of the image. The notebooks flip
    # either the mel matrix before the LANCZOS resize or the finished 256x256
    # image after it; the two differ by at most one LSB, so keep them distinct.
    flip_stage: str = "before_resize"
    # Fusion families save a grayscale 256x256 LANCZOS image; the voice
    # standalone applies matplotlib's magma colormap and keeps the native
    # n_mels x frames size (the network transform resizes it to 224x224).
    colormap: str | None = None
    save_size: int | None = 256


@dataclass(frozen=True)
class ImageSpec:
    """How a raster modality (mmWave JPG or thermal PNG) is prepared."""

    # PIL filter used to reach 256x256 from the source size; "none" keeps the
    # native frame (mmWave standalone).
    resize: str = "bilinear"  # "bilinear" | "lanczos" | "none"
    # Thermal-Voice quirk: Resize(256) -> CenterCrop(224) was saved to disk and
    # the fusion step later resized that 224 image back to 256 with LANCZOS.
    pre_crop_224: bool = False


@dataclass(frozen=True)
class ThermalCropSpec:
    """How the thermal notebook of 2026-12-17 turns a thermal frame into the network input.

    The frame's colors are read back as the 24 x 32 sensor temperatures (the
    app draws 15-30 °C with the 1,201 colors of its heat map, every sensor
    pixel as a 20 x 20 block). The battery is cut out in °C above the median
    of the surface beside it, a reference average crop is subtracted (the
    session's, or since 2026-12-24 the one the checkpoint carries), and that
    difference is scaled from ``difference_range`` to 0-1 and enlarged
    to 224 x 224 (see ``thermal.py``). Rows and columns are sensor pixels,
    first and one past the last, as in the notebook's slices.
    """

    sensor_pixel: int = 20  # width and height of one sensor pixel in the frame
    coldest_celsius: float = 15.0
    celsius_per_color: float = 0.0125
    crop_rows: tuple[int, int] = (6, 21)
    crop_columns: tuple[int, int] = (4, 14)
    surface_rows: tuple[int, int] = (5, 20)
    surface_columns: tuple[int, int] = (13, 17)
    difference_range: tuple[float, float] = (-1.0, 1.0)  # °C, scaled to 0-1 and clipped


@dataclass(frozen=True)
class FusionSpec:
    family: str
    model_filename: str
    modalities: tuple[str, ...]
    weights: tuple[float, ...]
    fusion_norm: str
    tensor_norm: str
    images: Mapping[str, ImageSpec] = field(default_factory=dict)
    voice: VoiceSpec | None = None
    weights_source: str = "registry default (equal)"
    tensor_pipeline: str = RESIZE256_CROP224
    thermal_crop: ThermalCropSpec | None = None  # set with the BATTERY_CROP pipeline

    def with_weights(self, weights: Sequence[float], source: str) -> "FusionSpec":
        total = float(sum(weights))
        if total <= 0:
            raise ValueError(f"Fusion weights must be positive: {weights}")
        normalized = tuple(float(w) / total for w in weights)
        if len(normalized) != len(self.modalities):
            raise ValueError(
                f"{len(normalized)} weights given for {len(self.modalities)} modalities"
            )
        return replace(self, weights=normalized, weights_source=source)

    @property
    def equal_weights(self) -> bool:
        return max(self.weights) - min(self.weights) < 1e-9

    def describe(self) -> str:
        parts = [
            f"family={self.family}",
            "modalities=" + ":".join(self.modalities),
            "weights=" + ":".join(f"{w:.4f}" for w in self.weights) + f" ({self.weights_source})",
            f"fusion={self.fusion_norm}",
            f"tensor={self.tensor_norm} via {self.tensor_pipeline}",
        ]
        for name in self.modalities:
            if name == VOICE and self.voice is not None:
                colour = f" {self.voice.colormap}" if self.voice.colormap else " gray"
                size = f" {self.voice.save_size}px" if self.voice.save_size else " native"
                parts.append(
                    f"voice=mel{self.voice.n_mels} {self.voice.fmin:g}-{self.voice.fmax:g}Hz "
                    f"{self.voice.quantize} flip:{self.voice.flip_stage}{colour}{size}"
                )
            elif name == THERMAL and self.thermal_crop is not None:
                crop = self.thermal_crop
                low, high = crop.difference_range
                parts.append(
                    f"thermal=°C from the frame's colors, sensor rows {crop.crop_rows[0]}-{crop.crop_rows[1] - 1} "
                    f"columns {crop.crop_columns[0]}-{crop.crop_columns[1] - 1} above the surface beside it, "
                    f"minus the reference average, {low:g} to {high:g} °C scaled to 0-1"
                )
            elif name in self.images:
                image = self.images[name]
                extra = " pre-crop224" if image.pre_crop_224 else ""
                parts.append(f"{name}={image.resize}{extra}")
        return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Registry keyed by checkpoint filename
# --------------------------------------------------------------------------- #

THREE_MODAL = FusionSpec(
    family="mmwave_thermal_voice",
    model_filename="CoBas_mmwave_thermal_voice_fusion_model.pth",
    modalities=(MMWAVE, THERMAL, VOICE),
    weights=(1 / 3, 1 / 3, 1 / 3),
    fusion_norm=PER_IMAGE_MINMAX,
    tensor_norm=IMAGENET,
    images={MMWAVE: ImageSpec("bilinear"), THERMAL: ImageSpec("bilinear")},
    voice=VoiceSpec(quantize="rint", flip_stage="before_resize"),
)

MMWAVE_THERMAL = FusionSpec(
    family="mmwave_thermal",
    model_filename="CoBas_mmwave_thermal_fusion_model.pth",
    modalities=(MMWAVE, THERMAL),
    weights=(0.5, 0.5),
    fusion_norm=DIV255,
    tensor_norm=UNIT,
    images={MMWAVE: ImageSpec("bilinear"), THERMAL: ImageSpec("bilinear")},
    voice=None,
)

MMWAVE_VOICE = FusionSpec(
    family="mmwave_voice",
    model_filename="CoBas_mmwave_and_voice_fusion_model.pth",
    modalities=(MMWAVE, VOICE),
    weights=(0.5, 0.5),
    fusion_norm=RAW255,
    tensor_norm=UNIT,
    images={MMWAVE: ImageSpec("bilinear")},
    voice=VoiceSpec(quantize="rint", flip_stage="after_resize"),
)

THERMAL_VOICE = FusionSpec(
    family="thermal_voice",
    model_filename="CoBas_thermal_and_voice_model.pth",
    modalities=(THERMAL, VOICE),
    weights=(0.5, 0.5),
    fusion_norm=RAW255,
    tensor_norm=UNIT,
    images={THERMAL: ImageSpec("bilinear", pre_crop_224=True)},
    voice=VoiceSpec(quantize="floor", flip_stage="after_resize"),
)

# --------------------------------------------------------------------------- #
# Standalone (single-modality) models from the "Standalone" training notebooks
# --------------------------------------------------------------------------- #

THERMAL_ONLY = FusionSpec(
    family="thermal",
    model_filename="CoBas_thermal_model.pth",
    modalities=(THERMAL,),
    weights=(1.0,),
    fusion_norm=RAW255,  # a single image passes through unchanged
    tensor_norm=UNIT,  # Resize(256) -> CenterCrop(224) -> ToTensor
    images={THERMAL: ImageSpec("bilinear")},
)

# The thermal standalone of the ten-position notebooks (2026-12-17 on). The
# file name does not tell it from the one above; the checkpoint's "model_input"
# does, and ``resolve_spec`` takes this recipe when it is there.
THERMAL_BATTERY_CROP = replace(THERMAL_ONLY, tensor_pipeline=BATTERY_CROP, thermal_crop=ThermalCropSpec())

MMWAVE_ONLY = FusionSpec(
    family="mmwave",
    model_filename="CoBas_mmWave_model.pth",
    modalities=(MMWAVE,),
    weights=(1.0,),
    fusion_norm=RAW255,
    tensor_norm=UNIT,  # ToTensor only: the raw 724x256 range-angle frame
    images={MMWAVE: ImageSpec("none")},
    tensor_pipeline=NATIVE,
)

VOICE_ONLY = FusionSpec(
    family="voice",
    model_filename="CoBas_voice_reflection_recognition_model.pth",
    modalities=(VOICE,),
    weights=(1.0,),
    fusion_norm=RAW255,
    tensor_norm=UNIT,  # Resize((224, 224)) -> ToTensor on the magma spectrogram
    voice=VoiceSpec(quantize="floor", flip_stage="before_resize", colormap="magma", save_size=None),
    tensor_pipeline=RESIZE224,
)

REGISTRY: dict[str, FusionSpec] = {
    spec.model_filename.lower(): spec
    for spec in (THREE_MODAL, MMWAVE_THERMAL, MMWAVE_VOICE, THERMAL_VOICE, THERMAL_ONLY, MMWAVE_ONLY, VOICE_ONLY)
}

FAMILIES: dict[str, FusionSpec] = {spec.family: spec for spec in REGISTRY.values()}

# A regression notebook saves its best model as
# "<notebook name, spaces as underscores>_Run_<UTC time>.pth", for example
# "Thermal_Image_Regression_Model_Training_Run_20261210T015012_123456Z.pth".
# The notebooks of the ten-position recordings train three models each and put
# the training between the two parts: "..._Training_With_6_Positions_Run_<UTC time>.pth"
# (also "One_Session" and "All_Sessions"; "All_Datasets" in the notebooks of
# 2026-12-24). The notebook decides the recipe; the training only says which
# recordings the model learned from.
# Keys are the notebook names in lower case; values are the families above.
REGRESSION_RUN_NAMES: dict[str, str] = {
    "three-modal_fusion_regression_model_training": "mmwave_thermal_voice",
    "mmwave_-_thermal_fusion_regression_model_training": "mmwave_thermal",
    "mmwave_-_voice_reflection_fusion_regression_model_training": "mmwave_voice",
    "thermal_-_voice_reflection_fusion_regression_model_training": "thermal_voice",
    "thermal_image_regression_model_training": "thermal",
    "mmwave_recognition_regression_model_training": "mmwave",
    "voice_reflection_recognition_regression_model_training": "voice",
}
_RUN_SUFFIX = re.compile(r"_run_(.+)$", re.IGNORECASE)  # lenient: a download may add " (1)"

_RATIO_PATTERN = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))+")
_META_KEY_TO_MODALITY = {"mmwave": MMWAVE, "thermal": THERMAL, "voice": VOICE}


def is_model_file(path: str | Path) -> bool:
    """True for a PyTorch checkpoint: the only model format CoBas uses."""
    return Path(path).suffix.lower() in MODEL_SUFFIXES


class RegressionRun(NamedTuple):
    """What a regression notebook's file name says about its model."""

    family: str
    run: str  # the UTC time in the name ('20261210T015012_123456Z'), or '' when it was renamed away
    training: str = ""  # 'All Datasets', 'With 6 Positions', ...; '' where the file name carries none


def regression_run(path: str | Path) -> RegressionRun | None:
    """(family, run id, training) when the file name is a regression notebook's, else None.

    The training is whatever stands between the notebook name and ``_Run_``,
    with spaces for the underscores. It is not checked against a list, so a
    notebook can name a new training without a change here.
    """
    stem = Path(path).stem.replace(" ", "_")
    match = _RUN_SUFFIX.search(stem)
    name = stem[: match.start()] if match else stem
    run = match.group(1) if match else ""
    lowered = name.lower()
    family = REGRESSION_RUN_NAMES.get(lowered)
    if family is not None:
        return RegressionRun(family, run)
    for notebook, family in REGRESSION_RUN_NAMES.items():
        if lowered.startswith(notebook + "_"):
            training = name[len(notebook) + 1 :].replace("_", " ").strip()
            if training:
                return RegressionRun(family, run, training)
    return None


def task_for_model_file(path: str | Path) -> str:
    """REGRESSION or CLASSIFICATION, judged from the file name alone (for listing models unopened)."""
    return REGRESSION if regression_run(path) is not None else CLASSIFICATION


def spec_for_model_file(path: str | Path) -> FusionSpec:
    """Return the registry spec for a checkpoint filename (.pth or .pt)."""
    name = Path(path).name.lower()
    if name.endswith(".pt"):
        name = name[: -len(".pt")] + ".pth"  # the registry is keyed by the .pth names
    if name in REGISTRY:
        return REGISTRY[name]
    run = regression_run(path)
    if run is not None:
        return FAMILIES[run[0]]
    known = ", ".join(sorted(REGISTRY))
    raise KeyError(
        f"No preprocessing spec for {Path(path).name!r}. Known: {known}, and the regression "
        "notebooks' '<notebook name>[_<training>]_Run_<time>.pth' files"
    )


def weights_from_folder_name(name: str) -> tuple[int, ...] | None:
    """Parse '1 - 1 - 2 Fusions' into (1, 1, 2)."""
    match = _RATIO_PATTERN.match(name)
    if not match:
        return None
    numbers = re.findall(r"\d+", name[: match.end()])
    return tuple(int(n) for n in numbers)


def weights_from_metadata(spec: FusionSpec, metadata: Mapping[str, Any]) -> tuple[float, ...] | None:
    raw = metadata.get("fusion_weights")
    if not isinstance(raw, Mapping):
        return None
    by_modality: dict[str, float] = {}
    for key, value in raw.items():
        modality = _META_KEY_TO_MODALITY.get(str(key).lower())
        if modality is None:
            warnings.warn(f"Unknown fusion weight key {key!r} in checkpoint metadata")
            return None
        by_modality[modality] = float(value)
    if set(by_modality) != set(spec.modalities):
        warnings.warn(
            f"Checkpoint fusion weights {sorted(by_modality)} do not match the "
            f"{spec.family} modalities {spec.modalities}"
        )
        return None
    return tuple(by_modality[m] for m in spec.modalities)


def resolve_spec(
    model_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
    *,
    weights_override: Sequence[float] | None = None,
) -> FusionSpec:
    """Build the spec for a model: registry, then checkpoint metadata, then folder name.

    Resolution order for the fusion weights:
    1. explicit ``weights_override`` (CLI),
    2. ``fusion_weights`` stored in the checkpoint (three-modal, mmWave-Thermal,
       mmWave-Voice families store it; Thermal-Voice does not),
    3. the ratio in the parent folder name, e.g. ``1 - 2 Fusions``,
    4. equal weights.
    """
    model_path = Path(model_path)
    spec = spec_for_model_file(model_path)
    metadata = metadata or {}
    if reads_battery_crop(metadata):
        if spec.family != THERMAL_BATTERY_CROP.family:
            warnings.warn(f"Checkpoint describes a battery crop input, but {model_path.name} is a {spec.family} model")
        else:
            spec = THERMAL_BATTERY_CROP

    if weights_override is not None:
        spec = spec.with_weights(weights_override, "command line")
    else:
        from_meta = weights_from_metadata(spec, metadata)
        if from_meta is not None:
            spec = spec.with_weights(from_meta, "checkpoint metadata")
        else:
            ratio = weights_from_folder_name(model_path.parent.name)
            if ratio is not None and len(ratio) == len(spec.modalities):
                spec = spec.with_weights(ratio, f"folder name {model_path.parent.name!r}")

    _cross_check_metadata(spec, metadata)
    return spec


def reads_battery_crop(metadata: Mapping[str, Any]) -> bool:
    """True when the checkpoint says its input is the battery crop of the thermal notebook of 2026-12-17."""
    return "battery crop" in str(metadata.get("model_input", "")).lower()


_CROP_TEXT = re.compile(
    r"sensor rows (\d+)-(\d+), columns (\d+)-(\d+).*?(-?\d+(?:\.\d+)?) to (-?\d+(?:\.\d+)?) °C", re.DOTALL
)


def _cross_check_battery_crop(crop: ThermalCropSpec, metadata: Mapping[str, Any]) -> None:
    """Warn when the checkpoint names another crop or temperature range than the registry's."""
    match = _CROP_TEXT.search(str(metadata.get("model_input", "")))
    if match is None:
        warnings.warn("Checkpoint describes a battery crop input in words the registry cannot check")
        return
    row0, row1, column0, column1 = (int(match.group(i)) for i in range(1, 5))
    stored = ((row0, row1 + 1), (column0, column1 + 1), (float(match.group(5)), float(match.group(6))))
    if stored != (crop.crop_rows, crop.crop_columns, crop.difference_range):
        warnings.warn(
            f"Checkpoint battery crop {metadata.get('model_input')!r} differs from the registry's "
            f"rows {crop.crop_rows}, columns {crop.crop_columns}, range {crop.difference_range}"
        )


def _cross_check_metadata(spec: FusionSpec, metadata: Mapping[str, Any]) -> None:
    """Warn when checkpoint metadata disagrees with the registry recipe."""
    if spec.thermal_crop is not None:
        _cross_check_battery_crop(spec.thermal_crop, metadata)
    mean = metadata.get("model_input_mean")
    std = metadata.get("model_input_std")
    if mean is not None and std is not None:
        is_unit = all(abs(float(m)) < 1e-9 for m in mean) and all(abs(float(s) - 1) < 1e-9 for s in std)
        expected = UNIT if is_unit else IMAGENET
        if expected != spec.tensor_norm:
            warnings.warn(
                f"Checkpoint says tensor normalization {expected!r} but the registry "
                f"recipe for {spec.family} uses {spec.tensor_norm!r}"
            )
    text = str(metadata.get("fusion_normalization", "")).lower()
    if text:
        uses_minmax = "min-max" in text and "no min-max" not in text
        if uses_minmax and spec.fusion_norm != PER_IMAGE_MINMAX:
            warnings.warn(f"Checkpoint describes min-max fusion; registry uses {spec.fusion_norm}")
        if "divided by 255" in text and spec.fusion_norm != DIV255:
            warnings.warn(f"Checkpoint describes /255 fusion; registry uses {spec.fusion_norm}")
        if text.strip() == "none" and spec.fusion_norm != RAW255:
            warnings.warn(f"Checkpoint describes raw fusion; registry uses {spec.fusion_norm}")
    band = metadata.get("voice_frequency_range_hz")
    if band and spec.voice is not None:
        lo, hi = (float(band[0]), float(band[1]))
        if abs(lo - spec.voice.fmin) > 1e-6 or abs(hi - spec.voice.fmax) > 1e-6:
            warnings.warn(
                f"Checkpoint voice band {lo:g}-{hi:g} Hz differs from registry "
                f"{spec.voice.fmin:g}-{spec.voice.fmax:g} Hz"
            )
