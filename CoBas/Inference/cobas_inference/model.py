"""Load CoBas checkpoints (.pth or .pt) and run ResNet-18 with PyTorch.

Two kinds of checkpoint exist. A classifier ends in one output per battery
level and is read with softmax. A regression model (the "Regression-Based
Learning" notebooks) ends in ONE output neuron trained on the level scaled to
0-1; its checkpoint says ``"task": "regression"`` and carries the scale, the
clip range and the levels needed to turn the output back into percent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .specs import CLASS_NAMES, CLASSIFICATION, REGRESSION

STATE_KEY = "model_state_dict"


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #

def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a training checkpoint dict (weights plus the notebook's metadata)."""
    import torch

    path = Path(path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # metadata may hold objects outside the safe allowlist
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or STATE_KEY not in checkpoint:
        raise ValueError(f"{path} is not a CoBas checkpoint (missing {STATE_KEY!r})")
    return dict(checkpoint)


def checkpoint_metadata(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in checkpoint.items() if key != STATE_KEY}


def class_names_from_checkpoint(checkpoint: Mapping[str, Any]) -> list[str]:
    index_to_label = checkpoint.get("index_to_label")
    if isinstance(index_to_label, Mapping) and index_to_label:
        names = []
        for index in range(len(index_to_label)):
            if index in index_to_label:
                names.append(str(index_to_label[index]))
            elif str(index) in index_to_label:
                names.append(str(index_to_label[str(index)]))
            else:
                raise ValueError(f"index_to_label is missing index {index}")
        return names
    label_to_index = checkpoint.get("label_to_index")
    if isinstance(label_to_index, Mapping) and label_to_index:
        names = [""] * len(label_to_index)
        for label, index in label_to_index.items():
            names[int(index)] = str(label)
        return names
    num_classes = int(checkpoint[STATE_KEY]["fc.weight"].shape[0])
    if num_classes == len(CLASS_NAMES):
        return list(CLASS_NAMES)
    return [str(i) for i in range(num_classes)]


@dataclass(frozen=True)
class OutputHead:
    """How the network's raw output becomes a battery level.

    ``level_names`` are the eleven levels in order ('0%' ... '100%'): the
    classes of a classifier, and the levels a regression estimate is rounded to
    when it is compared with a true level (the notebooks' accuracy).
    """

    task: str
    level_names: tuple[str, ...]
    level_values: tuple[float, ...] = ()
    percent_scale: float = 100.0  # regression: output x scale = percent
    clip_range: tuple[float, float] = (0.0, 100.0)  # regression: percent is clipped to this

    @property
    def is_regression(self) -> bool:
        return self.task == REGRESSION


def output_neurons(checkpoint: Mapping[str, Any]) -> int:
    return int(checkpoint[STATE_KEY]["fc.weight"].shape[0])


def head_from_checkpoint(checkpoint: Mapping[str, Any]) -> OutputHead:
    """Read the output head: the notebook's "task" field, or one output neuron, means regression."""
    outputs = output_neurons(checkpoint)
    task = str(checkpoint.get("task") or "").strip().lower()
    if task == REGRESSION or (not task and outputs == 1):
        if outputs != 1:
            raise ValueError(f"A regression checkpoint must have one output neuron, found {outputs}")
        values = tuple(float(value) for value in (checkpoint.get("level_values") or range(0, 101, 10)))
        names = tuple(str(name) for name in (checkpoint.get("level_names") or ()))
        if len(names) != len(values):
            names = tuple(f"{value:g}%" for value in values)
        scale = float(checkpoint.get("percent_scale") or 100.0)
        low, high = checkpoint.get("clip_range_percent") or (0.0, 100.0)
        if not values or scale <= 0 or float(low) >= float(high):
            raise ValueError("The regression checkpoint's level list, scale or clip range is not usable")
        return OutputHead(REGRESSION, names, values, scale, (float(low), float(high)))
    return OutputHead(CLASSIFICATION, tuple(class_names_from_checkpoint(checkpoint)))


def build_resnet18(num_outputs: int):
    import torch
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_outputs)
    return model


def load_model(path: str | Path):
    """Return (eval-mode ResNet-18, OutputHead, metadata) for a .pth checkpoint."""
    checkpoint = load_checkpoint(path)
    head = head_from_checkpoint(checkpoint)
    model = build_resnet18(output_neurons(checkpoint))
    model.load_state_dict(checkpoint[STATE_KEY], strict=True)
    model.eval()
    return model, head, checkpoint_metadata(checkpoint)


def parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #

class TorchRunner:
    """Run a torch model on float32 NCHW numpy input; returns its raw output as numpy."""

    name = "torch"

    def __init__(self, model, threads: int | None = None):
        import torch

        if threads:
            torch.set_num_threads(int(threads))
        self.model = model.eval()
        self._torch = torch

    def __call__(self, x: np.ndarray) -> np.ndarray:
        tensor = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        with self._torch.inference_mode():
            return self.model(tensor).cpu().numpy()


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def to_percent(output: np.ndarray, head: OutputHead) -> np.ndarray:
    """Regression output (0-1 scale) -> battery percent, clipped as in the notebooks' ``to_percent``."""
    percent = np.asarray(output, dtype=np.float32).reshape(-1) * np.float32(head.percent_scale)
    return np.clip(percent, head.clip_range[0], head.clip_range[1]).astype(np.float64)
