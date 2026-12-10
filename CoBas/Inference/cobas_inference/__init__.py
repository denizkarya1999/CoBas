"""On-device inference for the CoBas battery-level fusion models.

The trained checkpoints are torchvision ResNet-18 networks that consume one
fused 256x256 RGB image built from the per-chirp mmWave, thermal and voice
captures. Each model family was trained with a slightly different fusion and
normalization recipe; ``specs`` records those recipes, ``preprocess`` applies
them, ``model`` loads and runs the network, ``session`` finds chirp triplets in
a capture session, and ``predictor`` ties it together.

A checkpoint is either a classifier over the eleven battery levels or a
regression model with one output (the level as a number). ``Predictor`` reads
which from the checkpoint and answers with a ``Prediction`` or a
``LevelEstimate``.
"""

from .specs import CLASS_NAMES, CLASSIFICATION, REGRESSION, FusionSpec, resolve_spec, spec_for_model_file
from .predictor import LevelEstimate, MeanAggregator, Predictor, Prediction, VoteAggregator

__all__ = [
    "CLASS_NAMES",
    "CLASSIFICATION",
    "REGRESSION",
    "FusionSpec",
    "LevelEstimate",
    "MeanAggregator",
    "Predictor",
    "Prediction",
    "VoteAggregator",
    "resolve_spec",
    "spec_for_model_file",
]
