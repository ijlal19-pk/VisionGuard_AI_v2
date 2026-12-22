from src.models.cbam import CBAM
from src.models.ensemble import StackingEnsemble
from src.models.mlp import GlaucomaMLP
from src.models.student import EfficientNetB0CBAMMultiTask
from src.models.teacher import ResNet34CBAMMultiTask
from src.models.transformer import DeiTTinyClassifier


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


__all__ = [
    "CBAM",
    "ResNet34CBAMMultiTask",
    "EfficientNetB0CBAMMultiTask",
    "DeiTTinyClassifier",
    "GlaucomaMLP",
    "StackingEnsemble",
    "count_parameters",
]
