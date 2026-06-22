__all__ = ["SegmentationLoss", "Evaluator"]


def __getattr__(name):
    if name == "SegmentationLoss":
        from .losses import SegmentationLoss

        return SegmentationLoss
    if name == "Evaluator":
        from .metrics import Evaluator

        return Evaluator
    raise AttributeError(name)
