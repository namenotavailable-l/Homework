from .coco_stuff import COCOStuffDataset
from .evaluation_datasets import ADE20KDataset, PASCALContextDataset, PASCALVOCDataset
from .transforms import SegmentationTransform

__all__ = [
    "COCOStuffDataset",
    "ADE20KDataset",
    "PASCALVOCDataset",
    "PASCALContextDataset",
    "SegmentationTransform",
]
