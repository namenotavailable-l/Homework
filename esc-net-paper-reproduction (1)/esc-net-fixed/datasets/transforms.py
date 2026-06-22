from typing import Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import functional as F


class SegmentationTransform:
    """Apply synchronized geometric transforms and CLIP normalization."""

    def __init__(self, is_train: bool = True, image_size: int = 336, hflip_prob: float = 0.5) -> None:
        self.is_train = is_train
        self.image_size = int(image_size)
        self.hflip_prob = hflip_prob
        self.normalize = T.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        )

    def __call__(self, image: Image.Image, mask: Optional[Image.Image] = None):
        size: Tuple[int, int] = (self.image_size, self.image_size)
        image = F.resize(image, size, interpolation=T.InterpolationMode.BICUBIC, antialias=True)
        if mask is not None:
            mask = F.resize(mask, size, interpolation=T.InterpolationMode.NEAREST)
        if self.is_train and torch.rand(()).item() < self.hflip_prob:
            image = F.hflip(image)
            mask = F.hflip(mask) if mask is not None else None
        image_tensor = self.normalize(F.to_tensor(image))
        if mask is None:
            return image_tensor
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy()).long()
        return image_tensor, mask_tensor
