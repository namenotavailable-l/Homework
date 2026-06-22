from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class _SegmentationDataset(Dataset):
    def __init__(self, transforms: Optional[Callable]) -> None:
        self.transforms = transforms
        self.samples = []

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, index: int, remap) -> tuple:
        image_path, mask_path = self.samples[index]
        if not mask_path.is_file():
            raise FileNotFoundError(f"缺少标注：{mask_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = Image.fromarray(remap(np.asarray(source, dtype=np.int64)).astype(np.uint8), mode="L")
        return self.transforms(image, mask) if self.transforms else (image, mask)


class ADE20KDataset(_SegmentationDataset):
    """ADE20K A-150. Raw labels 1..150 become 0..149; background 0 is ignored."""

    def __init__(self, root_dir: str, split: str = "validation", transforms=None) -> None:
        super().__init__(transforms)
        root = Path(root_dir)
        image_dir, mask_dir = root / "images" / split, root / "annotations" / split
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"ADE20K 目录不完整：{image_dir} / {mask_dir}")
        self.samples = [(p, mask_dir / f"{p.stem}.png") for p in sorted(image_dir.glob("*.jpg"))]
        if not self.samples:
            raise RuntimeError(f"未在 {image_dir} 找到图像")

    def __getitem__(self, index: int):
        def remap(mask):
            output = np.full(mask.shape, 255, dtype=np.int64)
            valid = (mask >= 1) & (mask <= 150)
            output[valid] = mask[valid] - 1
            return output

        return self._load(index, remap)


class PASCALVOCDataset(_SegmentationDataset):
    """PASCAL VOC PAS-20. Background is ignored and foreground labels become 0..19."""

    def __init__(self, root_dir: str, split: str = "val", transforms=None) -> None:
        super().__init__(transforms)
        root = Path(root_dir)
        split_file = root / "ImageSets" / "Segmentation" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"缺少 VOC split 文件：{split_file}")
        ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.samples = [(root / "JPEGImages" / f"{item}.jpg", root / "SegmentationClass" / f"{item}.png") for item in ids]

    def __getitem__(self, index: int):
        def remap(mask):
            output = np.full(mask.shape, 255, dtype=np.int64)
            valid = (mask >= 1) & (mask <= 20)
            output[valid] = mask[valid] - 1
            return output

        return self._load(index, remap)


class PASCALContextDataset(_SegmentationDataset):
    """PASCAL Context PC-59 using preprocessed contiguous masks (0..58, 255 ignore)."""

    def __init__(self, root_dir: str, split: str = "val", transforms=None) -> None:
        super().__init__(transforms)
        root = Path(root_dir)
        split_file = root / "ImageSets" / "Context" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(
                f"缺少 Context split 文件：{split_file}。请先生成标准 PC-59 PNG 标注。"
            )
        ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.samples = [(root / "JPEGImages" / f"{item}.jpg", root / "ContextMasks" / f"{item}.png") for item in ids]

    def __getitem__(self, index: int):
        def remap(mask):
            invalid = (mask != 255) & ((mask < 0) | (mask >= 59))
            if np.any(invalid):
                raise ValueError("PASCAL Context 标注必须预处理为连续的 0..58（255 表示忽略）")
            return mask

        return self._load(index, remap)
