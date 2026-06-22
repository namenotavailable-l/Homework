from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class COCOStuffDataset(Dataset):
    """COCO-Stuff dataset with strict image/mask pairing and optional label remapping."""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transforms: Optional[Callable] = None,
        label_map: Optional[Dict[int, int]] = None,
        num_classes: int = 171,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transforms = transforms
        self.label_map = label_map
        self.num_classes = num_classes
        self.label_lut = None
        if label_map is not None:
            size = max(256, max(int(key) for key in label_map) + 1)
            self.label_lut = np.full(size, 255, dtype=np.int64)
            for source, target in label_map.items():
                self.label_lut[int(source)] = int(target)
        self.image_dir = self.root_dir / "images" / split
        self.mask_dir = self.root_dir / "annotations" / split

        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"COCO-Stuff 目录不完整：需要 {self.image_dir} 和 {self.mask_dir}"
            )

        extensions = {".jpg", ".jpeg", ".png"}
        candidates = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in extensions)
        self.samples = [(p, self.mask_dir / f"{p.stem}.png") for p in candidates]
        missing = [str(mask) for _, mask in self.samples if not mask.is_file()]
        if missing:
            preview = "\n".join(missing[:5])
            raise FileNotFoundError(f"发现 {len(missing)} 个图像缺少标注，例如：\n{preview}")
        if not self.samples:
            raise RuntimeError(f"未在 {self.image_dir} 找到图像")

    def __len__(self) -> int:
        return len(self.samples)

    def _remap_mask(self, mask: Image.Image) -> Image.Image:
        array = np.asarray(mask, dtype=np.int64)
        if self.label_lut is not None:
            remapped = np.full(array.shape, 255, dtype=np.int64)
            within_lut = (array >= 0) & (array < len(self.label_lut))
            remapped[within_lut] = self.label_lut[array[within_lut]]
            array = remapped
        invalid = (array != 255) & ((array < 0) | (array >= self.num_classes))
        if np.any(invalid):
            values = np.unique(array[invalid]).tolist()
            raise ValueError(
                f"标注包含超出 [0, {self.num_classes - 1}] 的标签 {values[:10]}；"
                "请通过 label_map_file 配置官方标签映射。"
            )
        return Image.fromarray(array.astype(np.uint8), mode="L")

    def __getitem__(self, index: int):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = self._remap_mask(source)
        return self.transforms(image, mask) if self.transforms else (image, mask)
