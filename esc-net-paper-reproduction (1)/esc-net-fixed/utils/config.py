import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("配置文件根节点必须是映射")
    return config


def load_class_names(path: str, expected_count: Optional[int] = None) -> List[str]:
    names_path = Path(path)
    if not names_path.is_file():
        raise FileNotFoundError(f"类别名称文件不存在：{names_path}")
    names = [line.strip() for line in names_path.read_text(encoding="utf-8").splitlines()]
    names = [name for name in names if name and not name.startswith("#")]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"类别名称文件为空或包含重复项：{names_path}")
    if expected_count is not None and len(names) != expected_count:
        raise ValueError(f"{names_path} 应包含 {expected_count} 类，实际为 {len(names)} 类")
    return names


def load_label_map(path: Optional[str]) -> Optional[Dict[int, int]]:
    if not path:
        return None
    map_path = Path(path)
    if not map_path.is_file():
        raise FileNotFoundError(f"标签映射文件不存在：{map_path}")
    with map_path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    return {int(source): int(target) for source, target in raw.items()}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
