import argparse
from pathlib import Path

from utils.config import load_class_names, load_config


def require(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} 不存在：{path}")


def main(config_path: str) -> None:
    config = load_config(config_path)
    dataset = config["dataset"]
    root = Path(dataset["root_dir"])
    require(root, "数据集根目录")
    names = load_class_names(dataset["class_names_file"])
    name = dataset["name"].upper()
    if name == "COCO_STUFF":
        for split in (dataset.get("train_split", "train"), dataset.get("val_split", "val")):
            require(root / "images" / split, f"COCO-Stuff {split} 图像目录")
            require(root / "annotations" / split, f"COCO-Stuff {split} 标注目录")
    elif name == "ADE20K":
        split = dataset.get("split", "validation")
        require(root / "images" / split, "ADE20K 图像目录")
        require(root / "annotations" / split, "ADE20K 标注目录")
    elif name == "PASCAL_VOC":
        require(root / "ImageSets" / "Segmentation" / f"{dataset.get('split', 'val')}.txt", "VOC split")
    elif name == "PASCAL_CONTEXT":
        require(root / "ImageSets" / "Context" / f"{dataset.get('split', 'val')}.txt", "Context split")
    else:
        raise ValueError(f"未知数据集：{name}")
    print(f"Data check passed: {name}, {len(names)} classes, root={root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    main(parser.parse_args().config)
