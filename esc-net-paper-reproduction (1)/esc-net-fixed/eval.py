import argparse
from pathlib import Path

import clip
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.evaluation_datasets import ADE20KDataset, PASCALContextDataset, PASCALVOCDataset
from datasets.transforms import SegmentationTransform
from models.esc_net import ESCNet
from utils.config import load_class_names, load_config
from utils.metrics import Evaluator


DATASETS = {
    "ADE20K": (ADE20KDataset, 150, "validation"),
    "PASCAL_VOC": (PASCALVOCDataset, 20, "val"),
    "PASCAL_CONTEXT": (PASCALContextDataset, 59, "val"),
}


def load_model_checkpoint(model: torch.nn.Module, checkpoint_path: str, device) -> dict:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"模型 checkpoint 不存在：{path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return checkpoint if isinstance(checkpoint, dict) else {}


def evaluate(config_path: str) -> float:
    config = load_config(config_path)
    dataset_config, eval_config = config["dataset"], config["eval"]
    dataset_name = dataset_config["name"].upper()
    if dataset_name not in DATASETS:
        raise ValueError(f"未知数据集 {dataset_name}，可选值：{', '.join(DATASETS)}")
    dataset_class, expected_classes, default_split = DATASETS[dataset_name]
    class_names = load_class_names(dataset_config["class_names_file"], expected_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = SegmentationTransform(False, dataset_config["image_size"])
    dataset = dataset_class(
        dataset_config["root_dir"], dataset_config.get("split", default_split), transform
    )
    loader = DataLoader(
        dataset,
        batch_size=eval_config.get("batch_size", 1),
        shuffle=False,
        num_workers=eval_config.get("num_workers", 2),
        pin_memory=device.type == "cuda",
    )
    model_config = config.get("model", {})
    model = ESCNet(
        model_name=model_config.get("name", "ViT-B/16"),
        num_blocks=model_config.get("num_blocks", 4),
        num_objects=model_config.get("num_objects", 5),
        image_size=dataset_config["image_size"],
        prompt_threshold=model_config.get("prompt_threshold", 0.005),
        class_chunk_size=model_config.get("class_chunk_size", 8),
        device=device,
        tune_clip_attention=model_config.get("tune_clip_attention", True),
    ).to(device)
    load_model_checkpoint(model, eval_config["checkpoint"], device)
    model.eval()
    text_tokens = clip.tokenize([f"a photo of a {name}" for name in class_names]).to(device)
    evaluator = Evaluator(len(class_names))

    with torch.inference_mode():
        for images, masks in tqdm(loader, desc=f"Evaluating {dataset_name}"):
            predictions = model(images.to(device, non_blocking=True), text_tokens).argmax(1)
            evaluator.add_batch(masks.numpy(), predictions.cpu().numpy())
    result = evaluator.mean_iou()
    print(f"{dataset_name} mIoU: {result:.4f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    evaluate(parser.parse_args().config)
