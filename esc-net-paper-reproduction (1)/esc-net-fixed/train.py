import argparse
import math
from pathlib import Path

import clip
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.coco_stuff import COCOStuffDataset
from datasets.transforms import SegmentationTransform
from models.esc_net import ESCNet
from utils.config import load_class_names, load_config, load_label_map, seed_everything
from utils.logger import MetricTracker, TXTLogger
from utils.losses import SegmentationLoss
from utils.metrics import Evaluator


@torch.inference_mode()
def validate(model, loader, text_tokens, device, num_classes: int) -> float:
    model.eval()
    evaluator = Evaluator(num_classes)
    for images, masks in tqdm(loader, desc="Validation", leave=False):
        predictions = model(images.to(device, non_blocking=True), text_tokens).argmax(1)
        evaluator.add_batch(masks.numpy(), predictions.cpu().numpy())
    return evaluator.mean_iou()


def train(config_path: str) -> None:
    config = load_config(config_path)
    seed_everything(int(config.get("seed", 42)))
    dataset_config, train_config = config["dataset"], config["train"]
    class_names = load_class_names(dataset_config["class_names_file"])
    label_map = load_label_map(dataset_config.get("label_map_file"))
    num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(train_config["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = COCOStuffDataset(
        dataset_config["root_dir"],
        dataset_config.get("train_split", "train"),
        SegmentationTransform(True, dataset_config["image_size"]),
        label_map,
        num_classes,
    )
    val_dataset = COCOStuffDataset(
        dataset_config["root_dir"],
        dataset_config.get("val_split", "val"),
        SegmentationTransform(False, dataset_config["image_size"]),
        label_map,
        num_classes,
    )
    loader_args = {
        "num_workers": train_config.get("num_workers", 4),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_dataset, batch_size=train_config["batch_size"], shuffle=True, **loader_args
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_config.get("val_batch_size", 1), shuffle=False, **loader_args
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
        sam_checkpoint=model_config.get("sam_checkpoint"),
    ).to(device)
    pretrained, base = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("clip.") or ".sam.sam_block." in name or ".sam.prompt_encoder." in name:
            pretrained.append(parameter)
        else:
            base.append(parameter)
    groups = [{"params": base, "lr": float(train_config["lr_base"])}]
    if pretrained:
        groups.append({"params": pretrained, "lr": float(train_config["lr_pretrained"])})
    optimizer = optim.AdamW(groups, weight_decay=float(train_config.get("weight_decay", 0.01)))
    criterion = SegmentationLoss()
    text_tokens = clip.tokenize([f"a photo of a {name}" for name in class_names]).to(device)
    tracker = MetricTracker(str(save_dir))
    amp_enabled = bool(train_config.get("amp", True) and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    start_epoch = 1
    if train_config.get("resume"):
        resume_path = Path(train_config["resume"])
        if not resume_path.is_file():
            raise FileNotFoundError(f"恢复训练 checkpoint 不存在：{resume_path}")
        resume = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        start_epoch = int(resume["epoch"]) + 1

    with TXTLogger(str(save_dir)):
        print(f"设备: {device}；训练样本: {len(train_dataset)}；验证样本: {len(val_dataset)}")
        for epoch in range(start_epoch, int(train_config["epochs"]) + 1):
            model.train()
            loss_sum = 0.0
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{train_config['epochs']}")
            for images, masks in progress:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    loss = criterion(model(images, text_tokens), masks)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"检测到非有限损失：{loss.item()}")
                scaler.scale(loss).backward()
                if train_config.get("grad_clip_norm"):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_config["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()
                progress.set_postfix(loss=f"{loss.item():.4f}")

            average_loss = loss_sum / len(train_loader)
            val_miou = validate(model, val_loader, text_tokens, device, num_classes)
            if math.isnan(val_miou):
                raise RuntimeError("验证集中没有有效像素，请检查标签映射")
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "val_miou": val_miou,
                "class_names": class_names,
                "config": config,
            }
            tracker.log_epoch(epoch, average_loss, val_miou)
            tracker.check_and_save_best(checkpoint, val_miou, epoch)
            torch.save(checkpoint, save_dir / "last_model.pth")
            print(f"Epoch {epoch}: loss={average_loss:.4f}, val mIoU={val_miou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    train(parser.parse_args().config)
