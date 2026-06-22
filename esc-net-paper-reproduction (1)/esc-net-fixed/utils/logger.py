import json
import os
import sys
from pathlib import Path

import torch


class TXTLogger:
    def __init__(self, save_dir: str, filename: str = "train_output.log") -> None:
        self.terminal = sys.stdout
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        self.log_path = Path(save_dir) / filename
        self.log = self.log_path.open("a", encoding="utf-8")
        sys.stdout = self

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log.write(message)

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()

    def close(self) -> None:
        if not self.log.closed:
            sys.stdout = self.terminal
            self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class MetricTracker:
    def __init__(self, save_dir: str) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.save_dir / "metrics_history.json"
        if self.history_path.exists():
            self.history = json.loads(self.history_path.read_text(encoding="utf-8"))
        else:
            self.history = {"epoch": [], "train_loss": [], "val_miou": []}
        values = [value for value in self.history["val_miou"] if value is not None]
        self.best_miou = max(values, default=float("-inf"))

    def log_epoch(self, epoch: int, train_loss: float, val_miou: float) -> None:
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(float(train_loss))
        self.history["val_miou"].append(float(val_miou))
        temporary = self.history_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        os.replace(temporary, self.history_path)

    def check_and_save_best(self, checkpoint: dict, current_miou: float, epoch: int) -> bool:
        if current_miou <= self.best_miou:
            return False
        self.best_miou = current_miou
        torch.save(checkpoint, self.save_dir / "best_model.pth")
        print(f"Epoch {epoch}: val mIoU={current_miou:.4f}，已更新 best_model.pth")
        return True
