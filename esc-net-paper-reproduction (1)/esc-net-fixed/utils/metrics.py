import numpy as np


class Evaluator:
    def __init__(self, num_class: int, ignore_index: int = 255) -> None:
        if num_class < 1:
            raise ValueError("num_class 必须大于 0")
        self.num_class = num_class
        self.ignore_index = ignore_index
        self.reset()

    def add_batch(self, targets, predictions) -> None:
        targets = np.asarray(targets)
        predictions = np.asarray(predictions)
        if targets.shape != predictions.shape:
            raise ValueError(f"标签和预测形状不同：{targets.shape} / {predictions.shape}")
        valid = (
            (targets != self.ignore_index)
            & (targets >= 0)
            & (targets < self.num_class)
            & (predictions >= 0)
            & (predictions < self.num_class)
        )
        encoded = self.num_class * targets[valid].astype(np.int64) + predictions[valid].astype(np.int64)
        self.confusion_matrix += np.bincount(
            encoded, minlength=self.num_class**2
        ).reshape(self.num_class, self.num_class)

    def mean_iou(self) -> float:
        intersection = np.diag(self.confusion_matrix)
        union = self.confusion_matrix.sum(1) + self.confusion_matrix.sum(0) - intersection
        present = union > 0
        return float(np.mean(intersection[present] / union[present])) if np.any(present) else float("nan")

    def Mean_Intersection_over_Union(self) -> float:
        return self.mean_iou()

    def reset(self) -> None:
        self.confusion_matrix = np.zeros((self.num_class, self.num_class), dtype=np.int64)
