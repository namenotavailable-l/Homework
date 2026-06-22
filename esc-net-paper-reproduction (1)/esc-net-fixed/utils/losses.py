import torch.nn as nn


class SegmentationLoss(nn.Module):
    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, predictions, targets):
        return self.criterion(predictions, targets)
