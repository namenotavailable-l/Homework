import torch
import torch.nn as nn


class PseudoPromptGenerator(nn.Module):
    """Paper-faithful spatial softmax, threshold and batched coordinate k-means PPG."""

    def __init__(self, num_objects: int = 5, threshold: float = 0.005, iterations: int = 5) -> None:
        super().__init__()
        if num_objects < 1:
            raise ValueError("num_objects 必须大于 0")
        self.num_objects = num_objects
        self.threshold = threshold
        self.iterations = iterations

    def forward(self, correlation: torch.Tensor):
        batch, classes, height, width = correlation.shape
        groups, pixels = batch * classes, height * width
        probability = correlation.reshape(groups, pixels).softmax(dim=-1)

        # Guarantee at least K candidates even when alpha is too restrictive.
        active = probability >= self.threshold
        top_indices = probability.topk(min(self.num_objects, pixels), dim=-1).indices
        active.scatter_(1, top_indices, True)

        yy, xx = torch.meshgrid(
            torch.arange(height, device=correlation.device, dtype=correlation.dtype),
            torch.arange(width, device=correlation.device, dtype=correlation.dtype),
            indexing="ij",
        )
        coordinates = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        centers = coordinates[top_indices]
        if centers.shape[1] < self.num_objects:
            centers = torch.cat(
                (centers, centers[:, -1:].expand(-1, self.num_objects - centers.shape[1], -1)), dim=1
            )

        weights = probability * active.to(probability.dtype)
        assignments = None
        for _ in range(self.iterations):
            distance = (coordinates[None, :, None, :] - centers[:, None, :, :]).square().sum(-1)
            assignments = distance.argmin(dim=-1)
            one_hot = torch.nn.functional.one_hot(assignments, self.num_objects).to(probability.dtype)
            weighted = one_hot * weights.unsqueeze(-1)
            denominator = weighted.sum(dim=1).clamp_min(1e-8)
            updated = torch.einsum("gpk,pd->gkd", weighted, coordinates) / denominator.unsqueeze(-1)
            nonempty = denominator > 1e-7
            centers = torch.where(nonempty.unsqueeze(-1), updated, centers)

        one_hot = torch.nn.functional.one_hot(assignments, self.num_objects).to(probability.dtype)
        clustered = one_hot * weights.unsqueeze(-1)
        clustered = clustered.permute(0, 2, 1)
        point_indices = clustered.argmax(dim=-1)
        point_x = point_indices.remainder(width).to(correlation.dtype)
        point_y = torch.div(point_indices, width, rounding_mode="floor").to(correlation.dtype)
        points = torch.stack((point_x, point_y), dim=-1)
        masks = clustered.reshape(groups, self.num_objects, height, width)
        return (
            points.reshape(batch, classes, self.num_objects, 2),
            masks.reshape(batch, classes, self.num_objects, height, width),
        )
