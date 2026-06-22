import torch
import torch.nn as nn
import torch.nn.functional as F


class _UpsampleBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


class MaskDecoder(nn.Module):
    """Shared U-Net-style decoder with CLIP intermediate features as skip connections."""

    def __init__(self, embed_dim: int, hidden: int = 64, class_chunk_size: int = 32) -> None:
        super().__init__()
        self.class_chunk_size = class_chunk_size
        self.correlation_embed = nn.Conv2d(1, hidden, 3, padding=1)
        self.skip_projections = nn.ModuleList([nn.Conv2d(embed_dim, hidden, 1) for _ in range(3)])
        self.up_blocks = nn.ModuleList([_UpsampleBlock(hidden) for _ in range(4)])
        self.output = nn.Conv2d(hidden, 1, 3, padding=1)

    def forward(self, correlation, skip_features, target_size):
        batch, classes, height, width = correlation.shape
        projected_skips = [projection(feature) for projection, feature in zip(self.skip_projections, skip_features)]
        outputs = []
        for start in range(0, classes, self.class_chunk_size):
            end = min(start + self.class_chunk_size, classes)
            chunk = end - start
            x = self.correlation_embed(
                correlation[:, start:end].reshape(batch * chunk, 1, height, width)
            )
            for index, block in enumerate(self.up_blocks):
                if index < len(projected_skips):
                    skip = projected_skips[-1 - index]
                    skip = skip[:, None].expand(-1, chunk, -1, -1, -1).reshape(
                        batch * chunk, *skip.shape[1:]
                    )
                    skip = F.interpolate(skip, x.shape[-2:], mode="bilinear", align_corners=False)
                    x = x + skip
                x = block(x)
            logits = self.output(x).reshape(batch, chunk, *x.shape[-2:])
            outputs.append(F.interpolate(logits, target_size, mode="bilinear", align_corners=False))
        return torch.cat(outputs, dim=1)
