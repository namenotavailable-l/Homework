from pathlib import Path
from urllib.request import urlretrieve

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from segment_anything.modeling.prompt_encoder import PromptEncoder
    from segment_anything.modeling.transformer import TwoWayAttentionBlock
except ImportError as exc:  # pragma: no cover
    raise ImportError("缺少 segment-anything，请先运行 bash scripts/setup.sh") from exc


SAM_VIT_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"


def download_sam_checkpoint(path: str = "checkpoints/sam_vit_b_01ec64.pth") -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f"Downloading SAM ViT-B checkpoint to {destination} ...")
        urlretrieve(SAM_VIT_B_URL, destination)
    return str(destination)


class SAMGuidedBlock(nn.Module):
    """SAM PromptEncoder + one pretrained TwoWayAttentionBlock, evaluated per class."""

    def __init__(
        self,
        clip_dim: int,
        feature_size: tuple[int, int],
        input_size: tuple[int, int],
        class_chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.feature_size = feature_size
        self.input_size = input_size
        self.class_chunk_size = class_chunk_size
        self.prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=feature_size,
            input_image_size=input_size,
            mask_in_chans=16,
        )
        self.sam_block = TwoWayAttentionBlock(
            embedding_dim=256,
            num_heads=8,
            mlp_dim=2048,
            activation=nn.ReLU,
            attention_downsample_rate=2,
            skip_first_layer_pe=False,
        )
        self.proj_in = nn.Conv2d(clip_dim, 256, 1)
        self.proj_out = nn.Conv2d(256, clip_dim, 1)

    def forward(self, visual, points, masks):
        batch, _, height, width = visual.shape
        classes, objects = points.shape[1:3]
        if (height, width) != self.feature_size:
            raise ValueError(f"SAM block 期望特征尺寸 {self.feature_size}，实际为 {(height, width)}")
        base = self.proj_in(visual)
        dense_pe = self.prompt_encoder.get_dense_pe()
        output_sum = torch.zeros_like(base)

        for start in range(0, classes, self.class_chunk_size):
            end = min(start + self.class_chunk_size, classes)
            chunk = end - start
            point_chunk = points[:, start:end].reshape(batch * chunk, objects, 2).clone()
            point_chunk[..., 0] = (point_chunk[..., 0] + 0.5) * self.input_size[1] / width
            point_chunk[..., 1] = (point_chunk[..., 1] + 0.5) * self.input_size[0] / height
            labels = torch.ones(
                batch * chunk, objects, dtype=torch.int64, device=visual.device
            )
            # SAM accepts one mask prompt; combine the K clustered probability masks.
            mask_chunk = masks[:, start:end].amax(dim=2).reshape(batch * chunk, 1, height, width)
            mask_chunk = F.interpolate(mask_chunk, size=(4 * height, 4 * width), mode="bilinear", align_corners=False)
            sparse, dense = self.prompt_encoder(
                points=(point_chunk, labels), boxes=None, masks=mask_chunk
            )
            image = base[:, None].expand(-1, chunk, -1, -1, -1).reshape(
                batch * chunk, 256, height, width
            )
            keys = (image + dense).flatten(2).permute(0, 2, 1)
            key_pe = dense_pe.expand(batch * chunk, -1, -1, -1).flatten(2).permute(0, 2, 1)
            _, refined = self.sam_block(
                queries=sparse,
                keys=keys,
                query_pe=torch.zeros_like(sparse),
                key_pe=key_pe,
            )
            refined = refined.permute(0, 2, 1).reshape(batch, chunk, 256, height, width)
            output_sum = output_sum + refined.sum(dim=1)

        # Equation (2) concatenates class outputs then applies 1x1 Conv. Mean aggregation
        # is the dynamic-vocabulary equivalent because Nc changes between benchmarks.
        return visual + self.proj_out(output_sum / classes)

    def load_pretrained(self, state_dict: dict, layer_index: int) -> None:
        prompt_prefix = "prompt_encoder."
        prompt_state = {
            key[len(prompt_prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prompt_prefix)
        }
        self.prompt_encoder.load_state_dict(prompt_state, strict=True)
        layer_prefix = f"mask_decoder.transformer.layers.{layer_index}."
        layer_state = {
            key[len(layer_prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(layer_prefix)
        }
        self.sam_block.load_state_dict(layer_state, strict=True)
