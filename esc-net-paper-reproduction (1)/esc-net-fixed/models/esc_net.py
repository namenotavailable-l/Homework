from pathlib import Path

import torch
import torch.nn as nn

from .clip_wrapper import RealCLIPWrapper
from .decoder import MaskDecoder
from .ppg import PseudoPromptGenerator
from .sam_block import SAMGuidedBlock
from .vlf_block import VLFBlock


class ESCBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        feature_size,
        input_size,
        num_objects=5,
        prompt_threshold=0.005,
        class_chunk_size=16,
    ) -> None:
        super().__init__()
        self.ppg = PseudoPromptGenerator(num_objects, prompt_threshold)
        self.sam = SAMGuidedBlock(embed_dim, feature_size, input_size, class_chunk_size)
        self.vlf = VLFBlock(embed_dim)

    def forward(self, correlation, visual, language):
        points, masks = self.ppg(correlation)
        visual = self.sam(visual, points, masks)
        correlation = self.vlf(correlation, visual, language)
        return correlation, visual


class ESCNet(nn.Module):
    """ESC-Net implementation following Figures 2-4 and Equations 1-2 of the paper."""

    def __init__(
        self,
        model_name="ViT-B/16",
        num_blocks=4,
        num_objects=5,
        image_size=336,
        prompt_threshold=0.005,
        class_chunk_size=16,
        tune_clip_attention=True,
        sam_checkpoint=None,
        device="cuda",
        **_compatibility,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.clip = RealCLIPWrapper(model_name, device=device, tune_attention=tune_clip_attention)
        feature_side = self.image_size // self.clip.patch_size
        if feature_side * self.clip.patch_size != self.image_size:
            raise ValueError("image_size 必须能被 CLIP patch size 整除")
        feature_size = (feature_side, feature_side)
        self.esc_blocks = nn.ModuleList(
            [
                ESCBlock(
                    self.clip.embed_dim,
                    feature_size,
                    (self.image_size, self.image_size),
                    num_objects,
                    prompt_threshold,
                    class_chunk_size,
                )
                for _ in range(num_blocks)
            ]
        )
        self.decoder = MaskDecoder(self.clip.embed_dim, class_chunk_size=class_chunk_size)
        if sam_checkpoint:
            self.load_sam_weights(sam_checkpoint)

    def load_sam_weights(self, checkpoint: str) -> None:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"SAM checkpoint 不存在：{path}")
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        for index, block in enumerate(self.esc_blocks):
            block.sam.load_pretrained(state_dict, index % 2)

    def forward(self, images, text_tokens):
        if tuple(images.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"ESC-Net 初始化为 {self.image_size}x{self.image_size}，输入为 {tuple(images.shape[-2:])}"
            )
        visual, language, skip_features = self.clip(images, text_tokens)
        correlation = torch.einsum("bnc,bchw->bnhw", language, visual)
        for block in self.esc_blocks:
            correlation, visual = block(correlation, visual, language)
        return self.decoder(correlation, skip_features, images.shape[-2:])
