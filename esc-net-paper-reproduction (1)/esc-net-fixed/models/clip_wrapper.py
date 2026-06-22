import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import clip
except ImportError as exc:  # pragma: no cover
    raise ImportError("缺少 OpenAI CLIP，请先运行 bash scripts/setup.sh") from exc


class RealCLIPWrapper(nn.Module):
    """Resolution-safe OpenAI CLIP ViT with optional attention-only fine-tuning."""

    def __init__(self, model_name="ViT-B/16", device="cuda", tune_attention: bool = True) -> None:
        super().__init__()
        self.model, _ = clip.load(model_name, device=device, jit=False)
        visual = self.model.visual
        if not hasattr(visual, "transformer"):
            raise ValueError("ESC-Net 仅支持 CLIP ViT 视觉编码器")
        self.embed_dim = visual.output_dim
        self.patch_size = visual.conv1.kernel_size[0]
        self.model.requires_grad_(False)
        if tune_attention:
            for module_name, parameter in self.model.named_parameters():
                if ".attn." in module_name:
                    parameter.requires_grad = True

    @staticmethod
    def _interpolate_position_embedding(position, height, width):
        class_position, patch_position = position[:1], position[1:]
        source = int(math.sqrt(patch_position.shape[0]))
        if source * source != patch_position.shape[0]:
            raise ValueError("CLIP 位置编码不是方形 patch 网格")
        if (source, source) == (height, width):
            return position
        patch_position = patch_position.reshape(1, source, source, -1).permute(0, 3, 1, 2)
        patch_position = F.interpolate(
            patch_position.float(), (height, width), mode="bicubic", align_corners=False
        ).to(position.dtype)
        patch_position = patch_position.permute(0, 2, 3, 1).reshape(height * width, -1)
        return torch.cat((class_position, patch_position), dim=0)

    def _encode_visual(self, images):
        visual = self.model.visual
        dtype = visual.conv1.weight.dtype
        x = visual.conv1(images.to(dtype))
        batch, _, height, width = x.shape
        x = x.flatten(2).permute(0, 2, 1)
        class_token = visual.class_embedding.to(dtype).reshape(1, 1, -1).expand(batch, -1, -1)
        x = torch.cat((class_token, x), dim=1)
        position = self._interpolate_position_embedding(
            visual.positional_embedding.to(dtype), height, width
        )
        x = visual.ln_pre(x + position[None]).permute(1, 0, 2)

        blocks = visual.transformer.resblocks
        capture = sorted(set((len(blocks) // 4 - 1, len(blocks) // 2 - 1, 3 * len(blocks) // 4 - 1)))
        intermediate = []
        for index, block in enumerate(blocks):
            x = block(x)
            if index in capture:
                intermediate.append(x)
        x = x.permute(1, 0, 2)

        def dense(tokens):
            tokens = visual.ln_post(tokens[:, 1:])
            if visual.proj is not None:
                tokens = tokens @ visual.proj
            features = tokens.permute(0, 2, 1).reshape(batch, -1, height, width).float()
            return F.normalize(features, dim=1, eps=1e-6)

        final = dense(x)
        skips = [dense(tokens.permute(1, 0, 2)) for tokens in intermediate]
        return final, skips

    def forward(self, images, text_tokens):
        batch = images.shape[0]
        if text_tokens.ndim == 2:
            text_tokens = text_tokens[None].expand(batch, -1, -1)
        if text_tokens.ndim != 3 or text_tokens.shape[0] != batch:
            raise ValueError("text_tokens 应为 [Nc, 77] 或 [B, Nc, 77]")
        classes = text_tokens.shape[1]
        text = self.model.encode_text(text_tokens.reshape(batch * classes, -1))
        text = F.normalize(text.reshape(batch, classes, -1).float(), dim=-1, eps=1e-6)
        visual, skips = self._encode_visual(images)
        return visual, text, skips
