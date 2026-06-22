import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowTransformerBlock(nn.Module):
    """Unshifted Swin-style window attention used for vision guidance."""

    def __init__(self, dim: int, heads: int = 8, window_size: int = 7) -> None:
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        batch, height, width, channels = x.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = height + pad_h, width + pad_w
        windows = x.reshape(
            batch, padded_h // window, window, padded_w // window, window, channels
        ).permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, channels)
        normalized = self.norm1(windows)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        windows = windows + attended
        windows = windows + self.ffn(self.norm2(windows))
        x = windows.reshape(
            batch, padded_h // window, padded_w // window, window, window, channels
        ).permute(0, 1, 3, 2, 4, 5).reshape(batch, padded_h, padded_w, channels)
        return x[:, :height, :width]


class LinearCrossAttention(nn.Module):
    """Order-agnostic multi-head linear attention over the candidate classes."""

    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim 必须能被 heads 整除")
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def _heads(self, x):
        return x.reshape(*x.shape[:-1], self.heads, self.head_dim)

    def forward(self, query, key_value):
        query = F.elu(self._heads(self.q_proj(query))) + 1.0
        key = F.elu(self._heads(self.k_proj(key_value))) + 1.0
        value = self._heads(self.v_proj(key_value))
        key_sum = key.sum(dim=1)
        kv = torch.einsum("bnhd,bnhe->bhde", key, value)
        denominator = torch.einsum("bnhd,bhd->bnh", query, key_sum).clamp_min(1e-6)
        output = torch.einsum("bnhd,bhde->bnhe", query, kv) / denominator[..., None]
        return self.out_proj(output.reshape(*output.shape[:2], -1))


class VLFBlock(nn.Module):
    """Figure 4: windowed vision attention followed by linear language attention."""

    def __init__(self, embed_dim: int, heads: int = 8, window_size: int = 7) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.correlation_embed = nn.Conv2d(1, embed_dim, 1)
        self.vision_projection = nn.Linear(2 * embed_dim, embed_dim)
        self.vision_transformer = WindowTransformerBlock(embed_dim, heads, window_size)
        self.language_norm1 = nn.LayerNorm(embed_dim)
        self.language_attention = LinearCrossAttention(embed_dim, heads)
        self.language_norm2 = nn.LayerNorm(embed_dim)
        self.language_ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim), nn.GELU(), nn.Linear(4 * embed_dim, embed_dim)
        )
        self.output_projection = nn.Linear(embed_dim, 1)

    def forward(self, correlation, visual_features, text_features):
        batch, classes, height, width = correlation.shape
        embedded = self.correlation_embed(
            correlation.reshape(batch * classes, 1, height, width)
        ).permute(0, 2, 3, 1)
        visual = visual_features.permute(0, 2, 3, 1)[:, None].expand(
            -1, classes, -1, -1, -1
        ).reshape(batch * classes, height, width, self.embed_dim)
        vision_tokens = self.vision_projection(torch.cat((embedded, visual), dim=-1))
        vision_tokens = self.vision_transformer(vision_tokens)

        # Each image location is a sequence over the unordered class set.
        vision_tokens = vision_tokens.reshape(batch, classes, height, width, self.embed_dim)
        vision_tokens = vision_tokens.permute(0, 2, 3, 1, 4).reshape(
            batch * height * width, classes, self.embed_dim
        )
        language = text_features[:, None, None].expand(
            -1, height, width, -1, -1
        ).reshape(batch * height * width, classes, self.embed_dim)
        normalized = self.language_norm1(vision_tokens)
        vision_tokens = vision_tokens + self.language_attention(normalized, language)
        vision_tokens = vision_tokens + self.language_ffn(self.language_norm2(vision_tokens))
        logits = self.output_projection(vision_tokens)
        return logits.reshape(batch, height, width, classes).permute(0, 3, 1, 2)
