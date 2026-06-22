import argparse

import clip
import torch

from models.esc_net import ESCNet
from models.sam_block import download_sam_checkpoint


def main(blocks: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = download_sam_checkpoint("checkpoints/sam_vit_b_01ec64.pth")
    model = ESCNet(
        model_name="ViT-B/16",
        num_blocks=blocks,
        num_objects=5,
        image_size=336,
        class_chunk_size=2,
        sam_checkpoint=checkpoint,
        device=device,
    ).to(device)
    model.eval()
    image = torch.randn(1, 3, 336, 336, device=device)
    tokens = clip.tokenize(["a photo of a person", "a photo of a bicycle", "a photo of a road"]).to(device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        output = model(image, tokens)
    expected = (1, 3, 336, 336)
    if tuple(output.shape) != expected or not torch.isfinite(output).all():
        raise RuntimeError(f"Smoke test failed: shape={tuple(output.shape)}, finite={torch.isfinite(output).all()}")
    print(f"ESC-Net smoke test passed on {device}: output={tuple(output.shape)}, blocks={blocks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=1)
    main(parser.parse_args().blocks)
