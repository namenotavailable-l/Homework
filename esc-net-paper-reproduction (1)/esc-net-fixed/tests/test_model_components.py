import torch

from models.decoder import MaskDecoder
from models.ppg import PseudoPromptGenerator
from models.vlf_block import VLFBlock


def test_dynamic_class_shapes():
    batch, classes, channels, height, width = 2, 7, 32, 6, 8
    correlation = torch.randn(batch, classes, height, width)
    visual = torch.randn(batch, channels, height, width)
    text = torch.randn(batch, classes, channels)
    points, masks = PseudoPromptGenerator(5)(correlation)
    assert points.shape == (batch, classes, 5, 2)
    assert masks.shape == (batch, classes, 5, height, width)
    refined = VLFBlock(channels)(correlation, visual, text)
    output = MaskDecoder(channels)(refined, [visual, visual, visual], (24, 32))
    assert output.shape == (batch, classes, 24, 32)
