import numpy as np

from utils.metrics import Evaluator


def test_mean_iou_and_ignore_index():
    evaluator = Evaluator(2)
    targets = np.array([[0, 1, 255]])
    predictions = np.array([[0, 0, 1]])
    evaluator.add_batch(targets, predictions)
    assert evaluator.mean_iou() == 0.25


def test_empty_evaluator_is_nan():
    evaluator = Evaluator(2)
    assert np.isnan(evaluator.mean_iou())
