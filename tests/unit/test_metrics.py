"""
Unit tests for GlioVision metric computations.

Spec reference: SDD §7 Evaluation & Medical Metrics
"""

import numpy as np
import pytest

from src.evaluation.evaluate import _sensitivity_specificity
from src.visualization.postprocess import dice_2d


class TestDice2D:
    def test_perfect_overlap(self):
        mask = np.ones((10, 10), dtype=bool)
        assert dice_2d(mask, mask) == pytest.approx(1.0)

    def test_no_overlap(self):
        pred = np.zeros((10, 10), dtype=bool)
        gt = np.ones((10, 10), dtype=bool)
        assert dice_2d(pred, gt) == pytest.approx(0.0)

    def test_empty_both(self):
        pred = np.zeros((10, 10), dtype=bool)
        gt = np.zeros((10, 10), dtype=bool)
        assert dice_2d(pred, gt) == pytest.approx(1.0)

    def test_partial_overlap(self):
        pred = np.zeros((10, 10), dtype=bool)
        gt = np.zeros((10, 10), dtype=bool)
        pred[:5, :] = True
        gt[5:, :] = True
        # |intersection| = 0, |A| + |B| = 100
        assert dice_2d(pred, gt) == pytest.approx(0.0)

    def test_half_overlap(self):
        pred = np.zeros((4, 4), dtype=bool)
        gt = np.zeros((4, 4), dtype=bool)
        pred[:2, :] = True  # 8 positive voxels
        gt[:, :2] = True    # 8 positive voxels, 4 overlapping
        # Dice = 2*4 / (8+8) = 0.5
        assert dice_2d(pred, gt) == pytest.approx(0.5)


class TestSensitivitySpecificity:
    def test_perfect_prediction(self):
        import torch
        pred = torch.ones(10, 10)
        gt = torch.ones(10, 10)
        sens, spec = _sensitivity_specificity(pred, gt)
        assert sens == pytest.approx(1.0)

    def test_all_negative(self):
        import torch
        pred = torch.zeros(10, 10)
        gt = torch.zeros(10, 10)
        sens, spec = _sensitivity_specificity(pred, gt)
        # No positive ground truth → sensitivity defaults to 1.0
        assert sens == pytest.approx(1.0)
        assert spec == pytest.approx(1.0)

    def test_all_false_positive(self):
        import torch
        pred = torch.ones(10, 10)
        gt = torch.zeros(10, 10)
        sens, spec = _sensitivity_specificity(pred, gt)
        assert spec == pytest.approx(0.0)

    def test_all_false_negative(self):
        import torch
        pred = torch.zeros(10, 10)
        gt = torch.ones(10, 10)
        sens, spec = _sensitivity_specificity(pred, gt)
        assert sens == pytest.approx(0.0)
