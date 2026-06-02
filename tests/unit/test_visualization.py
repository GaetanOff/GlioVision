"""
Unit tests for visualization / postprocessing utilities.

Spec reference: SDD §8.1 FP/FN Overlay
"""

import numpy as np
import pytest

from src.visualization.postprocess import (
    build_overlay,
    extract_slice,
    generate_all_views,
)


@pytest.fixture
def sample_volume():
    rng = np.random.default_rng(0)
    return rng.random((30, 32, 34)).astype(np.float32)


@pytest.fixture
def binary_masks():
    rng = np.random.default_rng(1)
    pred = (rng.random((30, 32, 34)) > 0.7).astype(np.uint8)
    gt = (rng.random((30, 32, 34)) > 0.7).astype(np.uint8)
    return pred, gt


class TestExtractSlice:
    def test_axial(self, sample_volume):
        slc = extract_slice(sample_volume, axis=0, index=10)
        assert slc.shape == (32, 34)

    def test_coronal(self, sample_volume):
        slc = extract_slice(sample_volume, axis=1, index=15)
        assert slc.shape == (30, 34)

    def test_sagittal(self, sample_volume):
        slc = extract_slice(sample_volume, axis=2, index=20)
        assert slc.shape == (30, 32)


class TestBuildOverlay:
    def test_output_shape(self, sample_volume):
        slc = extract_slice(sample_volume, axis=0, index=10)
        pred = np.ones((32, 34), dtype=bool)
        gt = np.ones((32, 34), dtype=bool)
        overlay = build_overlay(slc, pred, gt)
        assert overlay.shape == (32, 34, 3)
        assert overlay.dtype == np.uint8

    def test_values_in_range(self, sample_volume):
        slc = extract_slice(sample_volume, axis=0, index=10)
        pred = np.ones((32, 34), dtype=bool)
        gt = np.zeros((32, 34), dtype=bool)  # all FP
        overlay = build_overlay(slc, pred, gt)
        assert overlay.min() >= 0
        assert overlay.max() <= 255

    def test_ground_truth_unchanged(self, sample_volume):
        """Ground-truth mask must not be mutated by the overlay function."""
        slc = extract_slice(sample_volume, axis=0, index=10)
        gt = np.array([[True, False], [True, True]], dtype=bool)
        gt_copy = gt.copy()
        mri_slc = np.zeros((2, 2), dtype=np.float32)
        build_overlay(mri_slc, gt, gt_copy)
        assert np.array_equal(gt, gt_copy), "Ground-truth mask was mutated by build_overlay"


class TestGenerateAllViews:
    def test_returns_three_orientations(self, sample_volume, binary_masks):
        pred, gt = binary_masks
        views = generate_all_views(sample_volume, pred, gt)
        assert set(views.keys()) == {"axial", "coronal", "sagittal"}

    def test_all_views_are_rgb(self, sample_volume, binary_masks):
        pred, gt = binary_masks
        views = generate_all_views(sample_volume, pred, gt)
        for name, img in views.items():
            assert img.ndim == 3 and img.shape[2] == 3, f"{name} view is not RGB"
