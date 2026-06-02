"""
Unit tests for model construction and output shape contract.

Spec reference: SDD §5 Model Design, §13.1 Key Test Cases
"""

import pytest
import torch

from src.models.model import build_model, stack_image_channels

BASE_CFG = {
    "model": {"name": "unet3d", "in_channels": 4, "out_channels": 4},
}


@pytest.fixture
def small_batch():
    """Minimal 4-channel batch (B=1, 4 modalities, 32³ patch)."""
    D = 32
    return {
        "flair": torch.randn(1, 1, D, D, D),
        "t1":    torch.randn(1, 1, D, D, D),
        "t1ce":  torch.randn(1, 1, D, D, D),
        "t2":    torch.randn(1, 1, D, D, D),
    }


class TestModelShapeContract:
    @pytest.mark.parametrize("model_name", ["unet3d", "segresnet"])
    def test_output_shape(self, small_batch, model_name):
        cfg = {**BASE_CFG, "model": {**BASE_CFG["model"], "name": model_name}}
        model = build_model(cfg)
        model.eval()

        inputs = stack_image_channels(small_batch)  # (1, 4, 32, 32, 32)
        with torch.no_grad():
            output = model(inputs)

        assert output.shape == (1, 4, 32, 32, 32), (
            f"{model_name} output shape {output.shape} does not match expected (1, 4, 32, 32, 32)"
        )

    def test_invalid_model_name_raises(self):
        cfg = {**BASE_CFG, "model": {**BASE_CFG["model"], "name": "invalid_model"}}
        with pytest.raises(ValueError, match="Unknown model"):
            build_model(cfg)

    def test_stack_channels(self, small_batch):
        stacked = stack_image_channels(small_batch)
        assert stacked.shape == (1, 4, 32, 32, 32)


class TestModelOutput:
    def test_logits_not_all_zero(self, small_batch):
        model = build_model(BASE_CFG)
        model.eval()
        inputs = stack_image_channels(small_batch)
        with torch.no_grad():
            out = model(inputs)
        assert not torch.all(out == 0), "Model outputs all-zero logits — weight initialization issue"
