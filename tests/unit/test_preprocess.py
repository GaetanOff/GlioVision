"""
Unit tests for preprocessing and data pipeline contracts.

Spec reference: SDD §4.5 Ground-Truth Integrity Contract
"""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.preprocess import DataIntegrityError, _discover_subjects, _make_split


def _create_fake_subject(root: Path, sid: str) -> None:
    subject_dir = root / sid
    subject_dir.mkdir(parents=True)
    for modality in ("flair", "t1", "t1ce", "t2", "seg"):
        (subject_dir / f"{sid}_{modality}.nii.gz").touch()


class TestDiscoverSubjects:
    def test_discovers_valid_subjects(self, tmp_path):
        _create_fake_subject(tmp_path, "BraTS2021_00001")
        _create_fake_subject(tmp_path, "BraTS2021_00002")
        subjects = _discover_subjects(tmp_path)
        assert len(subjects) == 2

    def test_raises_on_missing_modality(self, tmp_path):
        sid = "BraTS2021_00001"
        subject_dir = tmp_path / sid
        subject_dir.mkdir()
        # Create all files except t2
        for modality in ("flair", "t1", "t1ce", "seg"):
            (subject_dir / f"{sid}_{modality}.nii.gz").touch()
        with pytest.raises(DataIntegrityError, match="t2"):
            _discover_subjects(tmp_path)

    def test_raises_on_missing_seg(self, tmp_path):
        sid = "BraTS2021_00001"
        subject_dir = tmp_path / sid
        subject_dir.mkdir()
        for modality in ("flair", "t1", "t1ce", "t2"):
            (subject_dir / f"{sid}_{modality}.nii.gz").touch()
        with pytest.raises(DataIntegrityError, match="seg"):
            _discover_subjects(tmp_path)


class TestMakeSplit:
    def test_split_sizes_sum_to_total(self, tmp_path):
        for i in range(10):
            _create_fake_subject(tmp_path, f"BraTS2021_{i:05d}")
        subjects = _discover_subjects(tmp_path)
        splits = _make_split(subjects, train_ratio=0.8, val_ratio=0.1, seed=42)
        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total == len(subjects)

    def test_reproducibility(self, tmp_path):
        for i in range(20):
            _create_fake_subject(tmp_path, f"BraTS2021_{i:05d}")
        subjects = _discover_subjects(tmp_path)
        split1 = _make_split(subjects, 0.8, 0.1, seed=42)
        split2 = _make_split(subjects, 0.8, 0.1, seed=42)
        assert (
            [s["subject_id"] for s in split1["train"]]
            == [s["subject_id"] for s in split2["train"]]
        )

    def test_different_seeds_produce_different_splits(self, tmp_path):
        for i in range(20):
            _create_fake_subject(tmp_path, f"BraTS2021_{i:05d}")
        subjects = _discover_subjects(tmp_path)
        split1 = _make_split(subjects, 0.8, 0.1, seed=42)
        split2 = _make_split(subjects, 0.8, 0.1, seed=99)
        ids1 = [s["subject_id"] for s in split1["train"]]
        ids2 = [s["subject_id"] for s in split2["train"]]
        assert ids1 != ids2
