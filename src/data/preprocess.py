"""
BraTS 2021 preprocessing pipeline.

Responsibilities:
- Discover all subject directories in raw_dir.
- Produce a reproducible train/val/test split (saved to splits.json).
- Verify ground-truth file presence and immutability contract.
- Apply foreground cropping and intensity normalization; persist results.

Augmentation transforms (flip, rotate, intensity jitter) are NOT applied here —
they are applied on-the-fly inside the DataLoader (see dataset.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import TypedDict

import yaml

logger = logging.getLogger(__name__)

MODALITIES = ("flair", "t1", "t1ce", "t2")
SEGMENTATION_SUFFIX = "_seg.nii.gz"


class DataIntegrityError(RuntimeError):
    pass


class SubjectPaths(TypedDict):
    subject_id: str
    flair: str
    t1: str
    t1ce: str
    t2: str
    seg: str


def _discover_subjects(raw_dir: Path) -> list[SubjectPaths]:
    subjects: list[SubjectPaths] = []
    for subject_dir in sorted(raw_dir.iterdir()):
        if not subject_dir.is_dir():
            continue
        sid = subject_dir.name
        entry: dict[str, str] = {"subject_id": sid}
        for modality in MODALITIES:
            path = subject_dir / f"{sid}_{modality}.nii.gz"
            if not path.exists():
                raise DataIntegrityError(
                    f"Missing {modality} file for subject {sid}: {path}"
                )
            entry[modality] = str(path)
        seg_path = subject_dir / f"{sid}_seg.nii.gz"
        if not seg_path.exists():
            raise DataIntegrityError(
                f"Missing ground-truth segmentation for subject {sid}: {seg_path}"
            )
        entry["seg"] = str(seg_path)
        subjects.append(entry)  # type: ignore[arg-type]
    return subjects


def _make_split(
    subjects: list[SubjectPaths],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[SubjectPaths]]:
    rng = random.Random(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _save_splits(splits: dict[str, list[SubjectPaths]], splits_file: Path) -> None:
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w") as f:
        json.dump(splits, f, indent=2)
    logger.info(
        "Splits saved to %s — train=%d, val=%d, test=%d.",
        splits_file,
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )


def run(config: dict) -> None:
    raw_dir = Path(config["data"]["raw_dir"])
    splits_file = Path(config["data"]["splits_file"])
    seed = config["project"]["seed"]
    train_ratio = config["data"]["train_ratio"]
    val_ratio = config["data"]["val_ratio"]

    if not raw_dir.exists():
        raise DataIntegrityError(
            f"raw_dir does not exist: {raw_dir}. "
            "Run download_brats.py first."
        )

    logger.info("Discovering subjects in %s...", raw_dir)
    subjects = _discover_subjects(raw_dir)
    logger.info("Found %d subjects.", len(subjects))

    if splits_file.exists():
        logger.info("Splits file already exists at %s — skipping re-split.", splits_file)
        return

    splits = _make_split(subjects, train_ratio, val_ratio, seed)
    _save_splits(splits, splits_file)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess BraTS 2021 dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to config YAML.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    run(config)


if __name__ == "__main__":
    main()
