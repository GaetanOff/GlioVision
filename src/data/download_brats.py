"""
BraTS 2021 dataset acquisition.

Supports two sources:
- kaggle: downloads via the Kaggle API (requires KAGGLE_USERNAME / KAGGLE_KEY env vars)
- local: verifies an existing directory and creates the expected raw_dir layout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "dschettler8845/brats-2021-task1"
EXPECTED_MODALITIES = ("flair", "t1", "t1ce", "t2", "seg")
CHECKSUM_FILE = "checksums.json"


class DataDownloadError(RuntimeError):
    pass


class ChecksumError(RuntimeError):
    pass


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_checksum(archive: Path, expected: str | None) -> None:
    if expected is None:
        logger.warning("No checksum on record for %s — skipping verification.", archive.name)
        return
    actual = _sha256(archive)
    if actual != expected:
        raise ChecksumError(
            f"Checksum mismatch for {archive}: expected {expected}, got {actual}"
        )
    logger.info("Checksum OK for %s.", archive.name)


def _download_kaggle(raw_dir: Path) -> None:
    try:
        import kaggle  # noqa: F401 — triggers credential check on import
    except ImportError as exc:
        raise DataDownloadError(
            "kaggle package not found. Install with: pip install kaggle"
        ) from exc

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if not username or not key:
        raise DataDownloadError(
            "KAGGLE_USERNAME and KAGGLE_KEY environment variables must be set.\n"
            "Get your API key at https://www.kaggle.com/settings/account"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading BraTS 2021 from Kaggle dataset '%s'...", KAGGLE_DATASET)

    import subprocess
    result = subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(raw_dir),
            "--unzip",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise DataDownloadError(
            f"kaggle CLI failed:\n{result.stderr}\n\n"
            "Ensure your Kaggle credentials are correct and you have accepted the dataset terms."
        )
    logger.info("Download complete. Files extracted to %s.", raw_dir)


def _verify_local_structure(raw_dir: Path) -> None:
    subjects = [p for p in raw_dir.iterdir() if p.is_dir()]
    if not subjects:
        raise DataDownloadError(
            f"No subject directories found in {raw_dir}. "
            "Expected subdirectories named BraTS2021_<id>."
        )

    missing: list[str] = []
    for subject in subjects[:5]:  # spot-check first five
        sid = subject.name
        for modality in EXPECTED_MODALITIES:
            expected = subject / f"{sid}_{modality}.nii.gz"
            if not expected.exists():
                missing.append(str(expected))

    if missing:
        raise DataDownloadError(
            f"Missing expected NIfTI files:\n" + "\n".join(missing)
        )

    logger.info(
        "Local dataset verification passed: %d subjects found in %s.",
        len(subjects),
        raw_dir,
    )


def _copy_local(source_dir: Path, raw_dir: Path) -> None:
    if source_dir.resolve() == raw_dir.resolve():
        logger.info("Source equals destination — no copy needed.")
        return
    logger.info("Copying from %s to %s...", source_dir, raw_dir)
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    shutil.copytree(source_dir, raw_dir)
    logger.info("Copy complete.")


def download(
    source: str,
    raw_dir: Path,
    data_dir: Path | None = None,
    expected_checksum: str | None = None,
) -> None:
    raw_dir = Path(raw_dir)

    if source == "kaggle":
        _download_kaggle(raw_dir)
    elif source == "local":
        if data_dir is None:
            raise DataDownloadError("--data-dir is required when --source=local.")
        data_dir = Path(data_dir)
        _verify_local_structure(data_dir)
        _copy_local(data_dir, raw_dir)
    else:
        raise DataDownloadError(f"Unknown source '{source}'. Use 'kaggle' or 'local'.")

    _verify_local_structure(raw_dir)
    logger.info("Dataset ready at %s.", raw_dir)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download BraTS 2021 dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["kaggle", "local"],
        required=True,
        help="Download source.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw NIfTI files.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to existing BraTS directory (only for --source=local).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args()
    download(source=args.source, raw_dir=args.raw_dir, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
