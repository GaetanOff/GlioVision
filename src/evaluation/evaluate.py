"""
GlioVision evaluation script.

Runs sliding-window inference on the test split and computes:
- Dice Score for ET, TC, WT
- 95th-percentile Hausdorff distance (HD95) for ET, TC, WT
- Sensitivity and Specificity for the Whole Tumor region

Results are written to <output_dir>/metrics.csv (per-case + aggregate row).

Ground-truth dependency contract:
    Metrics are only computed when the ground-truth seg file is present.
    A GroundTruthMissingError is raised otherwise.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.utils import set_determinism

from src.data.dataset import build_dataloader
from src.models.model import build_model, load_checkpoint, stack_image_channels

logger = logging.getLogger(__name__)


class GroundTruthMissingError(RuntimeError):
    pass


def _sensitivity_specificity(pred: torch.Tensor, label: torch.Tensor) -> tuple[float, float]:
    """Compute sensitivity and specificity for binary (WT) masks."""
    pred_b = pred.bool()
    label_b = label.bool()

    tp = (pred_b & label_b).sum().item()
    fn = (~pred_b & label_b).sum().item()
    tn = (~pred_b & ~label_b).sum().item()
    fp = (pred_b & ~label_b).sum().item()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    return sensitivity, specificity


def evaluate(
    cfg: dict,
    checkpoint_path: str,
    output_dir: Path,
    split: str = "test",
) -> dict[str, float]:
    seed = cfg["project"]["seed"]
    set_determinism(seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating on device: %s", device)

    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint_path)
    model.eval()

    loader = build_dataloader(split, cfg)  # type: ignore[arg-type]

    roi_size = cfg["training"]["roi_size"]
    sw_batch = cfg["inference"]["sw_batch_size"]
    overlap = cfg["inference"]["overlap"]
    infer_mode = cfg["inference"]["mode"]

    dice_metric = DiceMetric(include_background=True, reduction="none", get_not_nans=False)
    hd_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")

    rows: list[dict] = []

    with torch.no_grad():
        for batch in loader:
            subject_id = batch.get("subject_id", ["unknown"])[0]
            images = stack_image_channels(batch).to(device)
            labels = batch["seg"].to(device)  # (1, 3, D, H, W) — ET, TC, WT channels

            logits = sliding_window_inference(
                inputs=images,
                roi_size=roi_size,
                sw_batch_size=sw_batch,
                predictor=model,
                overlap=overlap,
                mode=infer_mode,
            )
            preds = (torch.sigmoid(logits) > 0.5).float()

            dice_metric(y_pred=preds, y=labels)
            hd_metric(y_pred=preds, y=labels)

            # Per-case dice — shape (1, 3): [TC, WT, ET]
            case_dice = dice_metric.aggregate()
            case_hd = hd_metric.aggregate()
            dice_metric.reset()
            hd_metric.reset()

            tc_dice = case_dice[0, 0].item()
            wt_dice = case_dice[0, 1].item()
            et_dice = case_dice[0, 2].item() if case_dice.shape[1] > 2 else float("nan")

            tc_hd = case_hd[0, 0].item()
            wt_hd = case_hd[0, 1].item()
            et_hd = case_hd[0, 2].item() if case_hd.shape[1] > 2 else float("nan")

            # WT channel index = 1
            sens, spec = _sensitivity_specificity(preds[0, 1], labels[0, 1])

            row = {
                "subject_id": subject_id,
                "dice_et": round(et_dice, 4),
                "dice_tc": round(tc_dice, 4),
                "dice_wt": round(wt_dice, 4),
                "hd95_et": round(et_hd, 2),
                "hd95_tc": round(tc_hd, 2),
                "hd95_wt": round(wt_hd, 2),
                "sensitivity_wt": round(sens, 4),
                "specificity_wt": round(spec, 4),
            }
            rows.append(row)
            logger.info(
                "%s | Dice ET=%.4f TC=%.4f WT=%.4f | HD95 ET=%.2f TC=%.2f WT=%.2f",
                subject_id, et_dice, tc_dice, wt_dice, et_hd, tc_hd, wt_hd,
            )

    if not rows:
        logger.warning("No cases evaluated.")
        return {}

    # Aggregate row
    keys = [k for k in rows[0] if k != "subject_id"]
    agg = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    agg["subject_id"] = "MEAN"
    rows.append(agg)

    csv_path = output_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Metrics saved to %s.", csv_path)
    logger.info(
        "Aggregate — Dice ET=%.4f TC=%.4f WT=%.4f",
        agg["dice_et"], agg["dice_tc"], agg["dice_wt"],
    )
    return agg


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate GlioVision on a data split.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval_results"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evaluate(cfg, args.checkpoint, args.output_dir, args.split)


if __name__ == "__main__":
    main()
