"""Evaluate two checkpoints on the same pipeline and export a direct comparison.

This script runs a baseline checkpoint and a finetuned checkpoint on identical
data settings, stores both metric sets, and writes a merged CSV for reporting.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from pytorch_lightning import Trainer, seed_everything

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from data.datamodule import ECG_DataModule
from model.model import UNET_1D


def load_yaml(path: Path) -> dict:
    """Load YAML configuration from disk."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def normalize_metrics(metrics: dict) -> dict:
    """Convert metric values into plain serializable Python types."""
    out = {}
    for k, v in metrics.items():
        try:
            out[k] = float(v)
        except Exception:
            out[k] = v
    return out


def build_datamodule(config: dict) -> ECG_DataModule:
    """Create datamodule used for both baseline and finetuned evaluation."""
    return ECG_DataModule(
        data_dir=config["path_to_data"],
        batch_size=int(config["batch_size"]),
        num_workers=int(config.get("num_workers", 0)),
        persistent_workers=bool(config.get("persistent_workers", False)),
        feature_list=config["feature_list"],
        data_cols=config["data_cols"],
    )


def evaluate_checkpoint(checkpoint: Path, config: dict, dm: ECG_DataModule, output_dir: Path, seed: int) -> dict:
    """Evaluate a single checkpoint and persist metrics to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, workers=True)

    model = UNET_1D.load_from_checkpoint(str(checkpoint), map_location="cpu")
    model.config = config
    model.multi_tolerance_metrics.path_to_history_data = str(output_dir)

    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_progress_bar=True,
    )

    results = trainer.test(model=model, datamodule=dm)
    metrics = normalize_metrics(results[0] if results else {})

    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    return metrics


def save_comparison(before: dict, after: dict, out_csv: Path) -> None:
    """Write metric deltas between baseline and finetuned runs to CSV."""
    keys = sorted(set(before.keys()) | set(after.keys()))
    rows = []
    for k in keys:
        b = before.get(k)
        a = after.get(k)
        d = None
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            d = a - b
        rows.append({"metric": k, "before": b, "after": a, "delta": d})

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    """CLI entry point for exact before/after evaluation exports."""
    parser = argparse.ArgumentParser(description="Run before/after evaluation exactly via main test pipeline and save into a separate folder.")
    parser.add_argument("--config", type=str, default="config/config_finetune_pcb.yaml")
    parser.add_argument("--before-ckpt", type=str, default=None)
    parser.add_argument("--after-ckpt", type=str, required=True)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_yaml(config_path)

    before_ckpt = Path(args.before_ckpt) if args.before_ckpt else Path(config["pretrained_checkpoint"])
    if not before_ckpt.is_absolute():
        before_ckpt = ROOT / before_ckpt

    after_ckpt = Path(args.after_ckpt)
    if not after_ckpt.is_absolute():
        after_ckpt = ROOT / after_ckpt

    if args.output_root is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_root = after_ckpt.parents[1] / f"mainprogram_exact_eval_{timestamp}"
    else:
        output_root = Path(args.output_root)
        if not output_root.is_absolute():
            output_root = ROOT / output_root

    output_root.mkdir(parents=True, exist_ok=True)

    dm = build_datamodule(config)

    before_dir = output_root / "before_finetune"
    after_dir = output_root / "after_finetune"

    before_metrics = evaluate_checkpoint(before_ckpt, config, dm, before_dir, seed=args.seed)
    after_metrics = evaluate_checkpoint(after_ckpt, config, dm, after_dir, seed=args.seed)

    comparison_csv = output_root / "before_after_comparison.csv"
    save_comparison(before_metrics, after_metrics, comparison_csv)

    print(f"before_checkpoint: {before_ckpt}")
    print(f"after_checkpoint: {after_ckpt}")
    print(f"output_root: {output_root}")
    print(f"before_dir: {before_dir}")
    print(f"after_dir: {after_dir}")
    print(f"comparison_csv: {comparison_csv}")
    print("Hint: histogram files are computed_metrics_histogram_tol_*.png in before_dir/after_dir")


if __name__ == "__main__":
    main()
