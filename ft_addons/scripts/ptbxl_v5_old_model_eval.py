"""Evaluate a checkpoint on PTB-XL with reproducible split handling.

The script supports multiple split strategies, exports metrics and split metadata,
and stores selected file IDs for transparent experiment reconstruction.
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml
from pytorch_lightning import Trainer, seed_everything
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from data.dataset import ECG_DataSet
from model.model import UNET_1D


def load_yaml(path: Path) -> dict:
    """Load YAML configuration file."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def is_numeric_csv(filename: str) -> bool:
    """Return True for file names in the form '<integer>.csv'."""
    return re.fullmatch(r"\d+\.csv", filename) is not None


def to_id(filename: str) -> int:
    """Convert a numeric CSV filename to its integer ID."""
    return int(Path(filename).stem)


def select_ids_from_metadata(metadata_path: Path, fold_for_test: int) -> list[int]:
    """Select test IDs from PTB-XL metadata based on stratification fold."""
    metadata = pd.read_csv(metadata_path)

    if "strat_fold" not in metadata.columns:
        raise ValueError("Metadata file does not contain 'strat_fold' column.")

    if "ecg_id" in metadata.columns:
        id_col = "ecg_id"
    elif "record_id" in metadata.columns:
        id_col = "record_id"
    else:
        raise ValueError("Metadata file does not contain 'ecg_id' or 'record_id' column.")

    selected = metadata.loc[metadata["strat_fold"] == fold_for_test, id_col].dropna().astype(int)
    return sorted(selected.unique().tolist())


def normalize_metrics(metrics: dict) -> dict:
    """Convert tensors and scalars to JSON-serializable values."""
    out = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
        else:
            try:
                out[key] = float(value)
            except Exception:
                out[key] = value
    return out


def main() -> None:
    """CLI entry point for PTB-XL checkpoint evaluation and artifact export."""
    parser = argparse.ArgumentParser(description="Evaluate old model on PTB-XL using original pipeline-compatible preprocessing.")
    parser.add_argument("--config", type=str, default="config/config_lukas.yaml")
    parser.add_argument("--checkpoint", type=str, default="currently_used_model_w_z_score_normalization/model_best_ckpt.ckpt")
    parser.add_argument("--dataset-dir", type=str, default="dataset_ptb-xl")
    parser.add_argument("--split-mode", type=str, choices=["auto", "strat-fold", "folder-threshold", "all"], default="auto")
    parser.add_argument("--split-metadata", type=str, default="")
    parser.add_argument("--test-fold", type=int, default=10)
    parser.add_argument("--folder-threshold", type=int, default=12000)
    parser.add_argument("--data-col", type=str, default="V5")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_yaml(config_path)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = ROOT / dataset_dir
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    seed_everything(args.seed, workers=True)

    all_files = sorted([p.name for p in dataset_dir.glob("*.csv") if p.is_file() and is_numeric_csv(p.name)], key=to_id)
    if not all_files:
        raise RuntimeError(f"No numeric CSV files found in {dataset_dir}")
    all_ids = [to_id(name) for name in all_files]

    split_source = ""
    selected_ids: list[int]
    metadata_path = Path(args.split_metadata) if args.split_metadata else None
    if metadata_path is not None and not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path

    if args.split_mode in {"auto", "strat-fold"}:
        metadata_candidate = metadata_path
        if metadata_candidate is None:
            guessed = [
                ROOT / "ptbxl_database.csv",
                ROOT / "dataset_ptb-xl" / "ptbxl_database.csv",
                ROOT / "preprocessing_matlab" / "Custom" / "ptbxl_database.csv",
            ]
            metadata_candidate = next((path for path in guessed if path.exists()), None)

        if metadata_candidate is not None and metadata_candidate.exists():
            try:
                selected_ids = select_ids_from_metadata(metadata_candidate, args.test_fold)
                split_source = f"metadata:strat_fold=={args.test_fold} ({metadata_candidate})"
            except Exception:
                if args.split_mode == "strat-fold":
                    raise
                selected_ids = [idx for idx in all_ids if idx >= args.folder_threshold]
                split_source = f"fallback:folder_id>={args.folder_threshold}"
        elif args.split_mode == "strat-fold":
            raise FileNotFoundError("Split metadata requested but no metadata file found.")
        else:
            selected_ids = [idx for idx in all_ids if idx >= args.folder_threshold]
            split_source = f"fallback:folder_id>={args.folder_threshold}"
    elif args.split_mode == "folder-threshold":
        selected_ids = [idx for idx in all_ids if idx >= args.folder_threshold]
        split_source = f"folder_id>={args.folder_threshold}"
    else:
        selected_ids = all_ids
        split_source = "all_files"

    selected_set = set(selected_ids)
    selected_files = [name for name in all_files if to_id(name) in selected_set]
    if not selected_files:
        raise RuntimeError("Selected test split is empty. Please check split options and dataset contents.")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir
    else:
        output_dir = ROOT / "evaluation" / f"ptbxl_v5_old_model_eval_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_col = args.data_col.strip()
    feature_list = config["feature_list"]
    dataset = ECG_DataSet(
        data_dir=str(dataset_dir) + "\\",
        label_cols=feature_list,
        data_cols=[data_col],
        peak_to_center=False,
    )
    dataset.file_list = selected_files

    batch_size = args.batch_size if args.batch_size > 0 else int(config.get("batch_size", 32))
    num_workers = args.num_workers if args.num_workers >= 0 else int(config.get("num_workers", 0))
    persistent_workers = bool(config.get("persistent_workers", False)) and num_workers > 0

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        shuffle=False,
    )

    model = UNET_1D.load_from_checkpoint(str(checkpoint_path), map_location="cpu")
    model.config = dict(config)
    model.config["data_cols"] = [data_col]
    model.multi_tolerance_metrics.path_to_history_data = str(output_dir)

    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_progress_bar=True,
    )

    results = trainer.test(model=model, dataloaders=dataloader)
    metrics = normalize_metrics(results[0] if results else {})

    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    split_info = {
        "checkpoint": str(checkpoint_path),
        "dataset_dir": str(dataset_dir),
        "split_mode": args.split_mode,
        "split_source": split_source,
        "test_fold": args.test_fold,
        "folder_threshold": args.folder_threshold,
        "data_col": data_col,
        "num_selected_files": len(selected_files),
        "min_selected_id": min(selected_ids),
        "max_selected_id": max(selected_ids),
        "batch_size": batch_size,
        "num_workers": num_workers,
    }

    with (output_dir / "split_info.json").open("w", encoding="utf-8") as handle:
        json.dump(split_info, handle, ensure_ascii=False, indent=2)

    with (output_dir / "selected_file_ids.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(str(to_id(name)) for name in selected_files))

    print(f"output_dir: {output_dir}")
    print(f"split_source: {split_source}")
    print(f"selected_files: {len(selected_files)}")
    print(f"data_col: {data_col}")
    print("metrics_json: test_metrics.json")


if __name__ == "__main__":
    main()
