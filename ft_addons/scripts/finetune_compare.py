"""Train/evaluate a PCB finetuning run and export before/after comparisons.

This script supports two-stage finetuning (optional head warmup + full unfreeze),
optional replay sampling from a source domain, and metric export for reproducible
experiment tracking.
"""

import argparse
import json
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from data.datamodule import ECG_DataModule
from model.model import UNET_1D


def load_yaml_config(config_path: Path) -> dict:
    """Load an experiment configuration from YAML."""
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_split_dirs(base_dir: Path) -> dict:
    """Create train/val/test split directories if they do not exist."""
    split_dirs = {
        "train": base_dir / "pd_dataset_train",
        "val": base_dir / "pd_dataset_val",
        "test": base_dir / "pd_dataset_test",
    }
    for split_path in split_dirs.values():
        split_path.mkdir(parents=True, exist_ok=True)
    return split_dirs


def has_existing_split(base_dir: Path) -> bool:
    """Check whether all split folders already contain CSV files."""
    expected = [
        base_dir / "pd_dataset_train",
        base_dir / "pd_dataset_val",
        base_dir / "pd_dataset_test",
    ]
    return all(path.exists() and any(path.glob("*.csv")) for path in expected)


def _compute_split_map(
    csv_files: list[Path],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[Path]]:
    """Create a deterministic train/val/test split map from a file list."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    total = len(csv_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    return {
        "train": csv_files[:train_end],
        "val": csv_files[train_end:val_end],
        "test": csv_files[val_end:],
    }


def maybe_add_replay_samples(config: dict, split_dirs: dict) -> None:
    """Optionally inject replay files from a source dataset into split folders."""
    replay_source_dir_raw = config.get("replay_source_dataset_dir")
    replay_sample_count = int(config.get("replay_sample_count", 0))

    if not replay_source_dir_raw or replay_sample_count <= 0:
        return

    replay_source_dir = Path(replay_source_dir_raw)
    if not replay_source_dir.exists():
        raise FileNotFoundError(f"replay_source_dataset_dir not found: {replay_source_dir}")

    replay_files = sorted([p for p in replay_source_dir.glob("*.csv") if p.is_file()], key=lambda p: p.name)
    if not replay_files:
        raise RuntimeError(f"No CSV files found in replay_source_dataset_dir: {replay_source_dir}")

    replay_rng = random.Random(int(config.get("replay_seed", config.get("seed", 42))))
    replay_rng.shuffle(replay_files)
    selected = replay_files[: min(replay_sample_count, len(replay_files))]

    replay_train_ratio = float(config.get("replay_split_train_ratio", config.get("split_train_ratio", 0.8)))
    replay_val_ratio = float(config.get("replay_split_val_ratio", config.get("split_val_ratio", 0.1)))
    replay_test_ratio = float(config.get("replay_split_test_ratio", config.get("split_test_ratio", 0.1)))

    split_map = _compute_split_map(selected, replay_train_ratio, replay_val_ratio, replay_test_ratio)
    replay_prefix = str(config.get("replay_prefix", "replay_"))

    copied_counts = {"train": 0, "val": 0, "test": 0}
    for split_name, files in split_map.items():
        destination = split_dirs[split_name]
        for source_file in files:
            destination_name = f"{replay_prefix}{source_file.name}"
            destination_path = destination / destination_name

            duplicate_idx = 1
            while destination_path.exists():
                destination_path = destination / f"{replay_prefix}{source_file.stem}_{duplicate_idx}{source_file.suffix}"
                duplicate_idx += 1

            shutil.copy2(source_file, destination_path)
            copied_counts[split_name] += 1

    print(
        "Added replay samples "
        f"(train/val/test): {copied_counts['train']}/{copied_counts['val']}/{copied_counts['test']} "
        f"from {replay_source_dir}"
    )


def prepare_dataset_split(config: dict) -> None:
    """Prepare dataset split folders and optionally augment them with replay."""
    source_dir = Path(config["source_dataset_dir"])
    target_base = Path(config["path_to_data"])
    resplit_existing = bool(config.get("resplit_existing", False))

    if not source_dir.exists():
        raise FileNotFoundError(f"source_dataset_dir not found: {source_dir}")

    if has_existing_split(target_base) and not resplit_existing:
        if config.get("replay_source_dataset_dir") and int(config.get("replay_sample_count", 0)) > 0:
            print(
                "Using existing split. Replay settings are ignored unless "
                "resplit_existing is set to true."
            )
        print(f"Using existing split in {target_base}")
        return

    split_dirs = ensure_split_dirs(target_base)
    if resplit_existing:
        for split_path in split_dirs.values():
            for old_file in split_path.glob("*.csv"):
                old_file.unlink()

    csv_files = sorted([p for p in source_dir.glob("*.csv") if p.is_file()], key=lambda p: p.name)
    if not csv_files:
        raise RuntimeError(f"No CSV files found in source_dataset_dir: {source_dir}")

    rng = random.Random(int(config.get("seed", 42)))
    rng.shuffle(csv_files)

    train_ratio = float(config.get("split_train_ratio", 0.8))
    val_ratio = float(config.get("split_val_ratio", 0.1))
    test_ratio = float(config.get("split_test_ratio", 0.1))
    split_map = _compute_split_map(csv_files, train_ratio, val_ratio, test_ratio)

    for split_name, files in split_map.items():
        destination = split_dirs[split_name]
        for source_file in files:
            shutil.copy2(source_file, destination / source_file.name)

    print(
        "Created dataset split "
        f"(train/val/test): {len(split_map['train'])}/{len(split_map['val'])}/{len(split_map['test'])}"
    )

    maybe_add_replay_samples(config, split_dirs)


def to_python_scalar(value):
    """Convert tensors/numpy scalars to plain Python values for serialization."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def normalize_metrics(metrics_dict: dict) -> dict:
    """Normalize metric dictionary values into JSON/CSV-friendly scalar types."""
    return {key: to_python_scalar(value) for key, value in metrics_dict.items()}


def build_datamodule(config: dict) -> ECG_DataModule:
    """Build the ECG datamodule from configuration values."""
    return ECG_DataModule(
        data_dir=config["path_to_data"],
        batch_size=int(config["batch_size"]),
        num_workers=int(config.get("num_workers", 0)),
        persistent_workers=bool(config.get("persistent_workers", False)),
        feature_list=config["feature_list"],
        data_cols=config["data_cols"],
        train_windows_per_file=int(config.get("train_windows_per_file", 1)),
        val_windows_per_file=int(config.get("val_windows_per_file", 1)),
        test_windows_per_file=int(config.get("test_windows_per_file", 1)),
        deterministic_eval_windows=bool(config.get("deterministic_eval_windows", True)),
    )


def load_pretrained_model(config: dict, checkpoint_path: Path) -> UNET_1D:
    """Load a pretrained UNET_1D checkpoint and attach runtime config."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = UNET_1D.load_from_checkpoint(str(checkpoint_path))
    model.config = config
    return model


def apply_optimizer_hparams(
    model: UNET_1D,
    learning_rate: float,
    optimizer_name: str,
    weight_decay: float,
    scheduler_name: str,
) -> None:
    """Update optimizer/scheduler hyperparameters on the loaded Lightning model."""
    model.learning_rate = float(learning_rate)
    model.optimizer_name = str(optimizer_name)
    model.weight_decay = float(weight_decay)
    model.scheduler_name = str(scheduler_name)

    if hasattr(model, "hparams"):
        try:
            model.hparams["learning_rate"] = model.learning_rate
            model.hparams["optimizer_name"] = model.optimizer_name
            model.hparams["weight_decay"] = model.weight_decay
            model.hparams["scheduler_name"] = model.scheduler_name
        except Exception:
            pass


def freeze_all_layers(model: UNET_1D) -> None:
    """Disable gradients for all model parameters."""
    for parameter in model.parameters():
        parameter.requires_grad = False


def unfreeze_all_layers(model: UNET_1D) -> None:
    """Enable gradients for all model parameters."""
    for parameter in model.parameters():
        parameter.requires_grad = True


def freeze_for_head_warmup(model: UNET_1D, trainable_blocks: list[str]) -> list[str]:
    """Freeze all layers and re-enable only selected warmup blocks."""
    freeze_all_layers(model)

    enabled_blocks = []
    for block_name in trainable_blocks:
        block = getattr(model, block_name, None)
        if block is None:
            print(f"Warning: warmup block '{block_name}' not found on model and will be skipped.")
            continue
        for parameter in block.parameters():
            parameter.requires_grad = True
        enabled_blocks.append(block_name)

    if not enabled_blocks:
        print("Warning: no valid warmup blocks configured. Falling back to full-model warmup.")
        unfreeze_all_layers(model)

    return enabled_blocks


def evaluate_model(model: UNET_1D, dm: ECG_DataModule, output_dir: Path) -> dict:
    """Run test evaluation and return normalized metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.multi_tolerance_metrics.path_to_history_data = str(output_dir)

    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_progress_bar=True,
    )

    test_result = trainer.test(model=model, datamodule=dm)
    return normalize_metrics(test_result[0] if test_result else {})


def finetune_model(config: dict, dm: ECG_DataModule, run_dir: Path) -> Path:
    """Run warmup/full finetuning and return the best or fallback checkpoint path."""
    pretrained_checkpoint = Path(config["pretrained_checkpoint"])
    model = load_pretrained_model(config, pretrained_checkpoint)

    total_epochs = int(config["max_epochs"])
    if total_epochs < 1:
        raise ValueError("max_epochs must be >= 1 for finetuning.")

    base_learning_rate = float(config["learning_rate"])
    optimizer_name = str(config["optimizer"])
    weight_decay = float(config["weight_decay"])
    scheduler_name = str(config["scheduler"])

    apply_optimizer_hparams(model, base_learning_rate, optimizer_name, weight_decay, scheduler_name)

    warmup_epochs = max(0, int(config.get("head_warmup_epochs", 0)))
    warmup_epochs = min(warmup_epochs, total_epochs)
    full_finetune_epochs = total_epochs - warmup_epochs

    logger = CSVLogger(save_dir=str(run_dir), name="finetune_logs")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="best",
        save_top_k=int(config.get("save_top_k", 1)),
        monitor="val_loss",
        mode="min",
        save_last=True,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=int(config.get("early_stopping_patience", 5)),
        mode="min",
    )

    trainer_for_fallback = None

    # Phase 1: optional head warmup with frozen backbone.
    if warmup_epochs > 0:
        warmup_blocks = config.get("head_warmup_trainable_blocks", ["layer1Out"])
        if isinstance(warmup_blocks, str):
            warmup_blocks = [warmup_blocks]
        warmup_blocks = [str(name) for name in warmup_blocks]

        enabled_blocks = freeze_for_head_warmup(model, warmup_blocks)

        warmup_lr_factor = float(config.get("head_warmup_lr_factor", 0.5))
        warmup_lr_default = base_learning_rate * warmup_lr_factor
        warmup_lr = float(config.get("head_warmup_learning_rate", warmup_lr_default))
        apply_optimizer_hparams(model, warmup_lr, optimizer_name, weight_decay, scheduler_name)

        warmup_blocks_info = enabled_blocks if enabled_blocks else ["all_parameters"]
        print(
            "Warmup phase active: "
            f"epochs={warmup_epochs}, lr={warmup_lr}, trainable_blocks={warmup_blocks_info}"
        )

        warmup_trainer = Trainer(
            max_epochs=warmup_epochs,
            accelerator="auto",
            devices="auto",
            precision=config.get("precision", "32"),
            accumulate_grad_batches=int(config.get("accumulate_grad_batches", 1)),
            callbacks=[],
            logger=logger,
            enable_progress_bar=True,
            log_every_n_steps=10,
            enable_checkpointing=False,
        )

        warmup_trainer.fit(model=model, datamodule=dm)
        trainer_for_fallback = warmup_trainer
    else:
        print("Warmup phase disabled (head_warmup_epochs=0).")

    # Phase 2: full-model finetuning with reduced effective learning rate.
    unfreeze_all_layers(model)

    if full_finetune_epochs > 0:
        full_lr_factor = float(config.get("full_unfreeze_lr_factor", 0.2))
        full_lr_default = base_learning_rate * full_lr_factor
        full_lr = float(config.get("full_unfreeze_learning_rate", full_lr_default))
        apply_optimizer_hparams(model, full_lr, optimizer_name, weight_decay, scheduler_name)

        print(f"Full finetune phase active: epochs={full_finetune_epochs}, lr={full_lr}")

        trainer = Trainer(
            max_epochs=full_finetune_epochs,
            accelerator="auto",
            devices="auto",
            precision=config.get("precision", "32"),
            accumulate_grad_batches=int(config.get("accumulate_grad_batches", 1)),
            callbacks=[checkpoint_callback, early_stopping],
            logger=logger,
            enable_progress_bar=True,
            log_every_n_steps=10,
        )

        trainer.fit(model=model, datamodule=dm)
        trainer_for_fallback = trainer

        if checkpoint_callback.best_model_path:
            return Path(checkpoint_callback.best_model_path)

        if checkpoint_callback.last_model_path:
            return Path(checkpoint_callback.last_model_path)
    else:
        print("Full finetune phase skipped because warmup uses all configured epochs.")

    fallback = checkpoint_dir / "last.ckpt"
    if trainer_for_fallback is None:
        raise RuntimeError("No training phase executed. Check max_epochs and warmup settings.")

    trainer_for_fallback.save_checkpoint(str(fallback))
    return fallback


def save_comparison(run_dir: Path, baseline: dict, finetuned: dict) -> None:
    """Save before/after metrics to CSV and JSON."""
    all_keys = sorted(set(baseline.keys()) | set(finetuned.keys()))
    rows = []

    for key in all_keys:
        before = baseline.get(key)
        after = finetuned.get(key)
        delta = None
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            delta = after - before
        rows.append({"metric": key, "before": before, "after": after, "delta": delta})

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(run_dir / "comparison_metrics.csv", index=False)

    with (run_dir / "comparison_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def main() -> None:
    """Entry point for preparing data, finetuning, evaluating, and exporting metrics."""
    parser = argparse.ArgumentParser(description="Evaluate pretrained model, fine-tune on local data, and compare metrics.")
    parser.add_argument("--config", type=str, default="config/config_finetune_pcb.yaml", help="Path to YAML config file.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_yaml_config(config_path)

    seed = int(config.get("seed", 42))
    seed_everything(seed, workers=True)

    prepare_dataset_split(config)

    run_name = config.get("run_name", "finetune_run")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(config["path_to_models"]) / f"{run_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    dm = build_datamodule(config)

    baseline_model = load_pretrained_model(config, Path(config["pretrained_checkpoint"]))
    baseline_metrics = evaluate_model(baseline_model, dm, run_dir / "baseline_test")

    best_finetuned_ckpt = finetune_model(config, dm, run_dir)

    finetuned_model = load_pretrained_model(config, best_finetuned_ckpt)
    finetuned_metrics = evaluate_model(finetuned_model, dm, run_dir / "finetuned_test")

    save_comparison(run_dir, baseline_metrics, finetuned_metrics)

    print("\n=== Comparison summary ===")
    for metric_name in sorted(set(baseline_metrics) & set(finetuned_metrics)):
        before = baseline_metrics[metric_name]
        after = finetuned_metrics[metric_name]
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            print(f"{metric_name}: before={before:.6f} | after={after:.6f} | delta={after - before:+.6f}")

    print(f"\nDone. Artifacts saved in: {run_dir}")
    print(f"Best fine-tuned checkpoint: {best_finetuned_ckpt}")


if __name__ == "__main__":
    main()
