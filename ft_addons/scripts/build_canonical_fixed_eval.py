"""Build canonical fixed evaluations for PCB and PTB-XL.

This script evaluates one shared baseline checkpoint and all three finetuned
checkpoints on fixed, reproducible data splits and fixed evaluation settings.
It exports metrics, histograms, and summary CSVs (Jaccard + test loss) for
both PCB and PTB-XL.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from pytorch_lightning import seed_everything


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.append(str(WORKSPACE_ROOT))

from training.finetune_compare import (  # noqa: E402
    build_datamodule,
    evaluate_model,
    load_pretrained_model,
    prepare_dataset_split,
    save_comparison,
)


FEATURE_LIST = ["P-wave", "P-peak", "QRS-complex", "R-peak", "T-wave", "T-peak"]

CANONICAL_ROOT = (
    WORKSPACE_ROOT
    / "DELIVERY_GITHUB_PLUS_FINETUNING_2026-03-05"
    / "ft_addons"
    / "canonical_eval"
)

PCB_SPLIT_DIR = CANONICAL_ROOT / "pcb_split"
PTBXL_SPLIT_DIR = CANONICAL_ROOT / "ptbxl_split"

OUTPUT_ROOT = (
    WORKSPACE_ROOT
    / "DELIVERY_GITHUB_PLUS_FINETUNING_2026-03-05"
    / "ft_addons"
    / "plots"
    / "canonical_fixed_eval"
)

BASELINE_CKPT = (
    WORKSPACE_ROOT
    / "evaluation"
    / "ptbxl_v5_from_scratch_gpu_2026-03-03_09-57-31"
    / "checkpoints"
    / "best.ckpt"
)

AFTER_CHECKPOINTS = {
    "s1_simple": (
        WORKSPACE_ROOT
        / "models_local"
        / "finetune_pcb_from_ptbxl_2026_03_03_2026-03-03_20-38-29"
        / "checkpoints"
        / "best.ckpt"
    ),
    "s2_quick": (
        WORKSPACE_ROOT
        / "models_local"
        / "finetune_pcb_from_ptbxl_balanced_quick_2026-03-04_09-15-32"
        / "checkpoints"
        / "best.ckpt"
    ),
    "s3_full": (
        WORKSPACE_ROOT
        / "models_local"
        / "finetune_pcb_from_ptbxl_balanced_2026-03-04_14-52-59"
        / "checkpoints"
        / "best.ckpt"
    ),
}


def build_eval_config(
    source_dataset_dir: Path,
    split_dir: Path,
    *,
    split_train_ratio: float,
    split_val_ratio: float,
    split_test_ratio: float,
    train_windows_per_file: int,
    val_windows_per_file: int,
    test_windows_per_file: int,
) -> dict:
    """Return a fixed evaluation configuration for one dataset."""
    return {
        "source_dataset_dir": str(source_dataset_dir),
        "path_to_data": str(split_dir),
        "seed": 42,
        "split_train_ratio": split_train_ratio,
        "split_val_ratio": split_val_ratio,
        "split_test_ratio": split_test_ratio,
        "resplit_existing": True,
        "batch_size": 16,
        "num_workers": 0,
        "persistent_workers": False,
        "feature_list": FEATURE_LIST,
        "data_cols": ["V5"],
        "train_windows_per_file": train_windows_per_file,
        "val_windows_per_file": val_windows_per_file,
        "test_windows_per_file": test_windows_per_file,
        "deterministic_eval_windows": True,
        "use_nms": True,
        "nms_window_size": 100,
        "save_test_plots": False,
    }


def ensure_paths_exist() -> None:
    """Validate all required checkpoint paths."""
    required = [BASELINE_CKPT, *AFTER_CHECKPOINTS.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))


def write_json(path: Path, payload: dict) -> None:
    """Write JSON payload with utf-8 encoding and indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def to_float_or_none(value):
    """Convert scalar-like value to float when possible."""
    try:
        return float(value)
    except Exception:
        return None


def run_dataset_evaluation(
    *,
    dataset_key: str,
    source_dataset_dir: Path,
    split_dir: Path,
    output_dir: Path,
    split_train_ratio: float,
    split_val_ratio: float,
    split_test_ratio: float,
    train_windows_per_file: int,
    val_windows_per_file: int,
    test_windows_per_file: int,
) -> dict:
    """Run baseline/after evaluation for one dataset and return metadata."""
    config = build_eval_config(
        source_dataset_dir=source_dataset_dir,
        split_dir=split_dir,
        split_train_ratio=split_train_ratio,
        split_val_ratio=split_val_ratio,
        split_test_ratio=split_test_ratio,
        train_windows_per_file=train_windows_per_file,
        val_windows_per_file=val_windows_per_file,
        test_windows_per_file=test_windows_per_file,
    )

    seed_everything(int(config["seed"]), workers=True)
    prepare_dataset_split(config)
    datamodule = build_datamodule(config)

    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_dir = output_dir / "original_model" / "baseline_test"
    baseline_model = load_pretrained_model(config, BASELINE_CKPT)
    baseline_metrics = evaluate_model(baseline_model, datamodule, baseline_dir)
    write_json(baseline_dir / "test_metrics.json", baseline_metrics)

    summary_rows = []
    after_root = output_dir / "after_finetuning_per_run"

    for stage_name, ckpt_path in AFTER_CHECKPOINTS.items():
        stage_dir = after_root / stage_name / "after_test"
        finetuned_model = load_pretrained_model(config, ckpt_path)
        finetuned_metrics = evaluate_model(finetuned_model, datamodule, stage_dir)
        write_json(stage_dir / "test_metrics.json", finetuned_metrics)

        save_comparison(stage_dir, baseline_metrics, finetuned_metrics)

        j_before = to_float_or_none(baseline_metrics.get("test_jaccard"))
        j_after = to_float_or_none(finetuned_metrics.get("test_jaccard"))
        j_delta = None if (j_before is None or j_after is None) else j_after - j_before

        loss_before = to_float_or_none(baseline_metrics.get("test_loss_epoch"))
        loss_after = to_float_or_none(finetuned_metrics.get("test_loss_epoch"))
        loss_delta = None if (loss_before is None or loss_after is None) else loss_after - loss_before

        summary_rows.append(
            {
                "stage": stage_name,
                "before_checkpoint": str(BASELINE_CKPT),
                "after_checkpoint": str(ckpt_path),
                "test_jaccard_before": j_before,
                "test_jaccard_after": j_after,
                "test_jaccard_delta": j_delta,
                "test_loss_before": loss_before,
                "test_loss_after": loss_after,
                "test_loss_delta": loss_delta,
            }
        )

    summary_csv = output_dir / f"{dataset_key}_jaccard_loss_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "stage",
                "before_checkpoint",
                "after_checkpoint",
                "test_jaccard_before",
                "test_jaccard_after",
                "test_jaccard_delta",
                "test_loss_before",
                "test_loss_after",
                "test_loss_delta",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    write_json(
        output_dir / f"{dataset_key}_eval_info.json",
        {
            "dataset": dataset_key,
            "source_dataset_dir": str(source_dataset_dir),
            "split_dir": str(split_dir),
            "output_dir": str(output_dir),
            "config": config,
            "baseline_checkpoint": str(BASELINE_CKPT),
            "after_checkpoints": {k: str(v) for k, v in AFTER_CHECKPOINTS.items()},
            "summary_csv": str(summary_csv),
        },
    )

    return {
        "dataset": dataset_key,
        "summary_csv": str(summary_csv),
        "baseline_dir": str(baseline_dir),
        "output_dir": str(output_dir),
        "rows": summary_rows,
    }


def write_legacy_pcb_jaccard_summary(pcb_rows: list[dict]) -> Path:
    """Write compatibility summary file with Jaccard-only columns for PCB."""
    legacy_path = OUTPUT_ROOT / "canonical_jaccard_summary.csv"
    with legacy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "stage",
                "before_checkpoint",
                "after_checkpoint",
                "test_jaccard_before",
                "test_jaccard_after",
                "test_jaccard_delta",
            ],
        )
        writer.writeheader()
        for row in pcb_rows:
            writer.writerow(
                {
                    "stage": row["stage"],
                    "before_checkpoint": row["before_checkpoint"],
                    "after_checkpoint": row["after_checkpoint"],
                    "test_jaccard_before": row["test_jaccard_before"],
                    "test_jaccard_after": row["test_jaccard_after"],
                    "test_jaccard_delta": row["test_jaccard_delta"],
                }
            )
    return legacy_path


def main() -> None:
    """Run canonical PCB and PTB-XL evaluations with shared checkpoints."""
    ensure_paths_exist()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    pcb_result = run_dataset_evaluation(
        dataset_key="pcb",
        source_dataset_dir=WORKSPACE_ROOT / "dataset_pcb",
        split_dir=PCB_SPLIT_DIR,
        output_dir=OUTPUT_ROOT,
        split_train_ratio=0.8,
        split_val_ratio=0.1,
        split_test_ratio=0.1,
        train_windows_per_file=1,
        val_windows_per_file=2,
        test_windows_per_file=8,
    )

    ptbxl_output_dir = OUTPUT_ROOT / "ptbxl"
    ptbxl_result = run_dataset_evaluation(
        dataset_key="ptbxl",
        source_dataset_dir=WORKSPACE_ROOT / "dataset_ptb-xl",
        split_dir=PTBXL_SPLIT_DIR,
        output_dir=ptbxl_output_dir,
        split_train_ratio=0.7,
        split_val_ratio=0.15,
        split_test_ratio=0.15,
        train_windows_per_file=1,
        val_windows_per_file=1,
        test_windows_per_file=1,
    )

    legacy_jaccard_csv = write_legacy_pcb_jaccard_summary(pcb_result["rows"])

    write_json(
        OUTPUT_ROOT / "canonical_eval_info.json",
        {
            "output_root": str(OUTPUT_ROOT),
            "baseline_checkpoint": str(BASELINE_CKPT),
            "after_checkpoints": {k: str(v) for k, v in AFTER_CHECKPOINTS.items()},
            "datasets": {
                "pcb": {
                    "split_dir": str(PCB_SPLIT_DIR),
                    "summary_csv": pcb_result["summary_csv"],
                    "baseline_dir": pcb_result["baseline_dir"],
                },
                "ptbxl": {
                    "split_dir": str(PTBXL_SPLIT_DIR),
                    "summary_csv": ptbxl_result["summary_csv"],
                    "baseline_dir": ptbxl_result["baseline_dir"],
                },
            },
            "legacy_pcb_jaccard_csv": str(legacy_jaccard_csv),
        },
    )

    print(f"output_root: {OUTPUT_ROOT}")
    print(f"pcb_summary_csv: {pcb_result['summary_csv']}")
    print(f"ptbxl_summary_csv: {ptbxl_result['summary_csv']}")
    print(f"legacy_pcb_jaccard_csv: {legacy_jaccard_csv}")
    print("done: canonical fixed eval for PCB and PTB-XL completed")


if __name__ == "__main__":
    main()
