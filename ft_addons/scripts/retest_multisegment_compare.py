"""Re-run a multi-segment before/after comparison for a completed finetune run.

This utility evaluates baseline and finetuned checkpoints with deterministic
multi-window settings and stores a fresh comparison artifact set.
"""

from pathlib import Path
from datetime import datetime
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from training.finetune_compare import (
    load_yaml_config,
    build_datamodule,
    load_pretrained_model,
    evaluate_model,
    save_comparison,
)


def main() -> None:
    """Evaluate baseline vs. finetuned checkpoints with multi-segment settings."""
    root = Path("c:/RnD/HKA_EKG_Signalverarbeitung-main/HKA_EKG_Signalverarbeitung-main")
    config = load_yaml_config(root / "config" / "config_finetune_pcb_2026_03_03_new.yaml")

    run_dir = root / "models_local" / "finetune_pcb_local_2026_03_03_new_2026-03-03_11-25-45"
    new_eval_dir = run_dir / f"multisegment_test_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    new_eval_dir.mkdir(parents=True, exist_ok=True)

    baseline_ckpt = Path(config["pretrained_checkpoint"])
    finetuned_ckpt = run_dir / "checkpoints" / "best.ckpt"

    config["val_windows_per_file"] = 2
    config["test_windows_per_file"] = 8
    config["deterministic_eval_windows"] = True
    config["save_test_plots"] = False

    dm = build_datamodule(config)

    baseline_model = load_pretrained_model(config, baseline_ckpt)
    baseline_metrics = evaluate_model(baseline_model, dm, new_eval_dir / "baseline_test")

    finetuned_model = load_pretrained_model(config, finetuned_ckpt)
    finetuned_metrics = evaluate_model(finetuned_model, dm, new_eval_dir / "finetuned_test")

    save_comparison(new_eval_dir, baseline_metrics, finetuned_metrics)

    with (new_eval_dir / "eval_info.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "baseline_checkpoint": str(baseline_ckpt),
                "finetuned_checkpoint": str(finetuned_ckpt),
                "test_windows_per_file": 8,
                "deterministic_eval_windows": True,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Done. Multi-segment eval dir: {new_eval_dir}")


if __name__ == "__main__":
    main()
