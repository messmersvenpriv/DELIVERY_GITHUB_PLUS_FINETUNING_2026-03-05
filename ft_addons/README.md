# Finetuning Additions Overview

This folder extends the original repository structure with curated artifacts that are relevant for reporting the finetuning progression.

## Included content

### 1) `plots/`
Contains histogram plots for the three finetuning stages:
- `s1_simple`
- `s2_quick`
- `s3_full`

Each stage folder now includes:
- PCB before/after histograms (`pcb_before_*`, `pcb_after_*`)
- PTB-XL before/after histograms (`ptbxl_*` subfolders)

Additional grouped views were added for easier interpretation:
- `original_model_performance/`
	- run-specific `before` artifacts grouped per stage (`s1_simple`, `s2_quick`, `s3_full`)
- `after_finetuning_per_run/`
	- run-specific `after` artifacts grouped per stage (`s1_simple`, `s2_quick`, `s3_full`)
- `canonical_fixed_eval/`
	- fixed split + fixed eval settings across all stages
	- contains one shared baseline (`original_model/baseline_test`) and stage-wise after results (`after_finetuning_per_run/*/after_test`)
	- includes `canonical_jaccard_summary.csv` for directly comparable Jaccard values
	- includes `pcb_jaccard_loss_summary.csv` and `ptbxl/ptbxl_jaccard_loss_summary.csv` for Jaccard+Loss comparison
	- delivery-cleaned structure: each `baseline_test` / `after_test` keeps only core files (`computed_metrics_histogram_tol_5ms.png`, `test_metrics.json`, plus `comparison_metrics.csv/.json` where available)
	- all additional histogram tolerances and detailed per-category metrics were moved to `canonical_fixed_eval/investigations/` with mirrored subfolder paths

Important:
- `before` means baseline evaluation of the corresponding run setup, not automatically identical image files across all runs.
- Even when using the same base checkpoint, `before` plots can differ because evaluation settings/splits/windows can differ between runs.
- In `canonical_fixed_eval`, this is controlled by enforcing one identical split and one identical evaluation configuration for all runs.

### 2) `scripts/`
Contains the finetuning-related scripts used in this workflow:
- `finetune_compare.py`
- `mainprogram_exact_before_after.py`
- `plot_finetune_comparison.py`
- `ptbxl_v5_old_model_eval.py`
- `retest_multisegment_compare.py`
- `build_canonical_fixed_eval.py`

### 3) `ckpt/`
Contains the latest best checkpoint from the balanced full run:
- `finetuned_20260305.ckpt`

### 4) `rejected_examples_latest/`
Contains 10 rejected-segment examples generated with the latest checkpoint:
- `plots/*.png` (GT vs AI with main fiducials and phase/on-off rows)
- `annotated_csv/*.csv` (original GT plus predicted label columns)
- `summary.json` (source files, checkpoint, output metadata)

## Notes

- The base directory `DELIVERY_GITHUB_PLUS_FINETUNING_2026-03-05` is built from the referenced GitHub repository structure.
- Folder and file names were shortened intentionally to avoid Windows path-length issues during Git operations.
