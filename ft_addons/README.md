# Finetuning Additions Overview

This folder extends the original repository structure with curated artifacts that are relevant for reporting the finetuning progression.

## Included content

### 1) `plots/`
Contains histogram plots for the three finetuning stages:
- `s1_simple`
- `s2_quick`
- `s3_full`

### 2) `scripts/`
Contains the finetuning-related scripts used in this workflow:
- `finetune_compare.py`
- `mainprogram_exact_before_after.py`
- `plot_finetune_comparison.py`
- `ptbxl_v5_old_model_eval.py`
- `retest_multisegment_compare.py`

### 3) `ckpt/`
Contains the latest best checkpoint from the balanced full run:
- `best_full.ckpt`

## Notes

- The base directory `DELIVERY_GITHUB_PLUS_FINETUNING_2026-03-05` is built from the referenced GitHub repository structure.
- Folder and file names were shortened intentionally to avoid Windows path-length issues during Git operations.
