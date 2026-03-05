import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from model.model import UNET_1D


LABEL_COLS = ["P-wave", "P-peak", "QRS-complex", "R-peak", "T-wave", "T-peak"]
PEAK_COLS = ["P-peak", "R-peak", "T-peak"]
PHASE_COLS = ["P-wave", "QRS-complex", "T-wave"]


def _safe_sort_key(path: Path):
    stem = path.stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def find_checkpoint(user_checkpoint: str | None) -> Path:
    if user_checkpoint:
        checkpoint = Path(user_checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        if checkpoint.exists():
            return checkpoint
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    ckpt_dir = ROOT / "ft_addons" / "ckpt"
    if ckpt_dir.exists():
        local_ckpts = list(ckpt_dir.glob("*.ckpt"))
        if local_ckpts:
            return max(local_ckpts, key=lambda p: p.stat().st_mtime)

    workspace_root = ROOT.parent
    candidates = list(workspace_root.glob("models_local/*/checkpoints/best.ckpt"))
    if not candidates:
        raise FileNotFoundError("No suitable checkpoint found.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_model(checkpoint_path: Path, use_nms: bool, nms_window_size: int) -> UNET_1D:
    model = UNET_1D.load_from_checkpoint(str(checkpoint_path), map_location="cpu")
    model.eval()
    model.config = {
        "use_nms": use_nms,
        "nms_window_size": nms_window_size,
        "feature_names": LABEL_COLS,
        "data_cols": ["V5"],
    }
    return model


def predict_signal_sequence(model: UNET_1D, signal: np.ndarray, window_size: int = 512, stride: int = 128) -> np.ndarray:
    signal = signal.astype(np.float32)
    length = len(signal)

    sum_pred = np.zeros((len(LABEL_COLS), length), dtype=np.float32)
    sum_count = np.zeros((length,), dtype=np.float32)

    if length < window_size:
        padded = np.pad(signal, (0, window_size - length), mode="edge")
        windows = [(0, window_size, padded)]
    else:
        starts = list(range(0, length - window_size + 1, stride))
        if starts[-1] != length - window_size:
            starts.append(length - window_size)
        windows = [(start, start + window_size, signal[start : start + window_size]) for start in starts]

    with torch.no_grad():
        for start, end, window in windows:
            x = torch.from_numpy(window).view(1, 1, -1)
            logits = model(x)
            prob = torch.sigmoid(logits)
            processed = model.postprocess_prediction(prob).detach().cpu().numpy()[0]

            valid_len = min(end, length) - start
            sum_pred[:, start : start + valid_len] += processed[:, :valid_len]
            sum_count[start : start + valid_len] += 1.0

    sum_count[sum_count == 0] = 1.0
    avg_pred = sum_pred / sum_count[np.newaxis, :]
    return (avg_pred >= 0.5).astype(np.int32)


def onset_offset_indices(binary_series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(binary_series.astype(np.int32), (1, 1), mode="constant", constant_values=0)
    diff = np.diff(padded)
    onsets = np.where(diff == 1)[0]
    offsets = np.where(diff == -1)[0] - 1
    return onsets, offsets


def to_segments(binary_series: np.ndarray) -> list[tuple[int, int]]:
    onsets, offsets = onset_offset_indices(binary_series)
    count = min(len(onsets), len(offsets))
    segments = []
    for i in range(count):
        start = int(onsets[i])
        width = int(offsets[i] - onsets[i] + 1)
        if width > 0:
            segments.append((start, width))
    return segments


def plot_rejected_example(signal: np.ndarray, gt: np.ndarray, pred: np.ndarray, file_label: str, out_path: Path) -> None:
    method_colors = {"GT": "#1f77b4", "AI": "#ff7f0e"}
    peak_markers = {"P-peak": "o", "R-peak": "s", "T-peak": "^"}

    fig, axes = plt.subplots(4, 1, figsize=(18, 10), sharex=True, gridspec_kw={"height_ratios": [4.5, 1.2, 1.2, 1.2]})

    x = np.arange(len(signal))
    ax0 = axes[0]
    ax0.plot(x, signal, color="black", linewidth=1)
    ax0.set_title(f"Rejected Segment {file_label}: GT vs AI Fiducials")
    ax0.set_ylabel("V5")
    ax0.grid(alpha=0.3)

    for peak_name in PEAK_COLS:
        idx = LABEL_COLS.index(peak_name)
        gt_idx = np.where(gt[idx] > 0)[0]
        ai_idx = np.where(pred[idx] > 0)[0]
        marker = peak_markers[peak_name]

        if gt_idx.size > 0:
            ax0.scatter(
                gt_idx,
                signal[gt_idx],
                s=36,
                marker=marker,
                color=method_colors["GT"],
                edgecolors="white",
                linewidths=0.5,
                alpha=0.95,
            )
        if ai_idx.size > 0:
            ax0.scatter(
                ai_idx,
                signal[ai_idx],
                s=36,
                marker=marker,
                color=method_colors["AI"],
                edgecolors="black",
                linewidths=0.3,
                alpha=0.9,
            )

    method_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=method_colors["GT"], markeredgecolor="white", markersize=8, label="GT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=method_colors["AI"], markeredgecolor="black", markersize=8, label="AI"),
    ]
    peak_handles = [
        Line2D([0], [0], marker=peak_markers[name], color="black", linestyle="None", markersize=7, label=name)
        for name in PEAK_COLS
    ]
    onoff_handles = [
        Line2D([0], [0], marker="^", color="black", linestyle="None", markersize=6, label="Onset"),
        Line2D([0], [0], marker="v", color="black", linestyle="None", markersize=6, label="Offset"),
    ]
    ax0.legend(handles=method_handles + peak_handles + onoff_handles, loc="upper right", ncol=4, fontsize=8)

    for row, phase_name in enumerate(PHASE_COLS, start=1):
        ax = axes[row]
        phase_idx = LABEL_COLS.index(phase_name)
        gt_bin = gt[phase_idx]
        ai_bin = pred[phase_idx]

        gt_segments = to_segments(gt_bin)
        ai_segments = to_segments(ai_bin)

        if gt_segments:
            ax.broken_barh(gt_segments, (0.58, 0.28), facecolors=method_colors["GT"], alpha=0.35)
        if ai_segments:
            ax.broken_barh(ai_segments, (0.14, 0.28), facecolors=method_colors["AI"], alpha=0.35)

        gt_on, gt_off = onset_offset_indices(gt_bin)
        ai_on, ai_off = onset_offset_indices(ai_bin)

        if gt_on.size > 0:
            ax.scatter(gt_on, np.full(gt_on.shape, 0.78), marker="^", s=30, color=method_colors["GT"], linewidths=0.4)
        if gt_off.size > 0:
            ax.scatter(gt_off, np.full(gt_off.shape, 0.66), marker="v", s=30, color=method_colors["GT"], linewidths=0.4)
        if ai_on.size > 0:
            ax.scatter(ai_on, np.full(ai_on.shape, 0.34), marker="^", s=30, color=method_colors["AI"], linewidths=0.4)
        if ai_off.size > 0:
            ax.scatter(ai_off, np.full(ai_off.shape, 0.22), marker="v", s=30, color=method_colors["AI"], linewidths=0.4)

        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.28, 0.72])
        ax.set_yticklabels(["AI", "GT"])
        ax.set_ylabel(phase_name)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Sample")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 10 rejected-segment GT-vs-AI phase/fiducial plots with the latest model.")
    parser.add_argument("--input-dir", type=str, default=None, help="Folder containing rejected CSV files.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path. Default prefers ft_addons/ckpt/best_full.ckpt.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder for plots and annotated CSV files.")
    parser.add_argument("--max-files", type=int, default=10)
    parser.add_argument("--use-nms", action="store_true", default=True)
    parser.add_argument("--nms-window-size", type=int, default=100)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    args = parser.parse_args()

    if args.input_dir is None:
        input_dir = ROOT.parent / "dataset_pcb" / "rejected (1)" / "csv"
    else:
        input_dir = Path(args.input_dir)
        if not input_dir.is_absolute():
            input_dir = ROOT / input_dir

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    checkpoint_path = find_checkpoint(args.checkpoint)
    model = load_model(checkpoint_path, use_nms=args.use_nms, nms_window_size=args.nms_window_size)

    if args.output_dir is None:
        output_dir = ROOT / "ft_addons" / "rejected_examples_latest"
    else:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir

    plot_dir = output_dir / "plots"
    annotated_dir = output_dir / "annotated_csv"
    plot_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"), key=_safe_sort_key)
    if not csv_files:
        raise RuntimeError(f"No CSV files found in: {input_dir}")

    selected = csv_files[: max(1, args.max_files)]
    summary_rows = []

    for csv_file in selected:
        df = pd.read_csv(csv_file)
        required = ["V5", *LABEL_COLS]
        missing = [col for col in required if col not in df.columns]
        if missing:
            print(f"Skipping {csv_file.name}: missing columns {missing}")
            continue

        signal = df["V5"].to_numpy(dtype=np.float32)
        gt = df[LABEL_COLS].to_numpy(dtype=np.int32).T
        pred = predict_signal_sequence(model, signal, window_size=args.window_size, stride=args.stride)

        out_df = df.copy()
        for i, label in enumerate(LABEL_COLS):
            out_df[f"pred_{label}"] = pred[i]
        out_df.to_csv(annotated_dir / csv_file.name, index=False)

        out_plot = plot_dir / f"{csv_file.stem}_gt_ai_phases.png"
        plot_rejected_example(signal, gt, pred, csv_file.stem, out_plot)

        summary_rows.append(
            {
                "file": csv_file.name,
                "plot": str(out_plot.relative_to(output_dir)),
                "annotated_csv": str((annotated_dir / csv_file.name).relative_to(output_dir)),
                "n_samples": int(len(signal)),
            }
        )

    summary = {
        "checkpoint": str(checkpoint_path),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "n_selected_files": len(summary_rows),
        "files": summary_rows,
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"checkpoint: {checkpoint_path}")
    print(f"input_dir: {input_dir}")
    print(f"output_dir: {output_dir}")
    print(f"plots_dir: {plot_dir}")
    print(f"annotated_csv_dir: {annotated_dir}")
    print(f"selected_files: {len(summary_rows)}")


if __name__ == "__main__":
    main()
