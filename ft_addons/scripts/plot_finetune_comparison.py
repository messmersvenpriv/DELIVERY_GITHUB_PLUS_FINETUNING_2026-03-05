"""Create compact visual summaries from before/after finetuning metrics.

The script reads comparison_metrics.csv and exports overview plots, count plots,
and a ranked delta table for quick experiment reporting.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def find_latest_comparison_csv(workspace_root: Path) -> Path:
    """Return the newest comparison CSV from models_local run folders."""
    candidates = list(workspace_root.glob("models_local/*/comparison_metrics.csv"))
    if not candidates:
        raise FileNotFoundError("No comparison_metrics.csv found under models_local/*/")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_comparison_df(csv_path: Path) -> pd.DataFrame:
    """Load and validate the comparison CSV format."""
    df = pd.read_csv(csv_path)
    required_cols = {"metric", "before", "after", "delta"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV is missing required columns: {required_cols}")
    return df


def metric_value(df: pd.DataFrame, metric_name: str):
    """Fetch before/after values for a metric or return (None, None)."""
    row = df[df["metric"] == metric_name]
    if row.empty:
        return None, None
    return float(row.iloc[0]["before"]), float(row.iloc[0]["after"])


def create_plot(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create a score and loss overview plot for before/after comparison."""
    f1_metric_names = [
        "test_jaccard",
        "tolerance_5ms_f1_onset_global",
        "tolerance_5ms_f1_offset_global",
        "tolerance_10ms_f1_onset_global",
        "tolerance_10ms_f1_offset_global",
        "tolerance_40ms_f1_onset_global",
        "tolerance_40ms_f1_offset_global",
        "tolerance_150ms_f1_onset_global",
        "tolerance_150ms_f1_offset_global",
    ]

    labels = []
    before_vals = []
    after_vals = []
    for name in f1_metric_names:
        before, after = metric_value(df, name)
        if before is not None and after is not None:
            labels.append(name.replace("_global", ""))
            before_vals.append(before)
            after_vals.append(after)

    loss_before, loss_after = metric_value(df, "test_loss_epoch")

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    x = list(range(len(labels)))
    width = 0.38
    axes[0].bar([i - width / 2 for i in x], before_vals, width=width, label="before", color="#4C78A8")
    axes[0].bar([i + width / 2 for i in x], after_vals, width=width, label="after", color="#F58518")
    axes[0].set_title("Fine-tuning Performance (Jaccard + F1)")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    if loss_before is not None and loss_after is not None:
        axes[1].bar(["before", "after"], [loss_before, loss_after], color=["#4C78A8", "#F58518"])
        axes[1].set_title("Test Loss (log scale)")
        axes[1].set_ylabel("test_loss_epoch")
        axes[1].set_yscale("log")
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "test_loss_epoch not found", ha="center", va="center")
        axes[1].set_axis_off()

    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "comparison_overview.png"
    plt.savefig(plot_path, dpi=160)
    plt.close(fig)
    return plot_path


def create_top_delta_table(df: pd.DataFrame, output_dir: Path, top_n: int = 15) -> Path:
    """Export the top-N metrics with highest absolute change."""
    numeric_df = df.copy()
    numeric_df["abs_delta"] = numeric_df["delta"].abs()
    top_df = numeric_df.sort_values("abs_delta", ascending=False).head(top_n)
    out_path = output_dir / "comparison_top_deltas.csv"
    top_df.to_csv(out_path, index=False)
    return out_path


def create_count_plot(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create TP/FP/FN count comparison plots for onset and offset."""
    tolerances = ["5ms", "10ms", "40ms", "150ms"]
    groups = ["tp", "fp", "fn"]
    targets = ["onset", "offset"]

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    for ax_idx, target in enumerate(targets):
        labels = []
        before_vals = []
        after_vals = []

        for tol in tolerances:
            for grp in groups:
                metric_name = f"tolerance_{tol}_{grp}_{target}_global"
                before, after = metric_value(df, metric_name)
                if before is None or after is None:
                    continue
                labels.append(f"{tol}_{grp}")
                before_vals.append(before)
                after_vals.append(after)

        x = list(range(len(labels)))
        width = 0.38
        axes[ax_idx].bar([i - width / 2 for i in x], before_vals, width=width, label="before", color="#4C78A8")
        axes[ax_idx].bar([i + width / 2 for i in x], after_vals, width=width, label="after", color="#F58518")
        axes[ax_idx].set_title(f"Count Metrics ({target})")
        axes[ax_idx].set_ylabel("Count")
        axes[ax_idx].grid(axis="y", alpha=0.3)
        axes[ax_idx].legend()
        axes[ax_idx].set_xticks(x)
        axes[ax_idx].set_xticklabels(labels, rotation=30, ha="right")

    axes[-1].set_xlabel("Tolerance and count type")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "comparison_counts.png"
    plt.savefig(plot_path, dpi=160)
    plt.close(fig)
    return plot_path


def main() -> None:
    """CLI entry point for finetuning comparison visualization."""
    parser = argparse.ArgumentParser(description="Create compact before/after plots from comparison_metrics.csv")
    parser.add_argument("--comparison-csv", type=str, default=None, help="Path to comparison_metrics.csv")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for generated plots/tables")
    args = parser.parse_args()

    workspace_root = Path(__file__).resolve().parents[1]

    if args.comparison_csv is None:
        csv_path = find_latest_comparison_csv(workspace_root)
    else:
        csv_path = Path(args.comparison_csv)
        if not csv_path.is_absolute():
            csv_path = workspace_root / csv_path

    if args.output_dir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = workspace_root / output_dir

    df = load_comparison_df(csv_path)
    plot_path = create_plot(df, output_dir)
    count_plot_path = create_count_plot(df, output_dir)
    delta_table_path = create_top_delta_table(df, output_dir)

    print(f"comparison_csv: {csv_path}")
    print(f"plot_saved: {plot_path}")
    print(f"count_plot_saved: {count_plot_path}")
    print(f"top_deltas_saved: {delta_table_path}")


if __name__ == "__main__":
    main()
