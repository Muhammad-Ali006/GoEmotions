"""Collect saved metrics into one comparison table and chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, METRICS_DIR

DISPLAY_COLUMNS = [
    "representation",
    "split",
    "threshold_policy",
    "macro_f1",
    "micro_f1",
    "weighted_f1",
    "subset_accuracy",
    "hamming_loss",
]


def load_metrics(metrics_dir: Path = METRICS_DIR) -> pd.DataFrame:
    """Read every experiment JSON file into one frame."""
    rows = []
    for path in sorted(metrics_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source_file"] = path.name
        rows.append(payload)

    if not rows:
        raise FileNotFoundError(
            f"No metric files found in {metrics_dir}. Run an experiment first."
        )

    return pd.DataFrame(rows)


def plot_test_macro_f1(frame: pd.DataFrame, output_path: Path) -> None:
    """Grouped bar chart of default versus tuned test macro-F1."""
    test = frame.loc[frame["split"] == "test"]
    if test.empty:
        return

    pivot = (
        test.pivot(
            index="representation",
            columns="threshold_policy",
            values="macro_f1",
        )
        .reindex(columns=["default", "tuned"])
        .dropna(how="all")
        .sort_values(by="tuned")
    )

    ax = pivot.plot.barh(
        figsize=(9, max(3, 0.7 * len(pivot))),
        color=["#8DA0CB", "#4C72B0"],
    )
    ax.set_xlabel("Macro-F1 on the test split")
    ax.set_ylabel("")
    ax.set_xlim(0.0, 1.0)
    ax.set_title("Representation comparison (higher is better)")
    ax.legend(title="Threshold policy")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(output_path, dpi=150)
    plt.close(ax.figure)


def main() -> None:
    frame = load_metrics()
    frame = frame.sort_values(
        ["split", "threshold_policy", "macro_f1"],
        ascending=[True, True, False],
    )

    table_path = METRICS_DIR / "model_comparison.csv"
    frame.to_csv(table_path, index=False)

    chart_path = FIGURES_DIR / "model_comparison_macro_f1.png"
    plot_test_macro_f1(frame, chart_path)

    print(frame[DISPLAY_COLUMNS].to_string(index=False))
    print(f"\nSaved table: {table_path}")
    if chart_path.exists():
        print(f"Saved chart: {chart_path}")


if __name__ == "__main__":
    main()
