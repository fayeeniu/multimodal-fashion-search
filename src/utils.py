import json
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .constants import ValidationIssue, FATAL_ISSUES


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def compute_recall_at_k(retrieved: np.ndarray, ground_truth_idx: int, k: int) -> int:
    return int(ground_truth_idx in retrieved[:k])


def normalise_array(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def get_invalid_indices(issues: Dict[ValidationIssue, List[int]]) -> set:
    invalid: set = set()
    for issue in FATAL_ISSUES:
        invalid.update(issues.get(issue, []))
    return invalid


def show_image_grid(
    images: list,
    titles: Optional[List[str]] = None,
    cols: int = 5,
    figsize: Tuple[int, int] = (15, 3),
    dpi: int = 100,
) -> None:
    n = len(images)
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=figsize, dpi=dpi)
    axes = np.array(axes).flatten()
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(images[i])
            if titles:
                ax.set_title(str(titles[i])[:50], fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_metric_bars(
    results: Dict[str, Dict[str, float]],
    title: str = "Recall@K — all retrieval methods",
    dpi: int = 100,
) -> None:
    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())
    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(11, 5), dpi=dpi)
    for i, method in enumerate(methods):
        vals = [results[method].get(m, 0.0) for m in metrics]
        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=method)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.18)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def print_validation_report(
    issues: Dict[ValidationIssue, List[int]], total: int
) -> None:
    all_invalid = set()
    for idxs in issues.values():
        all_invalid.update(idxs)

    print(f"\nValidation report  ({total:,} records total)")
    print("─" * 52)
    for issue, idxs in issues.items():
        if idxs:
            print(f"  {issue.value:<32} {len(idxs):>6,}  ({100 * len(idxs) / total:.2f}%)")
    print("─" * 52)
    n_bad = len(all_invalid)
    print(f"  {'records with any fatal issue':<32} {n_bad:>6,}  ({100 * n_bad / total:.2f}%)")
    print(f"  {'clean records':<32} {total - n_bad:>6,}  ({100 * (total - n_bad) / total:.2f}%)")
    print()


def print_results_table(results: Dict[str, Dict[str, float]]) -> None:
    methods = list(results.keys())
    metrics = list(next(iter(results.values())).keys())

    col_w = 14
    header = f"{'method':<22}" + "".join(f"{m:>{col_w}}" for m in metrics)
    print("\nFinal Recall@K Results")
    print("─" * len(header))
    print(header)
    print("─" * len(header))
    for method in methods:
        row = f"{method:<22}" + "".join(
            f"{results[method].get(m, 0.0):>{col_w}.4f}" for m in metrics
        )
        print(row)
    print("─" * len(header))
    print()


def save_json(data: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)
