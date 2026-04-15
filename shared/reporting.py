from collections import Counter
from pathlib import Path
import statistics
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "primary": "#1f4e79",
    "accent": "#d97706",
    "success": "#15803d",
    "warning": "#b45309",
    "danger": "#b91c1c",
    "muted": "#94a3b8",
}


def summarize_values(values: Iterable[float]) -> dict:
    series = [float(value) for value in values]
    if not series:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
            "p90": 0.0,
        }

    sorted_values = sorted(series)
    p90_index = min(len(sorted_values) - 1, round((len(sorted_values) - 1) * 0.9))
    return {
        "count": len(series),
        "mean": round(statistics.fmean(series), 4),
        "median": round(statistics.median(series), 4),
        "min": round(sorted_values[0], 4),
        "max": round(sorted_values[-1], 4),
        "std": round(statistics.pstdev(series), 4) if len(series) > 1 else 0.0,
        "p90": round(sorted_values[p90_index], 4),
    }


def write_markdown(path: str | Path, text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def plot_histogram(
    values: Iterable[float],
    output_path: str | Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str = "Count",
    bins: int = 20,
    threshold: float | None = None,
) -> None:
    series = [float(value) for value in values]
    if not series:
        return

    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=bins, color=COLORS["primary"], edgecolor="white", alpha=0.9)
    if threshold is not None:
        plt.axvline(threshold, color=COLORS["danger"], linestyle="--", linewidth=2)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_bar_chart(
    labels: list[str],
    values: list[float],
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    color: str | None = None,
    rotation: int = 0,
) -> None:
    if not labels or not values:
        return

    plt.figure(figsize=(max(8, len(labels) * 0.9), 5))
    bars = plt.bar(labels, values, color=color or COLORS["primary"])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation, ha="right" if rotation else "center")
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}" if isinstance(value, float) else str(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_stacked_bar_chart(
    categories: list[str],
    series_map: dict[str, list[float]],
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    if not categories or not series_map:
        return

    plt.figure(figsize=(max(8, len(categories) * 1.0), 5))
    bottoms = [0.0] * len(categories)
    palette = [COLORS["success"], COLORS["accent"], COLORS["muted"], COLORS["danger"]]

    for index, (series_name, values) in enumerate(series_map.items()):
        plt.bar(
            categories,
            values,
            bottom=bottoms,
            label=series_name,
            color=palette[index % len(palette)],
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

    plt.title(title)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_scatter(
    x_values: Iterable[float],
    y_values: Iterable[float],
    output_path: str | Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    xs = [float(value) for value in x_values]
    ys = [float(value) for value in y_values]
    if not xs or not ys:
        return

    plt.figure(figsize=(7, 5))
    plt.scatter(xs, ys, color=COLORS["primary"], alpha=0.65, edgecolors="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def label_counts(labels: Iterable[str]) -> dict[str, int]:
    return dict(Counter(labels))
