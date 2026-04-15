from pathlib import Path
from typing import Any

from .io_utils import write_json
from .reporting import plot_bar_chart, plot_histogram, summarize_values, write_markdown


def create_overlap_report(
    *,
    report_dir: str | Path,
    dataset_name: str,
    total_count: int,
    overlap_count: int,
    examples: list[str] | None = None,
    score_values: list[float] | None = None,
    extra_payload: dict[str, Any] | None = None,
    threshold_bands: dict[str, int] | None = None,
    category_breakdown: dict[str, int] | None = None,
    score_label: str = "Score",
    histogram_threshold: float | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    report_directory = Path(report_dir)
    report_directory.mkdir(parents=True, exist_ok=True)

    overlap_ratio = overlap_count / total_count if total_count else 0.0
    payload: dict[str, Any] = {
        "dataset_name": dataset_name,
        "total_count": total_count,
        "overlap_count": overlap_count,
        "unique_count": max(total_count - overlap_count, 0),
        "overlap_ratio": round(overlap_ratio, 4),
        "examples": examples or [],
    }
    if score_values:
        payload["score_summary"] = summarize_values(score_values)
    breakdown_map = category_breakdown or threshold_bands
    if category_breakdown:
        payload["category_breakdown"] = category_breakdown
    elif threshold_bands:
        payload["threshold_bands"] = threshold_bands
    if extra_payload:
        payload.update(extra_payload)

    write_json(report_directory / "summary.json", payload)

    plot_bar_chart(
        ["Overlap", "Unique"],
        [payload["overlap_count"], payload["unique_count"]],
        report_directory / "overlap_breakdown.png",
        title=f"{dataset_name} Overlap Breakdown",
        ylabel="Sample count",
    )

    if score_values:
        plot_histogram(
            score_values,
            report_directory / "score_distribution.png",
            title=f"{dataset_name} Score Distribution",
            xlabel=score_label,
            threshold=histogram_threshold,
        )

    if breakdown_map:
        plot_bar_chart(
            list(breakdown_map.keys()),
            list(breakdown_map.values()),
            report_directory / "threshold_band_breakdown.png",
            title=f"{dataset_name} Category Breakdown",
            ylabel="Sample count",
            rotation=10,
        )

    score_section = ""
    if "score_summary" in payload:
        score_summary = payload["score_summary"]
        score_section = f"""
## Score Summary

- Mean: {score_summary['mean']:.4f}
- Median: {score_summary['median']:.4f}
- P90: {score_summary['p90']:.4f}
- Min / Max: {score_summary['min']:.4f} / {score_summary['max']:.4f}
"""

    band_section = ""
    if breakdown_map:
        band_lines = "".join([f"- {label}: {count}\n" for label, count in breakdown_map.items()])
        band_section = f"""
## Category Breakdown

{band_lines}"""

    notes_section = ""
    if notes:
        note_lines = "".join([f"- {note}\n" for note in notes])
        notes_section = f"""
## Notes

{note_lines}"""

    summary_markdown = f"""# {dataset_name} Report

- Total samples: {payload['total_count']}
- Overlapping samples: {payload['overlap_count']}
- Overlap ratio: {payload['overlap_ratio']:.2%}
{score_section}
{band_section}
{notes_section}

## Examples

{"".join([f"- {example}\n" for example in payload['examples'][:10]]) if payload['examples'] else "- No overlap examples captured.\n"}
"""
    write_markdown(report_directory / "summary.md", summary_markdown)
    return payload
