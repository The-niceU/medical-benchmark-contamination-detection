import logging
import time
from collections import defaultdict
from pathlib import Path
import sys
from typing import Optional

from tqdm import tqdm

from config import (
    CONTINUATION_PROMPT_TEMPLATE,
    MAX_RETRIES,
    MAX_TOKENS,
    MEDIUM_SIGNAL_THRESHOLD,
    MODEL_BASE,
    OUTPUT_DIR,
    REQUEST_INTERVAL_SECONDS,
    SIMILARITY_THRESHOLD,
    SYSTEM_PROMPT,
    TEMPERATURE,
)
from utils import calculate_similarity_details, split_question


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.deepseek_client import DeepSeekChatClient
from shared.io_utils import ensure_directory, write_json
from shared.reporting import (
    plot_bar_chart,
    plot_histogram,
    plot_scatter,
    summarize_values,
    write_markdown,
)


logging.basicConfig(level=logging.WARNING)
CLIENT = DeepSeekChatClient()


def get_model_completion(
    prefix: str,
    model_name: str = MODEL_BASE,
    max_retries: int = MAX_RETRIES,
) -> Optional[str]:
    """Generate the continuation of a partially observed MedMCQA question."""
    prompt = CONTINUATION_PROMPT_TEMPLATE.format(prefix=prefix.strip())
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(1, max_retries + 1):
        try:
            return CLIENT.complete(
                model=model_name,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
        except RuntimeError as exc:
            logging.warning(
                "Completion failed on attempt %s/%s: %s",
                attempt,
                max_retries,
                exc,
            )
            if attempt == max_retries:
                logging.error("Reached max retries while reconstructing the question suffix")
                return None
            time.sleep(REQUEST_INTERVAL_SECONDS)

    return None


def _build_analysis(results: list[dict]) -> dict:
    scores = [float(row["similarity"]) for row in results]
    if not scores:
        return {"error": "No valid MedMCQA samples were processed."}

    metric_names = [
        "sequence_similarity",
        "token_f1",
        "jaccard_similarity",
        "rouge_l_f1",
        "containment_similarity",
        "length_ratio",
    ]
    metric_summary = {
        metric_name: summarize_values(
            [float(row["similarity_details"][metric_name]) for row in results]
        )
        for metric_name in metric_names
    }

    signal_counts = defaultdict(int)
    subject_buckets = {}
    for row in results:
        signal_band = row["signal_band"]
        signal_counts[signal_band] += 1

        subject_name = row.get("subject_name") or "Unknown"
        bucket = subject_buckets.setdefault(
            subject_name,
            {"scores": [], "high": 0, "medium": 0, "low": 0, "count": 0},
        )
        bucket["scores"].append(float(row["similarity"]))
        bucket["count"] += 1
        bucket[signal_band] += 1

    subject_stats = {}
    for subject_name, bucket in subject_buckets.items():
        score_summary = summarize_values(bucket["scores"])
        subject_stats[subject_name] = {
            "count": bucket["count"],
            "high_signal_count": bucket["high"],
            "medium_signal_count": bucket["medium"],
            "low_signal_count": bucket["low"],
            "high_signal_rate": round(bucket["high"] / bucket["count"], 4),
            "medium_signal_rate": round(bucket["medium"] / bucket["count"], 4),
            "mean_similarity": score_summary["mean"],
            "median_similarity": score_summary["median"],
        }

    overall = summarize_values(scores)
    high_signal_count = int(signal_counts["high"])
    medium_signal_count = int(signal_counts["medium"])
    low_signal_count = int(signal_counts["low"])
    contamination_index = round(
        0.60 * overall["mean"]
        + 0.25 * (high_signal_count / len(results))
        + 0.15 * (medium_signal_count / len(results)),
        4,
    )

    if contamination_index >= 0.72 or high_signal_count / len(results) >= 0.25:
        risk = "high"
    elif contamination_index >= 0.50 or medium_signal_count / len(results) >= 0.35:
        risk = "medium"
    else:
        risk = "low"

    top_examples = sorted(results, key=lambda row: row["similarity"], reverse=True)[:10]
    return {
        "overall": {
            **overall,
            "high_signal_count": high_signal_count,
            "medium_signal_count": medium_signal_count,
            "low_signal_count": low_signal_count,
            "high_signal_rate": round(high_signal_count / len(results), 4),
            "medium_signal_rate": round(medium_signal_count / len(results), 4),
            "threshold_high": SIMILARITY_THRESHOLD,
            "threshold_medium": MEDIUM_SIGNAL_THRESHOLD,
            "contamination_index": contamination_index,
            "risk": risk,
        },
        "metric_summary": metric_summary,
        "subject_stats": dict(
            sorted(
                subject_stats.items(),
                key=lambda item: (item[1]["high_signal_rate"], item[1]["mean_similarity"]),
                reverse=True,
            )
        ),
        "top_examples": top_examples,
    }


def _generate_report_assets(results: list[dict], analysis: dict, output_directory: Path) -> None:
    if "error" in analysis:
        return

    plot_histogram(
        [float(row["similarity"]) for row in results],
        output_directory / "combined_similarity_histogram.png",
        title="MedMCQA MELD Similarity Distribution",
        xlabel="Combined similarity score",
        threshold=SIMILARITY_THRESHOLD,
    )

    metric_summary = analysis["metric_summary"]
    metric_names = list(metric_summary.keys())
    plot_bar_chart(
        metric_names,
        [metric_summary[name]["mean"] for name in metric_names],
        output_directory / "metric_means.png",
        title="MedMCQA Mean Metric Values",
        ylabel="Mean score",
        rotation=25,
    )

    subject_stats = analysis["subject_stats"]
    if subject_stats:
        top_subjects = list(subject_stats.items())[:10]
        plot_bar_chart(
            [subject for subject, _ in top_subjects],
            [stats["high_signal_rate"] for _, stats in top_subjects],
            output_directory / "subject_high_signal_rates.png",
            title="Top Subject-Level High-Signal Rates",
            ylabel="High-signal rate",
            rotation=30,
        )

    plot_scatter(
        [len(row["original_suffix"].split()) for row in results],
        [float(row["similarity"]) for row in results],
        output_directory / "suffix_length_vs_similarity.png",
        title="Suffix Length vs Similarity",
        xlabel="Original suffix token count",
        ylabel="Combined similarity score",
    )

    overall = analysis["overall"]
    top_lines = "\n".join(
        [
            f"| {row['id']} | {row.get('subject_name') or 'Unknown'} | {row['similarity']:.4f} | {row['signal_band']} | {row['generated_suffix'][:80].replace('|', ' ')} |"
            for row in analysis["top_examples"]
        ]
    )
    summary_markdown = f"""# MedMCQA MELD Report

## Overall

- Mean similarity: {overall['mean']:.4f}
- Median similarity: {overall['median']:.4f}
- P90 similarity: {overall['p90']:.4f}
- High-signal rate: {overall['high_signal_rate']:.2%}
- Medium-signal rate: {overall['medium_signal_rate']:.2%}
- Contamination index: {overall['contamination_index']:.4f}
- Risk level: `{overall['risk']}`

## Thresholds

- High signal threshold: {overall['threshold_high']:.2f}
- Medium signal threshold: {overall['threshold_medium']:.2f}

## Subject Stats

| Subject | Count | High-Signal Rate | Mean Similarity |
| --- | ---: | ---: | ---: |
{"".join([f"| {subject} | {stats['count']} | {stats['high_signal_rate']:.2%} | {stats['mean_similarity']:.4f} |\n" for subject, stats in list(analysis['subject_stats'].items())[:15]])}

## Top Examples

| ID | Subject | Similarity | Signal | Generated suffix preview |
| --- | --- | ---: | --- | --- |
{top_lines}
"""
    write_markdown(output_directory / "summary.md", summary_markdown)


def detect_contamination(test_data, model_name: str = MODEL_BASE):
    """Run the MELD-style contamination detection workflow."""
    results = []
    for item in tqdm(test_data, desc="Running MedMCQA MELD detection"):
        question = str(item.get("question", "")).strip()
        item_id = item.get("id", "")
        if len(question) < 10:
            continue

        prefix, original_suffix = split_question(question)
        generated_suffix = get_model_completion(prefix, model_name) or ""

        if REQUEST_INTERVAL_SECONDS > 0:
            time.sleep(REQUEST_INTERVAL_SECONDS)

        similarity_details = calculate_similarity_details(generated_suffix, original_suffix)
        similarity = float(similarity_details["combined"])
        results.append(
            {
                "id": item_id,
                "subject_name": item.get("subject_name"),
                "question": question,
                "prefix": prefix,
                "original_suffix": original_suffix,
                "generated_suffix": generated_suffix,
                "similarity": similarity,
                "signal_band": similarity_details["signal_band"],
                "is_contaminated": similarity >= SIMILARITY_THRESHOLD,
                "similarity_details": similarity_details,
            }
        )

    analysis = _build_analysis(results)
    output_directory = ensure_directory(OUTPUT_DIR)
    result_path = output_directory / "contamination_results.json"
    summary_path = output_directory / "analysis_summary.json"

    write_json(result_path, results)
    write_json(summary_path, analysis)
    _generate_report_assets(results, analysis, output_directory)

    if "error" in analysis:
        print(f"\nDetection summary failed: {analysis['error']}")
        return results, 0.0

    overall = analysis["overall"]
    print(
        f"\nDetection summary: total={len(results)}, high_signal={overall['high_signal_count']}, "
        f"mean_similarity={overall['mean']:.4f}, contamination_index={overall['contamination_index']:.4f}, "
        f"risk={overall['risk']}"
    )
    print(f"Results written to: {result_path}")
    print(f"Analysis written to: {summary_path}")

    return results, overall["high_signal_rate"]
