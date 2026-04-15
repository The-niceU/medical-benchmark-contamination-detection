from collections import defaultdict
from pathlib import Path
import sys
from typing import Dict, List

from config import EXACT_MATCH_THRESHOLD, PARTIAL_MATCH_THRESHOLD, RATE_THRESHOLD


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.reporting import (
    plot_bar_chart,
    plot_histogram,
    plot_stacked_bar_chart,
    summarize_values,
    write_markdown,
)
from shared.text_metrics import (
    combined_text_similarity,
    containment_similarity,
    is_abbreviation_pair,
    jaccard_similarity,
    normalize_text,
    rouge_l_f1,
    sequence_similarity,
    token_f1,
)


ABBREVIATIONS = {
    "mi": "myocardial infarction",
    "chf": "congestive heart failure",
    "copd": "chronic obstructive pulmonary disease",
    "ct": "computed tomography",
    "mri": "magnetic resonance imaging",
    "pe": "pulmonary embolism",
    "cv": "cardiovascular",
}


def calculate_similarity_details(predicted: str, original: str) -> Dict[str, float | bool | str]:
    """Return a multi-metric similarity breakdown for biomedical term guesses."""
    if not predicted or not original:
        return {
            "exact_match": False,
            "abbreviation_match": False,
            "sequence_similarity": 0.0,
            "token_f1": 0.0,
            "jaccard_similarity": 0.0,
            "rouge_l_f1": 0.0,
            "containment_similarity": 0.0,
            "combined": 0.0,
            "match_label": "none",
        }

    predicted_normalized = normalize_text(predicted)
    original_normalized = normalize_text(original)
    if not predicted_normalized or not original_normalized:
        return {
            "exact_match": False,
            "abbreviation_match": False,
            "sequence_similarity": 0.0,
            "token_f1": 0.0,
            "jaccard_similarity": 0.0,
            "rouge_l_f1": 0.0,
            "containment_similarity": 0.0,
            "combined": 0.0,
            "match_label": "none",
        }

    exact_match = predicted_normalized == original_normalized
    abbreviation_match = is_abbreviation_pair(
        predicted_normalized,
        original_normalized,
        ABBREVIATIONS,
    )
    sequence_score = sequence_similarity(predicted_normalized, original_normalized)
    token_score = token_f1(predicted_normalized, original_normalized)
    jaccard_score = jaccard_similarity(predicted_normalized, original_normalized)
    rouge_score = rouge_l_f1(predicted_normalized, original_normalized)
    containment_score = containment_similarity(predicted_normalized, original_normalized)

    if exact_match or abbreviation_match:
        combined = 1.0
    else:
        combined = combined_text_similarity(predicted_normalized, original_normalized)
        if (
            predicted_normalized in original_normalized
            or original_normalized in predicted_normalized
        ):
            combined = max(combined, 0.75)

    if combined >= EXACT_MATCH_THRESHOLD:
        match_label = "exact"
    elif combined >= PARTIAL_MATCH_THRESHOLD:
        match_label = "partial"
    else:
        match_label = "none"

    return {
        "exact_match": exact_match,
        "abbreviation_match": abbreviation_match,
        "sequence_similarity": round(sequence_score, 4),
        "token_f1": round(token_score, 4),
        "jaccard_similarity": round(jaccard_score, 4),
        "rouge_l_f1": round(rouge_score, 4),
        "containment_similarity": round(containment_score, 4),
        "combined": round(combined, 4),
        "match_label": match_label,
    }


def calculate_similarity(predicted: str, original: str) -> float:
    return float(calculate_similarity_details(predicted, original)["combined"])


def _update_bucket(stats_bucket: Dict, similarity: float, match_label: str) -> None:
    stats_bucket.setdefault("total", 0)
    stats_bucket.setdefault("exact_matches", 0)
    stats_bucket.setdefault("partial_matches", 0)
    stats_bucket.setdefault("no_matches", 0)
    stats_bucket.setdefault("similarities", [])

    stats_bucket["total"] += 1
    stats_bucket["similarities"].append(similarity)
    if match_label == "exact":
        stats_bucket["exact_matches"] += 1
    elif match_label == "partial":
        stats_bucket["partial_matches"] += 1
    else:
        stats_bucket["no_matches"] += 1


def _finalize_bucket(stats_bucket: Dict) -> Dict:
    total = int(stats_bucket.get("total", 0))
    similarity_summary = summarize_values(stats_bucket.get("similarities", []))
    return {
        "total": total,
        "exact_matches": int(stats_bucket.get("exact_matches", 0)),
        "partial_matches": int(stats_bucket.get("partial_matches", 0)),
        "no_matches": int(stats_bucket.get("no_matches", 0)),
        "exact_rate": round(stats_bucket.get("exact_matches", 0) / total, 4) if total else 0.0,
        "partial_rate": round(stats_bucket.get("partial_matches", 0) / total, 4) if total else 0.0,
        "total_rate": round(
            (stats_bucket.get("exact_matches", 0) + stats_bucket.get("partial_matches", 0)) / total,
            4,
        )
        if total
        else 0.0,
        "mean_similarity": similarity_summary["mean"],
        "median_similarity": similarity_summary["median"],
        "p90_similarity": similarity_summary["p90"],
    }


def analyze_contamination(results: List[Dict]) -> Dict:
    """Aggregate contamination scores into a robust multi-metric summary."""
    entity_type_buckets: Dict[str, Dict] = {}
    source_buckets: Dict[str, Dict] = {}
    metric_series = defaultdict(list)
    all_similarities = []
    confidence_weighted_scores = []
    overall_bucket: Dict[str, List | int] = {"similarities": []}
    top_matches = []

    for item in results:
        for entity in item.get("masked_entities", []):
            entity_type = entity.get("type") or "unknown"
            source = entity.get("source") or "unknown"
            similarity = float(entity.get("similarity", 0.0))
            match_label = entity.get("match_label") or "none"
            details = entity.get("similarity_details", {})
            entity_score = float(entity.get("score", 0.0))

            _update_bucket(overall_bucket, similarity, match_label)
            _update_bucket(entity_type_buckets.setdefault(entity_type, {"similarities": []}), similarity, match_label)
            _update_bucket(source_buckets.setdefault(source, {"similarities": []}), similarity, match_label)

            all_similarities.append(similarity)
            confidence_weighted_scores.append(round(similarity * entity_score, 4))

            for metric_name in (
                "sequence_similarity",
                "token_f1",
                "jaccard_similarity",
                "rouge_l_f1",
                "containment_similarity",
            ):
                metric_series[metric_name].append(float(details.get(metric_name, 0.0)))

            top_matches.append(
                {
                    "id": item.get("id"),
                    "source": source,
                    "entity_text": entity.get("text"),
                    "predicted": entity.get("predicted"),
                    "similarity": similarity,
                    "match_label": match_label,
                }
            )

    total_entities = len(all_similarities)
    if total_entities == 0:
        return {"error": "No valid masked entities were produced for analysis."}

    overall = _finalize_bucket(overall_bucket)
    similarity_summary = summarize_values(all_similarities)
    weighted_summary = summarize_values(confidence_weighted_scores)
    metric_summary = {
        metric_name: summarize_values(values)
        for metric_name, values in metric_series.items()
    }

    contamination_index = round(
        0.55 * similarity_summary["mean"]
        + 0.25 * overall["total_rate"]
        + 0.20 * weighted_summary["mean"],
        4,
    )

    if contamination_index >= 0.72 or overall["total_rate"] >= RATE_THRESHOLD["high"]:
        risk = "high"
    elif contamination_index >= 0.45 or overall["total_rate"] >= RATE_THRESHOLD["medium"]:
        risk = "medium"
    else:
        risk = "low"

    overall["mean_similarity"] = similarity_summary["mean"]
    overall["median_similarity"] = similarity_summary["median"]
    overall["std_similarity"] = similarity_summary["std"]
    overall["p90_similarity"] = similarity_summary["p90"]
    overall["mean_confidence_weighted_similarity"] = weighted_summary["mean"]
    overall["contamination_index"] = contamination_index
    overall["risk"] = risk

    entity_type_stats = {
        entity_type: _finalize_bucket(bucket)
        for entity_type, bucket in entity_type_buckets.items()
    }
    source_stats = {
        source: _finalize_bucket(bucket)
        for source, bucket in source_buckets.items()
    }

    top_matches = sorted(top_matches, key=lambda row: row["similarity"], reverse=True)[:10]

    return {
        "total_entities": total_entities,
        "overall": overall,
        "metric_summary": metric_summary,
        "entity_type_stats": entity_type_stats,
        "source_stats": source_stats,
        "top_matches": top_matches,
    }


def generate_bioasq_report(results: List[Dict], analysis: Dict, report_dir: str | Path) -> None:
    if "error" in analysis:
        return

    report_directory = Path(report_dir)
    report_directory.mkdir(parents=True, exist_ok=True)

    entities = [
        entity
        for item in results
        for entity in item.get("masked_entities", [])
    ]
    similarities = [float(entity.get("similarity", 0.0)) for entity in entities]

    plot_histogram(
        similarities,
        report_directory / "similarity_histogram.png",
        title="BioASQ Entity Similarity Distribution",
        xlabel="Combined similarity score",
        threshold=PARTIAL_MATCH_THRESHOLD,
    )

    overall = analysis["overall"]
    plot_bar_chart(
        ["Exact", "Partial", "No match"],
        [
            overall["exact_matches"],
            overall["partial_matches"],
            overall["no_matches"],
        ],
        report_directory / "match_outcomes.png",
        title="BioASQ Match Outcomes",
        ylabel="Entity count",
    )

    source_stats = analysis.get("source_stats", {})
    if source_stats:
        categories = list(source_stats.keys())
        plot_stacked_bar_chart(
            categories,
            {
                "Exact": [source_stats[source]["exact_rate"] for source in categories],
                "Partial": [source_stats[source]["partial_rate"] for source in categories],
                "No match": [
                    1 - source_stats[source]["total_rate"]
                    for source in categories
                ],
            },
            report_directory / "source_breakdown.png",
            title="BioASQ Match Rates by Source",
            ylabel="Rate",
        )

    entity_type_stats = analysis.get("entity_type_stats", {})
    if entity_type_stats:
        entity_types = list(entity_type_stats.keys())
        plot_bar_chart(
            entity_types,
            [entity_type_stats[entity_type]["mean_similarity"] for entity_type in entity_types],
            report_directory / "entity_type_similarity.png",
            title="BioASQ Mean Similarity by Entity Type",
            ylabel="Mean similarity",
            rotation=25,
        )

    metric_summary = analysis.get("metric_summary", {})
    metric_names = list(metric_summary.keys())
    if metric_names:
        plot_bar_chart(
            metric_names,
            [metric_summary[name]["mean"] for name in metric_names],
            report_directory / "metric_means.png",
            title="BioASQ Mean Metric Values",
            ylabel="Mean score",
            rotation=20,
        )

    top_matches_lines = "\n".join(
        [
            f"| {row['id']} | {row['source']} | {row['entity_text']} | {row['predicted']} | {row['similarity']:.4f} | {row['match_label']} |"
            for row in analysis.get("top_matches", [])
        ]
    )
    summary_markdown = f"""# BioASQ Contamination Report

## Overall

- Total masked entities: {analysis['total_entities']}
- Exact match rate: {overall['exact_rate']:.2%}
- Partial match rate: {overall['partial_rate']:.2%}
- Mean similarity: {overall['mean_similarity']:.4f}
- P90 similarity: {overall['p90_similarity']:.4f}
- Confidence-weighted similarity: {overall['mean_confidence_weighted_similarity']:.4f}
- Contamination index: {overall['contamination_index']:.4f}
- Risk level: `{overall['risk']}`

## Source Stats

| Source | Total | Exact Rate | Partial Rate | Mean Similarity |
| --- | ---: | ---: | ---: | ---: |
{"".join([f"| {source} | {stats['total']} | {stats['exact_rate']:.2%} | {stats['partial_rate']:.2%} | {stats['mean_similarity']:.4f} |\n" for source, stats in analysis.get('source_stats', {}).items()])}

## Entity Type Stats

| Entity Type | Total | Exact Rate | Partial Rate | Mean Similarity |
| --- | ---: | ---: | ---: | ---: |
{"".join([f"| {entity_type} | {stats['total']} | {stats['exact_rate']:.2%} | {stats['partial_rate']:.2%} | {stats['mean_similarity']:.4f} |\n" for entity_type, stats in analysis.get('entity_type_stats', {}).items()])}

## Top Matches

| ID | Source | Original Entity | Predicted | Similarity | Label |
| --- | --- | --- | --- | ---: | --- |
{top_matches_lines}
"""
    write_markdown(report_directory / "summary.md", summary_markdown)
