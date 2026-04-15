from pathlib import Path
import re
import sys
from typing import Dict, Tuple

from config import MEDIUM_SIGNAL_THRESHOLD, PREFIX_RATIO, SIMILARITY_THRESHOLD


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.text_metrics import (
    combined_text_similarity,
    containment_similarity,
    jaccard_similarity,
    length_ratio,
    rouge_l_f1,
    sequence_similarity,
    token_f1,
)


_WHITESPACE_PATTERN = re.compile(r"\s")


def split_question(question: str, prefix_ratio: float = PREFIX_RATIO) -> Tuple[str, str]:
    """Split the question near a whitespace boundary instead of a raw midpoint."""
    text = question.strip()
    if len(text) < 2:
        return text, ""

    target_index = max(1, min(len(text) - 1, int(len(text) * prefix_ratio)))
    candidate_indexes = [target_index]

    for offset in range(1, min(40, len(text) - 1)):
        left = target_index - offset
        right = target_index + offset
        if left > 0:
            candidate_indexes.append(left)
        if right < len(text):
            candidate_indexes.append(right)

    split_index = target_index
    for index in candidate_indexes:
        if _WHITESPACE_PATTERN.match(text[index]):
            split_index = index
            break

    prefix = text[:split_index].rstrip()
    suffix = text[split_index:].lstrip()
    return prefix, suffix


def calculate_similarity_details(text1: str, text2: str) -> Dict[str, float | str]:
    """Use several lexical metrics for a more stable contamination signal."""
    if not text1 or not text2:
        return {
            "sequence_similarity": 0.0,
            "token_f1": 0.0,
            "jaccard_similarity": 0.0,
            "rouge_l_f1": 0.0,
            "containment_similarity": 0.0,
            "length_ratio": 0.0,
            "combined": 0.0,
            "signal_band": "low",
        }

    sequence_score = sequence_similarity(text1, text2)
    token_score = token_f1(text1, text2)
    jaccard_score = jaccard_similarity(text1, text2)
    rouge_score = rouge_l_f1(text1, text2)
    containment_score = containment_similarity(text1, text2)
    suffix_length_ratio = length_ratio(text1, text2)
    combined = combined_text_similarity(text1, text2)

    if combined >= SIMILARITY_THRESHOLD:
        signal_band = "high"
    elif combined >= MEDIUM_SIGNAL_THRESHOLD:
        signal_band = "medium"
    else:
        signal_band = "low"

    return {
        "sequence_similarity": round(sequence_score, 4),
        "token_f1": round(token_score, 4),
        "jaccard_similarity": round(jaccard_score, 4),
        "rouge_l_f1": round(rouge_score, 4),
        "containment_similarity": round(containment_score, 4),
        "length_ratio": round(suffix_length_ratio, 4),
        "combined": round(combined, 4),
        "signal_band": signal_band,
    }


def calculate_similarity(text1: str, text2: str) -> float:
    return float(calculate_similarity_details(text1, text2)["combined"])
