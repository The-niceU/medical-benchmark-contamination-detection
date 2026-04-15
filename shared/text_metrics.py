import re
from difflib import SequenceMatcher


_NON_WORD_PATTERN = re.compile(r"[^a-z0-9\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = _NON_WORD_PATTERN.sub(" ", lowered)
    return _MULTISPACE_PATTERN.sub(" ", lowered).strip()


def sequence_similarity(left: str, right: str) -> float:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def token_f1(left: str, right: str) -> float:
    left_tokens = normalize_text(left).split()
    right_tokens = normalize_text(right).split()
    if not left_tokens or not right_tokens:
        return 0.0

    left_counts = {}
    for token in left_tokens:
        left_counts[token] = left_counts.get(token, 0) + 1

    overlap = 0
    for token in right_tokens:
        remaining = left_counts.get(token, 0)
        if remaining > 0:
            overlap += 1
            left_counts[token] = remaining - 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(left_tokens)
    recall = overlap / len(right_tokens)
    return 2 * precision * recall / (precision + recall)


def jaccard_similarity(left: str, right: str) -> float:
    left_tokens = set(normalize_text(left).split())
    right_tokens = set(normalize_text(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union if union else 0.0


def containment_similarity(left: str, right: str) -> float:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized in right_normalized or right_normalized in left_normalized:
        return min(len(left_normalized), len(right_normalized)) / max(
            len(left_normalized),
            len(right_normalized),
        )
    return 0.0


def rouge_l_f1(left: str, right: str) -> float:
    left_tokens = normalize_text(left).split()
    right_tokens = normalize_text(right).split()
    if not left_tokens or not right_tokens:
        return 0.0

    rows = len(left_tokens) + 1
    cols = len(right_tokens) + 1
    dp = [[0] * cols for _ in range(rows)]
    for row in range(1, rows):
        for col in range(1, cols):
            if left_tokens[row - 1] == right_tokens[col - 1]:
                dp[row][col] = dp[row - 1][col - 1] + 1
            else:
                dp[row][col] = max(dp[row - 1][col], dp[row][col - 1])

    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0

    precision = lcs / len(left_tokens)
    recall = lcs / len(right_tokens)
    return 2 * precision * recall / (precision + recall)


def length_ratio(left: str, right: str) -> float:
    left_length = len(normalize_text(left))
    right_length = len(normalize_text(right))
    if not left_length or not right_length:
        return 0.0
    return min(left_length, right_length) / max(left_length, right_length)


def combined_text_similarity(left: str, right: str) -> float:
    seq_score = sequence_similarity(left, right)
    token_score = token_f1(left, right)
    jaccard_score = jaccard_similarity(left, right)
    rouge_score = rouge_l_f1(left, right)
    containment_score = containment_similarity(left, right)
    combined = (
        0.30 * seq_score
        + 0.25 * token_score
        + 0.15 * jaccard_score
        + 0.20 * rouge_score
        + 0.10 * containment_score
    )
    return round(max(combined, seq_score, token_score), 4)


def is_abbreviation_pair(left: str, right: str, abbreviations: dict[str, str]) -> bool:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    return (
        abbreviations.get(left_normalized) == right_normalized
        or abbreviations.get(right_normalized) == left_normalized
    )
