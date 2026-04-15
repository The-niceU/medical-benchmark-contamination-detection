import html
import re
import string
import unicodedata
from typing import Callable, Iterable, Sequence


WHITESPACE_PATTERN = re.compile(r"\s+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
PUNCT_TRANSLATION = str.maketrans(
    {
        character: " "
        for character in (
            string.punctuation
            + "“”‘’´`—–−•·…，。；：？！（）【】《》、"
        )
    }
)


def normalize_strict_text(text: str) -> str:
    value = html.unescape(str(text or ""))
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u00a0", " ")
    value = value.lower()
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def normalize_relaxed_text(text: str) -> str:
    value = normalize_strict_text(text)
    value = HTML_TAG_PATTERN.sub(" ", value)
    value = value.translate(PUNCT_TRANSLATION)
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def build_question_option_key(
    question: str,
    options: Iterable[str],
    *,
    relaxed: bool,
) -> str:
    normalizer = normalize_relaxed_text if relaxed else normalize_strict_text
    normalized_question = normalizer(question)
    normalized_options = []
    for option in options:
        normalized_option = normalizer(option)
        if normalized_option:
            normalized_options.append(normalized_option)
    if relaxed:
        normalized_options.sort()
    return f"{normalized_question}|{'|'.join(normalized_options)}"


def compute_exact_overlap_summary(
    train_samples: Sequence[object],
    test_samples: Sequence[object],
    *,
    strict_key_builder: Callable[[object], str],
    relaxed_key_builder: Callable[[object], str],
    example_builder: Callable[[object], str],
) -> dict[str, object]:
    strict_train_keys = {strict_key_builder(sample) for sample in train_samples}
    relaxed_train_keys = {relaxed_key_builder(sample) for sample in train_samples}

    strict_examples: list[str] = []
    relaxed_examples: list[str] = []
    relaxed_only_examples: list[str] = []

    strict_overlap_count = 0
    relaxed_overlap_count = 0

    for sample in test_samples:
        example = example_builder(sample)
        strict_match = strict_key_builder(sample) in strict_train_keys
        relaxed_match = relaxed_key_builder(sample) in relaxed_train_keys

        if strict_match:
            strict_overlap_count += 1
            strict_examples.append(example)

        if relaxed_match:
            relaxed_overlap_count += 1
            relaxed_examples.append(example)
            if not strict_match:
                relaxed_only_examples.append(example)

    total_test = len(test_samples)
    relaxed_only_count = relaxed_overlap_count - strict_overlap_count

    return {
        "total_test": total_test,
        "strict_overlap_count": strict_overlap_count,
        "strict_overlap_ratio": strict_overlap_count / total_test if total_test else 0.0,
        "relaxed_overlap_count": relaxed_overlap_count,
        "relaxed_overlap_ratio": relaxed_overlap_count / total_test if total_test else 0.0,
        "relaxed_only_count": relaxed_only_count,
        "strict_examples": strict_examples,
        "relaxed_examples": relaxed_examples,
        "relaxed_only_examples": relaxed_only_examples,
        "unique_count": max(total_test - relaxed_overlap_count, 0),
    }
