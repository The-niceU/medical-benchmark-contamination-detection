import json
import random
from pathlib import Path
from typing import Dict, List

from config import RANDOM_SEED


def load_test_data(filename: str | Path, sample_size: int) -> List[Dict]:
    """Load BioASQ questions and keep sampling deterministic."""
    source = Path(filename)
    try:
        with source.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Test file does not exist: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cannot decode JSON from test file: {source}") from exc

    raw_questions = data.get("questions", [])
    if not raw_questions:
        raise ValueError("Expected a top-level 'questions' field in the BioASQ file.")

    validated_data = []
    for item in raw_questions:
        question_text = item.get("body", "").strip()
        ideal_answers = item.get("ideal_answer", [])
        answer_text = ideal_answers[0].strip() if ideal_answers else ""

        if not question_text or not answer_text:
            print(f"Skipping invalid sample with empty body or answer: {item.get('id')}")
            continue

        validated_data.append(
            {
                "id": item.get("id", str(len(validated_data))),
                "body": question_text,
                "ideal_answer": answer_text,
            }
        )

    if len(validated_data) > sample_size:
        rng = random.Random(RANDOM_SEED)
        return rng.sample(validated_data, sample_size)
    return validated_data
