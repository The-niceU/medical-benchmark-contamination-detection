from pathlib import Path
from typing import List

from config import SAMPLE_LIMIT


def load_json_data(file_path: str | Path, sample_limit: int | None = SAMPLE_LIMIT) -> List[dict]:
    """Load a JSON or JSONL dataset and optionally trim the sample size."""
    source = Path(file_path)
    raw_text = source.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    data: List[dict]
    if raw_text.startswith("["):
        import json

        data = json.loads(raw_text)
    else:
        import json

        data = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    if sample_limit is not None:
        data = data[:sample_limit]
    return data
