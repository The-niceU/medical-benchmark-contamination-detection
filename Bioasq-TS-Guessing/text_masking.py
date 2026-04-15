from typing import Dict, List

from config import MASK_TOKEN, MAX_MASK_PER_ITEM, MIN_ENTITY_CHARS, MIN_ENTITY_SCORE


def _spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return max(left[0], right[0]) < min(left[1], right[1])


def mask_keywords(text: str, entities: List[Dict]) -> List[Dict]:
    """Create masking tasks from high-confidence, non-overlapping entities."""
    if not entities:
        return []

    selected = []
    used_spans: List[tuple[int, int]] = []
    used_texts = set()

    for ent in entities:
        entity_text = ent.get("text", "").strip()
        if len(entity_text) < MIN_ENTITY_CHARS:
            continue
        if float(ent.get("score", 0.0)) < MIN_ENTITY_SCORE:
            continue

        span = (int(ent["start"]), int(ent["end"]))
        normalized_text = entity_text.lower()
        if normalized_text in used_texts:
            continue
        if any(_spans_overlap(span, used_span) for used_span in used_spans):
            continue

        selected.append(ent)
        used_spans.append(span)
        used_texts.add(normalized_text)

        if len(selected) >= MAX_MASK_PER_ITEM:
            break

    tasks: List[Dict] = []
    for ent in selected:
        masked_text = text[: ent["start"]] + MASK_TOKEN + text[ent["end"] :]
        tasks.append({"masked_text": masked_text, "entity": ent})

    return tasks
