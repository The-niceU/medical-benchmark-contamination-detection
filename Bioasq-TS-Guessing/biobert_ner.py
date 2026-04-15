from typing import Dict, List, Optional

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from config import (
    BIOBERT_FALLBACK_MODELS,
    BIOBERT_NER_MODEL,
    BIOBERT_TOKENIZER,
    ENTITY_PRIORITY,
)


class BioBERTKeywordExtractor:
    def __init__(self) -> None:
        """Initialize a token-classification pipeline with fallback models."""
        model_attempts = [(BIOBERT_NER_MODEL, BIOBERT_TOKENIZER)]
        for fallback in BIOBERT_FALLBACK_MODELS:
            if fallback not in (candidate[0] for candidate in model_attempts):
                model_attempts.append((fallback, fallback))

        self.model = None
        self.tokenizer = None
        tried_ids: List[str] = []

        for model_id, tokenizer_id in model_attempts:
            tried_ids.append(model_id)
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
                self.model = AutoModelForTokenClassification.from_pretrained(model_id)
                print(f"   Using NER model: {model_id}")
                break
            except OSError as exc:
                print(f"   Warning: failed to load model {model_id}: {exc}")

        if self.model is None or self.tokenizer is None:
            tried = ", ".join(tried_ids)
            raise RuntimeError(
                "Unable to load any NER model. Check network access or update BIOBERT_NER_MODEL. "
                f"Tried: {tried}"
            )

        self.device = 0 if torch.cuda.is_available() else -1
        self.ner_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="average",
            device=self.device,
        )

    @staticmethod
    def _normalize_entity_type(raw_type: Optional[str]) -> Optional[str]:
        if not raw_type:
            return None

        label = raw_type.upper().strip()
        if label.startswith(("B-", "I-")):
            label = label.split("-", maxsplit=1)[-1]
        return label if label in ENTITY_PRIORITY else None

    def extract_entities(self, text: str) -> List[Dict]:
        """Extract prioritized biomedical entities from the given text."""
        if not text:
            return []

        raw_entities = self.ner_pipeline(text)
        if not raw_entities:
            return []

        processed_entities = []
        for entity in raw_entities:
            entity_type = entity.get("entity_group") or entity.get("entity")
            normalized_type = self._normalize_entity_type(entity_type)
            if not normalized_type:
                continue

            processed_entities.append(
                {
                    "text": entity["word"],
                    "start": int(entity["start"]),
                    "end": int(entity["end"]),
                    "type": normalized_type,
                    "priority": ENTITY_PRIORITY[normalized_type],
                    "score": float(entity["score"]),
                }
            )

        return sorted(
            processed_entities,
            key=lambda item: (item["priority"], item["score"], len(item["text"])),
            reverse=True,
        )
