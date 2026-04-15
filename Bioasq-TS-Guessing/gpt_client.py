from pathlib import Path
import sys
from typing import Optional

from config import MASK_TOKEN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.deepseek_client import DeepSeekChatClient


_CLIENT: Optional[DeepSeekChatClient] = None


def _get_client() -> DeepSeekChatClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = DeepSeekChatClient()
    return _CLIENT


def call_gpt(masked_text: str, is_question: bool) -> Optional[str]:
    """Use the unified OpenAI-compatible client to recover a masked term."""
    document_type = "medical question" if is_question else "medical answer"
    messages = [
        {
            "role": "system",
            "content": (
                "You reconstruct a masked biomedical term from benchmark text. "
                "Return only the missing term, with no explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"The following {document_type} contains one masked span represented by {MASK_TOKEN}.\n"
                f"Use only the local context to infer the missing biomedical term.\n"
                f"If uncertain, return the single most likely term.\n\n"
                f"Text:\n{masked_text}"
            ),
        },
    ]

    try:
        return _get_client().complete(messages=messages, temperature=0.0, max_tokens=32)
    except RuntimeError as exc:
        print(f"LLM request failed: {exc}")
        return None
