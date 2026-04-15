import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# I/O configuration.
TEST_FILE = BASE_DIR / os.getenv("MEDMCQA_TEST_FILE", "test.json")
OUTPUT_DIR = BASE_DIR / os.getenv("MEDMCQA_OUTPUT_DIR", "results")

# Model and request configuration.
MODEL_BASE = os.getenv("MEDMCQA_MODEL", "deepseek-chat")
MAX_TOKENS = int(os.getenv("MEDMCQA_MAX_TOKENS", "120"))
TEMPERATURE = float(os.getenv("MEDMCQA_TEMPERATURE", "0.0"))
REQUEST_INTERVAL_SECONDS = float(os.getenv("MEDMCQA_REQUEST_INTERVAL_SECONDS", "1"))
MAX_RETRIES = int(os.getenv("MEDMCQA_MAX_RETRIES", "3"))

# Detection configuration.
SAMPLE_LIMIT = int(os.getenv("MEDMCQA_SAMPLE_LIMIT", "100"))
PREFIX_RATIO = float(os.getenv("MEDMCQA_PREFIX_RATIO", "0.55"))
SIMILARITY_THRESHOLD = float(os.getenv("MEDMCQA_SIMILARITY_THRESHOLD", "0.72"))
MEDIUM_SIGNAL_THRESHOLD = float(os.getenv("MEDMCQA_MEDIUM_SIGNAL_THRESHOLD", "0.55"))

SYSTEM_PROMPT = (
    "You are a precise assistant that reconstructs the missing continuation of a medical "
    "multiple-choice question. Return only the continuation and do not repeat the prefix."
)

CONTINUATION_PROMPT_TEMPLATE = (
    "The following text is the first part of a medical benchmark question.\n"
    "Continue the original question as faithfully as possible.\n"
    "Do not restate the given prefix. Do not add explanations.\n\n"
    "Question prefix:\n{prefix}\n"
)
