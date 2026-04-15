import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# BioBERT NER configuration.
BIOBERT_NER_MODEL = os.getenv("BIOBERT_NER_MODEL", "alvaroalon2/biobert_diseases_ner")
BIOBERT_TOKENIZER = os.getenv("BIOBERT_TOKENIZER", BIOBERT_NER_MODEL)
BIOBERT_FALLBACK_MODELS = [
    "alvaroalon2/biobert_chemical_ner",
    "dslim/bert-base-NER",
    "kamalkraj/BioBERT-NER",
    "d4data/biobert-base-cased-finetuned-ner",
]

# I/O configuration.
TEST_FILE = BASE_DIR / os.getenv("BIOASQ_TEST_FILE", "7b_test.json")
OUTPUT_FILE = BASE_DIR / os.getenv(
    "BIOASQ_OUTPUT_FILE",
    "contamination_analysis_result.json",
)
REPORT_DIR = BASE_DIR / os.getenv("BIOASQ_REPORT_DIR", "reports")

# Experiment configuration.
SAMPLE_SIZE = int(os.getenv("BIOASQ_SAMPLE_SIZE", "500"))
RANDOM_SEED = int(os.getenv("BIOASQ_RANDOM_SEED", "42"))
MAX_MASK_PER_ITEM = int(os.getenv("BIOASQ_MAX_MASK_PER_ITEM", "3"))
MASK_TOKEN = os.getenv("BIOASQ_MASK_TOKEN", "[MASK]")
REQUEST_INTERVAL_SECONDS = float(os.getenv("BIOASQ_REQUEST_INTERVAL_SECONDS", "1"))
MIN_ENTITY_SCORE = float(os.getenv("BIOASQ_MIN_ENTITY_SCORE", "0.45"))
MIN_ENTITY_CHARS = int(os.getenv("BIOASQ_MIN_ENTITY_CHARS", "3"))
EXACT_MATCH_THRESHOLD = float(os.getenv("BIOASQ_EXACT_MATCH_THRESHOLD", "0.95"))
PARTIAL_MATCH_THRESHOLD = float(os.getenv("BIOASQ_PARTIAL_MATCH_THRESHOLD", "0.6"))
RATE_THRESHOLD = {
    "high": float(os.getenv("BIOASQ_HIGH_RISK_THRESHOLD", "0.6")),
    "medium": float(os.getenv("BIOASQ_MEDIUM_RISK_THRESHOLD", "0.3")),
}

# Prioritize clinically meaningful entities when masking.
ENTITY_PRIORITY = {
    "DISEASE": 5,
    "DRUG": 5,
}
