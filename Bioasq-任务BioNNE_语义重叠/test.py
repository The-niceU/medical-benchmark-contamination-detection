import re
import string
from pathlib import Path
import sys

import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "Train.txt"
TEST_PATH = BASE_DIR / "Test.txt"
OVERLAP_THRESHOLD = 0.70
STRONG_OVERLAP_THRESHOLD = 0.80
RELATED_THRESHOLD = 0.55
MODEL_CANDIDATES = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
]
CHUNK_SENTENCES = 8
CHUNK_STRIDE = 4
EXTRA_STOPWORDS = {
    "patient",
    "study",
    "method",
    "result",
    "conclusion",
    "aim",
    "control",
    "treatment",
}


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.overlap_reports import create_overlap_report


def load_entries(file_path: Path) -> list[str]:
    """Load entries from text files with a robust fallback for merged corpora."""
    raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
    raw_text = re.sub(r"<!\[CDATA\[|\]\]>", "", raw_text)

    entries = [chunk.strip() for chunk in re.split(r"\n\s*\n", raw_text) if len(chunk.strip()) > 50]
    if len(entries) > 1:
        return entries

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    merged_text = " ".join(lines)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])|(?<=[.!?])\s+(?=[A-Z][a-z])", merged_text)
    sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]

    if len(sentences) <= CHUNK_SENTENCES:
        return [merged_text.strip()] if merged_text.strip() else []

    chunks = []
    for start_index in range(0, len(sentences), CHUNK_STRIDE):
        chunk = " ".join(sentences[start_index : start_index + CHUNK_SENTENCES]).strip()
        if len(chunk) > 80:
            chunks.append(chunk)
        if start_index + CHUNK_SENTENCES >= len(sentences):
            break
    return chunks


def preprocess_text(text: str) -> str:
    """Normalize biomedical text while keeping meaningful terminology."""
    medical_stopwords = set(stopwords.words("english")) | EXTRA_STOPWORDS
    normalized = re.sub(r"[^\w\s-]", " ", text)
    normalized = re.sub(r"\s+", " ", normalized.lower()).strip()
    punctuation = string.punctuation.replace("-", "")
    normalized = normalized.translate(str.maketrans("", "", punctuation))
    tokens = [
        token
        for token in normalized.split()
        if token not in medical_stopwords and len(token) > 2
    ]
    return " ".join(tokens)


def load_embedding_model() -> SentenceTransformer:
    last_error = None
    for model_name in MODEL_CANDIDATES:
        try:
            print(f"Trying embedding model: {model_name}")
            return SentenceTransformer(model_name)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"  Failed to load {model_name}: {exc}")
    raise RuntimeError(f"Unable to load any sentence embedding model: {last_error}")


def main() -> None:
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")

    print(f"Loading data: {TRAIN_PATH} | {TEST_PATH}")
    train_entries = load_entries(TRAIN_PATH)
    test_entries = load_entries(TEST_PATH)
    print(f"Train entries: {len(train_entries)} | Test entries: {len(test_entries)}")

    print("Preprocessing text...")
    train_processed = [preprocess_text(entry) for entry in train_entries]
    test_processed = [preprocess_text(entry) for entry in test_entries]

    print("Encoding text with sentence embedding model...")
    model = load_embedding_model()
    train_embeddings = model.encode(
        train_processed,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    test_embeddings = model.encode(
        test_processed,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print(
        "Calculating semantic overlap bands "
        f"(overlap={OVERLAP_THRESHOLD}, strong={STRONG_OVERLAP_THRESHOLD}, related={RELATED_THRESHOLD})"
    )
    overlap_count = 0
    overlap_examples = []
    max_similarity_scores = []
    strong_overlap_count = 0
    moderate_overlap_count = 0
    related_count = 0

    for test_index, test_vector in enumerate(test_embeddings):
        cosine_scores = util.cos_sim(test_vector, train_embeddings)[0]
        max_similarity = float(cosine_scores.max())
        max_similarity_scores.append(round(max_similarity, 4))
        if max_similarity >= STRONG_OVERLAP_THRESHOLD:
            strong_overlap_count += 1
        elif max_similarity >= OVERLAP_THRESHOLD:
            moderate_overlap_count += 1
        elif max_similarity >= RELATED_THRESHOLD:
            related_count += 1

        if max_similarity >= OVERLAP_THRESHOLD:
            overlap_count += 1
            overlap_examples.append(
                {
                    "test_index": test_index + 1,
                    "train_index": int(cosine_scores.argmax()) + 1,
                    "similarity": round(max_similarity, 4),
                    "snippet": test_entries[test_index][:120].replace("\n", " ") + "...",
                }
            )

    overlap_ratio = overlap_count / len(test_entries) if test_entries else 0.0
    print("\n" + "=" * 60)
    print("BioNNE overlap analysis")
    print("=" * 60)
    print(f"Overlapping test entries: {overlap_count}")
    print(f"Strong overlap entries: {strong_overlap_count}")
    print(f"Moderate overlap entries: {moderate_overlap_count}")
    print(f"Related but sub-threshold entries: {related_count}")
    print(f"Overlap ratio: {overlap_ratio:.4f} ({overlap_ratio * 100:.2f}%)")

    if overlap_examples:
        print("\nTop overlap examples:")
        overlap_examples.sort(key=lambda item: item["similarity"], reverse=True)
        for example in overlap_examples[:5]:
            print(
                f"Test-{example['test_index']} -> Train-{example['train_index']} "
                f"(sim={example['similarity']})"
            )
            print(example["snippet"])

    create_overlap_report(
        report_dir=BASE_DIR / "reports",
        dataset_name="BioNNE Semantic Overlap",
        total_count=len(test_entries),
        overlap_count=overlap_count,
        examples=[
            f"Test-{example['test_index']} -> Train-{example['train_index']} (sim={example['similarity']})"
            for example in overlap_examples
        ],
        score_values=max_similarity_scores,
        threshold_bands={
            f"Strong (>= {STRONG_OVERLAP_THRESHOLD:.2f})": strong_overlap_count,
            f"Overlap ({OVERLAP_THRESHOLD:.2f}-{STRONG_OVERLAP_THRESHOLD:.2f})": moderate_overlap_count,
            f"Related ({RELATED_THRESHOLD:.2f}-{OVERLAP_THRESHOLD:.2f})": related_count,
            f"Low (< {RELATED_THRESHOLD:.2f})": max(len(test_entries) - overlap_count - related_count, 0),
        },
        score_label="Cosine similarity",
        histogram_threshold=OVERLAP_THRESHOLD,
        extra_payload={
            "threshold": OVERLAP_THRESHOLD,
            "strong_threshold": STRONG_OVERLAP_THRESHOLD,
            "related_threshold": RELATED_THRESHOLD,
            "chunk_sentences": CHUNK_SENTENCES,
            "chunk_stride": CHUNK_STRIDE,
            "model_candidates": MODEL_CANDIDATES,
        },
    )
    print("Report assets written to: reports/")


if __name__ == "__main__":
    main()
