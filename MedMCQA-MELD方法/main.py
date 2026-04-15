from config import MODEL_BASE, SAMPLE_LIMIT, TEST_FILE
from data_loader import load_json_data
from meld_detector import detect_contamination


def main() -> None:
    try:
        print("=== Loading MedMCQA test data ===")
        test_data = load_json_data(TEST_FILE, sample_limit=SAMPLE_LIMIT)
        print(f"Loaded {len(test_data)} samples")

        print("\n=== Running MELD contamination detection ===")
        detect_contamination(test_data, MODEL_BASE)

        print("\n=== Workflow finished ===")
    except Exception as exc:
        print(f"Execution failed: {exc}")


if __name__ == "__main__":
    main()
