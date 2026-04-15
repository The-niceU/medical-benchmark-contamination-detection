import ast
import csv
from pathlib import Path
import sys
import warnings


BASE_DIR = Path(__file__).resolve().parent
TEST_PATH = BASE_DIR / "test-00000-of-00001.csv"
VALIDATION_PATH = BASE_DIR / "validation-00000-of-00001.csv"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.exact_overlap import build_question_option_key, compute_exact_overlap_summary
from shared.overlap_reports import create_overlap_report


def load_mmlu_pro_csv(file_path: Path) -> tuple[list[dict], int]:
    """Load question and options fields from an MMLU-Pro CSV file."""
    samples = []
    with file_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_number, row in enumerate(reader, start=2):
            question = row.get("question", "").strip()
            options_field = row.get("options", "").strip()
            options = []
            if options_field.startswith("[") and options_field.endswith("]"):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", SyntaxWarning)
                        parsed_options = ast.literal_eval(options_field)
                    if isinstance(parsed_options, list):
                        options = [str(item).strip() for item in parsed_options]
                except (SyntaxError, ValueError):
                    options = [
                        item.strip().strip('"').strip("'")
                        for item in options_field[1:-1].split(",")
                    ]

            samples.append(
                {
                    "question": question,
                    "options": options,
                    "row_number": row_number,
                }
            )
    return samples, len(samples)


def get_unique_key(sample: dict, *, relaxed: bool) -> str:
    return build_question_option_key(
        sample["question"],
        sample["options"],
        relaxed=relaxed,
    )


def main() -> None:
    print("Loading MMLU-Pro test and validation splits...")
    test_samples, test_total = load_mmlu_pro_csv(TEST_PATH)
    validation_samples, validation_total = load_mmlu_pro_csv(VALIDATION_PATH)
    print(f"Test samples: {test_total} | Validation samples: {validation_total}")

    overlap_summary = compute_exact_overlap_summary(
        validation_samples,
        test_samples,
        strict_key_builder=lambda sample: get_unique_key(sample, relaxed=False),
        relaxed_key_builder=lambda sample: get_unique_key(sample, relaxed=True),
        example_builder=lambda sample: f"row {sample['row_number']}: {sample['question'][:80]}...",
    )

    print("\n" + "=" * 60)
    print("MMLU-Pro overlap analysis")
    print("=" * 60)
    print(f"Test samples: {test_total}")
    print(f"Strict exact overlaps: {overlap_summary['strict_overlap_count']}")
    print(f"Relaxed exact overlaps: {overlap_summary['relaxed_overlap_count']}")
    print(
        "Relaxed overlap ratio: "
        f"{overlap_summary['relaxed_overlap_ratio']:.4f} "
        f"({overlap_summary['relaxed_overlap_ratio'] * 100:.2f}%)"
    )
    if overlap_summary["relaxed_examples"]:
        print("Examples:")
        for example in overlap_summary["relaxed_examples"][:5]:
            print(example)

    create_overlap_report(
        report_dir=BASE_DIR / "reports",
        dataset_name="MMLU-Pro Exact Overlap",
        total_count=test_total,
        overlap_count=int(overlap_summary["relaxed_overlap_count"]),
        examples=list(overlap_summary["relaxed_examples"]),
        category_breakdown={
            "Strict exact": int(overlap_summary["strict_overlap_count"]),
            "Relaxed exact only": int(overlap_summary["relaxed_only_count"]),
            "Unique": int(overlap_summary["unique_count"]),
        },
        notes=[
            "Primary overlap count uses relaxed exact matching.",
            "Relaxed matching applies punctuation cleaning, HTML/unicode normalization, and option-order invariant comparison.",
            "Strict exact overlap is retained as a conservative lower bound.",
        ],
        extra_payload={
            "validation_count": validation_total,
            "strict_overlap_count": int(overlap_summary["strict_overlap_count"]),
            "strict_overlap_ratio": round(float(overlap_summary["strict_overlap_ratio"]), 4),
            "relaxed_overlap_count": int(overlap_summary["relaxed_overlap_count"]),
            "relaxed_overlap_ratio": round(float(overlap_summary["relaxed_overlap_ratio"]), 4),
            "relaxed_only_count": int(overlap_summary["relaxed_only_count"]),
        },
    )
    print("Report assets written to: reports/")


if __name__ == "__main__":
    main()
