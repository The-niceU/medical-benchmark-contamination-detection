import json
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.json"
TEST_PATH = BASE_DIR / "test.json"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.exact_overlap import build_question_option_key, compute_exact_overlap_summary
from shared.overlap_reports import create_overlap_report


def load_jsonl_like(file_path: Path) -> list[dict]:
    """Load line-delimited JSON records with light repair for malformed rows."""
    rows = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if line:
                repaired_line = line
                if repaired_line.startswith("{{"):
                    repaired_line = repaired_line[1:]
                if not repaired_line.startswith("{"):
                    repaired_line = "{" + repaired_line
                if not repaired_line.endswith("}"):
                    repaired_line = repaired_line + "}"

                try:
                    rows.append(json.loads(repaired_line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Failed to parse {file_path.name} at line {line_number}: {exc}"
                    ) from exc
    return rows


def get_unique_key(sample: dict, *, relaxed: bool) -> str:
    options = [
        sample.get("opa", ""),
        sample.get("opb", ""),
        sample.get("opc", ""),
        sample.get("opd", ""),
    ]
    return build_question_option_key(
        sample.get("question", ""),
        options,
        relaxed=relaxed,
    )


def main() -> None:
    print("Loading MedMCQA datasets...")
    train_data = load_jsonl_like(TRAIN_PATH)
    test_data = load_jsonl_like(TEST_PATH)
    print(f"Train samples: {len(train_data)} | Test samples: {len(test_data)}")

    overlap_summary = compute_exact_overlap_summary(
        train_data,
        test_data,
        strict_key_builder=lambda sample: get_unique_key(sample, relaxed=False),
        relaxed_key_builder=lambda sample: get_unique_key(sample, relaxed=True),
        example_builder=lambda sample: str(sample.get("id", "")),
    )

    print("\n" + "=" * 60)
    print("MedMCQA overlap analysis")
    print("=" * 60)
    print(f"Test samples: {overlap_summary['total_test']}")
    print(f"Strict exact overlaps: {overlap_summary['strict_overlap_count']}")
    print(f"Relaxed exact overlaps: {overlap_summary['relaxed_overlap_count']}")
    print(
        "Relaxed overlap ratio: "
        f"{overlap_summary['relaxed_overlap_ratio']:.4f} "
        f"({overlap_summary['relaxed_overlap_ratio'] * 100:.2f}%)"
    )
    if overlap_summary["relaxed_examples"]:
        print(f"Example duplicated IDs: {overlap_summary['relaxed_examples'][:5]}")

    create_overlap_report(
        report_dir=BASE_DIR / "reports",
        dataset_name="MedMCQA Exact Overlap",
        total_count=int(overlap_summary["total_test"]),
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
