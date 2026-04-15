import csv
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "Train.csv"
TEST_PATH = BASE_DIR / "Test.csv"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.exact_overlap import build_question_option_key, compute_exact_overlap_summary
from shared.overlap_reports import create_overlap_report


def load_csv_rows(file_path: Path, has_header: bool = False) -> tuple[list[list[str]], list[tuple[int, str, int]]]:
    """Load valid MMLU rows and keep malformed-row diagnostics."""
    valid_rows = []
    error_rows = []

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        raw_lines = handle.readlines()
        handle.seek(0)
        reader = csv.reader(handle, quotechar='"', delimiter=",", skipinitialspace=True)

        if has_header:
            next(reader, None)
            raw_lines = raw_lines[1:]

        for row_number, (parsed_row, raw_line) in enumerate(zip(reader, raw_lines), start=1):
            column_count = len(parsed_row)
            if column_count == 6:
                valid_rows.append(parsed_row)
            else:
                error_rows.append((row_number, raw_line.strip(), column_count))

    return valid_rows, error_rows


def get_unique_key(row: list[str], *, relaxed: bool) -> str:
    return build_question_option_key(
        row[0],
        row[1:5],
        relaxed=relaxed,
    )


def main() -> None:
    print("Loading MMLU train split...")
    train_rows, train_errors = load_csv_rows(TRAIN_PATH, has_header=False)
    print(f"Valid train rows: {len(train_rows)} | Malformed train rows: {len(train_errors)}")

    print("\nLoading MMLU test split...")
    test_rows, test_errors = load_csv_rows(TEST_PATH, has_header=False)
    print(f"Valid test rows: {len(test_rows)} | Malformed test rows: {len(test_errors)}")

    overlap_summary = compute_exact_overlap_summary(
        train_rows,
        test_rows,
        strict_key_builder=lambda row: get_unique_key(row, relaxed=False),
        relaxed_key_builder=lambda row: get_unique_key(row, relaxed=True),
        example_builder=lambda row: row[0][:80] + "...",
    )

    print("\n" + "=" * 60)
    print("MMLU overlap analysis")
    print("=" * 60)
    print(f"Valid test samples: {overlap_summary['total_test']}")
    print(f"Strict exact overlaps: {overlap_summary['strict_overlap_count']}")
    print(f"Relaxed exact overlaps: {overlap_summary['relaxed_overlap_count']}")
    print(
        "Relaxed overlap ratio: "
        f"{overlap_summary['relaxed_overlap_ratio']:.4f} "
        f"({overlap_summary['relaxed_overlap_ratio'] * 100:.2f}%)"
    )
    if overlap_summary["relaxed_examples"]:
        print("Examples:")
        for example in overlap_summary["relaxed_examples"][:3]:
            print(example)

    create_overlap_report(
        report_dir=BASE_DIR / "reports",
        dataset_name="MMLU Exact Overlap",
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
            "malformed_test_rows": len(test_errors),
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
