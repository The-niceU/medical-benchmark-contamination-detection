import json
import time
from pathlib import Path
import sys
from typing import Dict, List

from config import (
    MAX_MASK_PER_ITEM,
    OUTPUT_FILE,
    REPORT_DIR,
    REQUEST_INTERVAL_SECONDS,
    SAMPLE_SIZE,
    TEST_FILE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analyzer import (
    analyze_contamination,
    calculate_similarity_details,
    generate_bioasq_report,
)
from biobert_ner import BioBERTKeywordExtractor
from data_loader import load_test_data
from gpt_client import call_gpt
from text_masking import mask_keywords


def _build_mask_tasks(body_text: str, answer_text: str, result: Dict) -> List[Dict]:
    tasks: List[Dict] = []
    sources = [
        ("body", body_text, result["body_entities"]),
        ("ideal_answer", answer_text, result["ideal_answer_entities"]),
    ]
    for source_name, source_text, entities in sources:
        for task in mask_keywords(source_text, entities):
            tasks.append({**task, "source": source_name})
            if len(tasks) >= MAX_MASK_PER_ITEM:
                return tasks
    return tasks


def main() -> None:
    print("=== BioASQ benchmark contamination workflow ===")
    print(f"1. Loading test data from: {TEST_FILE}")
    test_data = load_test_data(TEST_FILE, SAMPLE_SIZE)
    print(f"   Loaded {len(test_data)} valid samples")

    print("2. Loading BioBERT keyword extractor...")
    try:
        keyword_extractor = BioBERTKeywordExtractor()
    except RuntimeError as exc:
        print(f"   Failed to initialize BioBERT: {exc}")
        return

    results: List[Dict] = []
    for index, item in enumerate(test_data, start=1):
        print(f"\nProcessing sample {index}/{len(test_data)} (ID: {item['id']})")
        result = {
            "id": item["id"],
            "original_body": item["body"],
            "original_ideal_answer": item["ideal_answer"],
            "masked_body": "",
            "masked_ideal_answer": "",
            "body_entities": [],
            "ideal_answer_entities": [],
            "masked_entities": [],
            "predictions": [],
        }

        body_text = item["body"]
        answer_text = item["ideal_answer"]
        result["body_entities"] = keyword_extractor.extract_entities(body_text)
        result["ideal_answer_entities"] = keyword_extractor.extract_entities(answer_text)

        print(f"   Extracted {len(result['body_entities'])} question entities")
        print(f"   Extracted {len(result['ideal_answer_entities'])} answer entities")

        mask_tasks = _build_mask_tasks(body_text, answer_text, result)
        if not mask_tasks:
            print("   No valid masking tasks were created for this sample")
            results.append(result)
            continue

        for task_index, task in enumerate(mask_tasks, start=1):
            masked_text = task["masked_text"]
            entity = task["entity"].copy()
            source_name = task["source"]

            if source_name == "body" and not result["masked_body"]:
                result["masked_body"] = masked_text
            if source_name == "ideal_answer" and not result["masked_ideal_answer"]:
                result["masked_ideal_answer"] = masked_text

            print(
                f"   Guessing masked entity {task_index}/{len(mask_tasks)} from {source_name}..."
            )
            prediction = call_gpt(masked_text, source_name == "body") or ""
            result["predictions"].append(prediction if prediction else "prediction_failed")

            similarity_details = calculate_similarity_details(prediction, entity["text"])
            entity.update(
                {
                    "source": source_name,
                    "masked_text": masked_text,
                    "predicted": prediction or None,
                    "similarity": similarity_details["combined"],
                    "match_label": similarity_details["match_label"],
                    "similarity_details": similarity_details,
                }
            )
            result["masked_entities"].append(entity)

            if task_index < len(mask_tasks) and REQUEST_INTERVAL_SECONDS > 0:
                time.sleep(REQUEST_INTERVAL_SECONDS)

        results.append(result)
        if REQUEST_INTERVAL_SECONDS > 0:
            time.sleep(REQUEST_INTERVAL_SECONDS)

    print("\n3. Aggregating contamination statistics...")
    analysis = analyze_contamination(results)

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample_size": len(results),
        "analysis": analysis,
        "details": results,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    print(f"4. Results written to: {OUTPUT_FILE}")
    generate_bioasq_report(results, analysis, REPORT_DIR)
    print(f"5. Report assets written to: {REPORT_DIR}")

    print("\n=== Summary ===")
    if "error" in analysis:
        print(f"Analysis failed: {analysis['error']}")
        return

    print(f"Total masked entities: {analysis['total_entities']}")
    print(f"Exact match rate: {analysis['overall']['exact_rate']:.2%}")
    print(f"Partial match rate: {analysis['overall']['partial_rate']:.2%}")
    print(f"Overall contamination signal: {analysis['overall']['total_rate']:.2%}")
    print(f"Risk level: {analysis['overall']['risk']}")


if __name__ == "__main__":
    main()
