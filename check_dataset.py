import json
import os
from pathlib import Path


def diagnose_dataset(dataset_path: str):
    path = Path(dataset_path)
    doc_path = path / "document.jsonl"
    content_path = path / "documents_content.jsonl"

    print(f"--- Checking dataset at: {path} ---")

    if not doc_path.exists():
        print(f"[FAIL] Missing {doc_path.name}")
        return
    if not content_path.exists():
        print(f"[FAIL] Missing {content_path.name}")
        return

    print("[OK] Both JSONL files found.\n")

    # 1. Analyze Annotations
    splits_found = set()
    anno_names = set()
    anno_count = 0
    with open(doc_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            anno_count += 1
            splits_found.add(data.get("split", "NO_SPLIT_KEY"))
            anno_names.add(data.get("name", "NO_NAME_KEY"))

    # 2. Analyze Contents
    doc_names = set()
    doc_count = 0
    valid_contents_count = 0
    with open(content_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            doc_count += 1
            doc_names.add(data.get("name", "NO_NAME_KEY"))

            # Simulate the tilt_example.py contents check
            contents = data.get("contents", [])
            if contents and isinstance(contents, list):
                valid_contents_count += 1

    # 3. Print Stats
    print(f"Annotations (document.jsonl): {anno_count}")
    print(f"Documents (documents_content.jsonl): {doc_count}")
    print(f"Splits found in annotations: {splits_found}")

    common_names = anno_names.intersection(doc_names)
    print(f"Documents with matching 'name' across both files: {len(common_names)}\n")

    # 4. Diagnosis
    print("--- DIAGNOSIS ---")
    if len(common_names) == 0:
        print("[ERROR] The 'name' (ID) fields in your two files do not match. The script cannot link them.")
    elif "test" not in splits_found:
        print(f"[WARNING] tilt_example.py defaults to subset='test', but your data has: {splits_found}.")
        print("-> FIX: Run your vLLM command with: --subset \"your_split_name_here\"")
    elif valid_contents_count == 0:
        print("[ERROR] The 'contents' array in documents_content.jsonl is missing or invalid.")
    else:
        print(
            "[SUCCESS] Data looks structurally sound. If it still fails, the OCR tool priority check is filtering them out.")


if __name__ == "__main__":
    diagnose_dataset("./arctic_ready_vrdu_registration/")