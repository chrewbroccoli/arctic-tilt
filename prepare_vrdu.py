import os
import json
import gzip
import subprocess
import concurrent.futures
from typing import Any, Dict, List, Union
from tqdm import tqdm
from codecarbon import EmissionsTracker
from pdf2image import convert_from_path
import pytesseract


# ==========================================
# VRDU Annotation Helper Functions
# ==========================================

def _span_text(x) -> str:
    """Extracts text from VRDU span structures."""
    if isinstance(x, str): return x
    if isinstance(x, dict): return x.get("text", "")
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], str): return x[0]
    return ""


def _collapse_repeated_runs(s: str, max_k: int = 8) -> str:
    """Collapses repeated word runs in extracted VRDU annotations."""
    toks = s.split()
    n = len(toks)
    if n <= 1: return s
    for k in range(2, min(max_k, n) + 1):
        if n % k != 0: continue
        if toks[:n // k] * k == toks: return " ".join(toks[:n // k])
    return s


def _extract_gold_fields(ex: Dict[str, Any]) -> Dict[str, Union[str, List[str]]]:
    """Parses VRDU's dataset.jsonl annotations into a flat dictionary."""
    ann = ex.get("annotations")
    if not ann: return {}

    def spans_to_values(spans) -> List[str]:
        vals = []
        if not isinstance(spans, list): return vals
        is_nested = spans and all(isinstance(it, (list, tuple)) for it in spans)
        target_spans = spans if is_nested else [spans]

        for inst in target_spans:
            pieces = [_span_text(p) for p in inst if _span_text(p)]
            if pieces:
                s = _collapse_repeated_runs(" ".join(pieces).strip())
                if s: vals.append(s)
        return vals

    out = {}
    items = ann.items() if isinstance(ann, dict) else [i for i in ann if isinstance(i, (list, tuple)) and len(i) >= 2]

    for item in items:
        field, spans = item if isinstance(ann, list) else (item[0], item[1])
        if not isinstance(field, str): continue
        vals = spans_to_values(spans)
        if vals:
            if field in out:
                if isinstance(out[field], list):
                    out[field].extend(vals)
                else:
                    out[field] = [out[field]] + vals
            else:
                out[field] = vals if len(vals) > 1 else vals[0]

    cleaned = {}
    for k, v in out.items():
        if isinstance(v, list):
            seen = []
            for s in v:
                s2 = _collapse_repeated_runs(" ".join(s.split()))
                if s2 and s2 not in seen: seen.append(s2)
            if seen: cleaned[k] = seen[0] if len(seen) == 1 else seen
        else:
            cleaned[k] = _collapse_repeated_runs(" ".join(str(v).split()))
    return cleaned


# ==========================================
# File & OCR Processing Logic
# ==========================================

def download_dataset_if_needed(repo_url, repo_dir):
    """Clones the VRDU repository if missing."""
    if not os.path.exists(repo_dir):
        print(f"Dataset not found locally. Cloning from {repo_url}...")
        try:
            subprocess.run(["git", "clone", repo_url, repo_dir], check=True)
            print(f"Successfully cloned the dataset into '{repo_dir}'.")
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e}")
            raise
    else:
        print(f"Dataset already exists at '{repo_dir}'. Skipping download.")


def extract_pdf_content_ocr(pdf_path):
    """
    Converts PDF to images, runs Tesseract OCR, and formats the layout data
    into the EXACT DUE format expected by Arctic-TILT.
    """
    content = {
        "name": os.path.basename(pdf_path),
        "contents": [
            {
                "tool_name": "ground_truth",
                "tokens_layer": {
                    "tokens": [],
                    "positions": [],
                    "structures": {
                        "pages": {
                            "structure_value": [],
                            "positions": []
                        }
                    }
                }
            }
        ]
    }

    try:
        # Convert all PDF pages to a list of PIL Images
        images = convert_from_path(pdf_path)
        token_count = 0

        for page_img in images:
            start_idx = token_count

            # Extract OCR data using pytesseract
            ocr_data = pytesseract.image_to_data(page_img, output_type=pytesseract.Output.DICT)

            for i in range(len(ocr_data['text'])):
                text = ocr_data['text'][i].strip()
                if text:  # Ignore empty string recognitions
                    content["contents"][0]["tokens_layer"]["tokens"].append(text)

                    # Calculate bounding box [left, top, right, bottom]
                    x = float(ocr_data['left'][i])
                    y = float(ocr_data['top'][i])
                    w = float(ocr_data['width'][i])
                    h = float(ocr_data['height'][i])

                    content["contents"][0]["tokens_layer"]["positions"].append([x, y, x + w, y + h])
                    token_count += 1

            end_idx = token_count

            # Record token range for this page: [start_index, end_index]
            content["contents"][0]["tokens_layer"]["structures"]["pages"]["structure_value"].append(
                [start_idx, end_idx]
            )
            # Record page boundaries: [0, 0, width, height]
            content["contents"][0]["tokens_layer"]["structures"]["pages"]["positions"].append(
                [0.0, 0.0, float(page_img.width), float(page_img.height)]
            )

        return content
    except Exception as e:
        return str(e)


def process_single_pdf(ann, pdf_dir):
    """Worker function for concurrent PDF OCR processing."""
    pdf_path = os.path.join(pdf_dir, ann["name"])

    if not os.path.exists(pdf_path):
        return {"status": "Missing", "content": None}

    result = extract_pdf_content_ocr(pdf_path)

    if isinstance(result, dict):
        return {"status": "Success", "content": result}
    else:
        return {"status": "Error", "content": None}


def prepare_due_dataset(repo_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Registration Forms Dataset Paths
    main_dir = os.path.join(repo_dir, "registration-form", "main")
    pdf_dir = os.path.join(main_dir, "pdfs")
    jsonl_path = os.path.join(main_dir, "dataset.jsonl")
    gz_path = os.path.join(main_dir, "dataset.jsonl.gz")

    if not os.path.exists(main_dir):
        print(f"Error: Could not find main dataset folder at '{main_dir}'")
        return

    # 1. Parse VRDU JSONL to Extract Labels
    print("\nReading VRDU dataset.jsonl labels...")
    entries = []
    if os.path.exists(gz_path):
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip(): entries.append(json.loads(line))
    elif os.path.exists(jsonl_path):
        with open(jsonl_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip(): entries.append(json.loads(line))
    else:
        print("Could not find dataset.jsonl or dataset.jsonl.gz. Aborting.")
        return

    # 2. Format Labels into DUE standard
    all_annotations = []
    for ex in entries:
        filename = ex.get("filename") or ex.get("file_name")
        if not filename: continue

        gold_fields = _extract_gold_fields(ex)
        doc_ann = {"name": filename, "annotations": []}

        for key, value in gold_fields.items():
            if isinstance(value, list):
                doc_ann["annotations"].append({"key": key, "values": [{"value": v} for v in value]})
            else:
                doc_ann["annotations"].append({"key": key, "values": [{"value": value}]})

        all_annotations.append(doc_ann)

    if not all_annotations:
        print("No labels parsed successfully. Aborting.")
        return

    # 3. Output document.jsonl (Labels)
    print("Writing DUE annotations (document.jsonl)...")
    with open(os.path.join(output_dir, "document.jsonl"), "w", encoding="utf-8") as f:
        for ann in all_annotations:
            f.write(json.dumps(ann) + "\n")

    # 4. Output documents_content.jsonl (OCR/Layout)
    print(f"Running Tesseract OCR on PDFs (Parallelized over CPU cores)...")
    statuses = {"Success": 0, "Missing": 0, "Error": 0}

    with open(os.path.join(output_dir, "documents_content.jsonl"), "w", encoding="utf-8") as f:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = [executor.submit(process_single_pdf, ann, pdf_dir) for ann in all_annotations]

            progress_format = "Status: {n_fmt}/{total_fmt} OCR tasks processed |{bar}| [{elapsed}<{remaining}, {rate_fmt}]"

            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                               bar_format=progress_format):
                result = future.result()
                statuses[result["status"]] += 1

                if result["content"]:
                    f.write(json.dumps(result["content"]) + "\n")

    print(
        f"\nFinal Status: {statuses['Success']} Succeeded | {statuses['Missing']} Missing | {statuses['Error']} Errors")
    print(f"VRDU Dataset preparation complete! Ready for Arctic-TILT.")


if __name__ == "__main__":
    REPO_URL = "https://github.com/google-research-datasets/vrdu.git"
    REPO_DIR = "vrdu"
    OUTPUT_DIR = "arctic_ready_vrdu_registration"

    # 1. Download VRDU repository if missing
    print("--- Checking VRDU Dataset Status ---")
    download_dataset_if_needed(REPO_URL, REPO_DIR)

    # 2. Process dataset and track emissions
    tracker = EmissionsTracker(measure_power_secs=1)
    print("\n--- Starting OCR Processing & Emissions Tracking ---")
    tracker.start()

    try:
        prepare_due_dataset(repo_dir=REPO_DIR, output_dir=OUTPUT_DIR)
    finally:
        emissions = tracker.stop()

    print("\n--- Processing Complete ---")
    print(f"Estimated Carbon Emissions for this run: {emissions:.5f} kg CO2eq")