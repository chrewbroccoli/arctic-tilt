import os
import json
import lzma
import pdfplumber
import concurrent.futures
from tqdm import tqdm
from codecarbon import EmissionsTracker


def read_lines(file_path):
    """
    Reads lines from a file, seamlessly decompressing it if it's an .xz archive.
    """
    if file_path.endswith('.xz'):
        with lzma.open(file_path, 'rt', encoding='utf-8') as f:
            return f.read().splitlines()
    else:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().splitlines()


def extract_pdf_content(pdf_path):
    """
    Extracts text and bounding boxes from a PDF to EXACTLY match the DUE format
    expected by Arctic-TILT's unmodified inference script.
    """
    # Initialize with the correct schema immediately (fixes the issue addressed by fix_dataset.py)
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
        with pdfplumber.open(pdf_path) as pdf:
            token_count = 0

            for i, page in enumerate(pdf.pages):
                words = page.extract_words()
                start_idx = token_count

                for word in words:
                    # Flat list of text strings
                    content["contents"][0]["tokens_layer"]["tokens"].append(word["text"])

                    # Flat list of bounding boxes: [left, top, right, bottom]
                    content["contents"][0]["tokens_layer"]["positions"].append([
                        float(word["x0"]), float(word["top"]),
                        float(word["x1"]), float(word["bottom"])
                    ])
                    token_count += 1

                end_idx = token_count

                # Record token range for this page: [start_index, end_index]
                content["contents"][0]["tokens_layer"]["structures"]["pages"]["structure_value"].append(
                    [start_idx, end_idx]
                )

                # Record page boundaries: [0, 0, width, height]
                content["contents"][0]["tokens_layer"]["structures"]["pages"]["positions"].append(
                    [0.0, 0.0, float(page.width), float(page.height)]
                )

        return content
    except Exception as e:
        return str(e)


def process_single_pdf(ann, pdf_dir):
    """
    Worker function executed by ProcessPoolExecutor to handle a single PDF.
    """
    pdf_path = os.path.join(pdf_dir, ann["name"])

    if not os.path.exists(pdf_path):
        return {"status": "Missing", "content": None}

    result = extract_pdf_content(pdf_path)

    if isinstance(result, dict):
        return {"status": "Success", "content": result}
    else:
        return {"status": "Error", "content": None}


def convert_kleister_labels(in_path, expected_path):
    """
    Reads filenames from in.tsv(.xz) and aligns them with labels from expected.tsv.
    """
    annotations = []
    in_lines = read_lines(in_path)
    exp_lines = read_lines(expected_path)

    for filename_line, labels in zip(in_lines, exp_lines):
        filename = filename_line.split('\t')[0].strip()
        doc_ann = {"name": filename, "annotations": []}

        if labels and labels.strip():
            pairs = labels.strip().split(' ')
            for pair in pairs:
                if '=' in pair:
                    key, value = pair.split('=', 1)
                    doc_ann["annotations"].append({
                        "key": key,
                        "values": [{"value": value.replace('_', ' ')}]
                    })
        annotations.append(doc_ann)

    return annotations


def prepare_due_dataset(repo_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pdf_dir = os.path.join(repo_dir, "documents")
    all_annotations = []

    splits = ['train', 'dev-0']
    for split in splits:
        in_tsv_xz = os.path.join(repo_dir, split, "in.tsv.xz")
        in_tsv = os.path.join(repo_dir, split, "in.tsv")
        expected_tsv_xz = os.path.join(repo_dir, split, "expected.tsv.xz")
        expected_tsv = os.path.join(repo_dir, split, "expected.tsv")

        actual_in = in_tsv_xz if os.path.exists(in_tsv_xz) else in_tsv
        actual_exp = expected_tsv_xz if os.path.exists(expected_tsv_xz) else expected_tsv

        if os.path.exists(actual_in) and os.path.exists(actual_exp):
            print(f"Parsing labels for '{split}' split...")
            split_annotations = convert_kleister_labels(actual_in, actual_exp)
            all_annotations.extend(split_annotations)

    if not all_annotations:
        print("No labels found. Aborting.")
        return

    # 1. Generate document.jsonl (Labels)
    print("\nWriting combined DUE annotations...")
    with open(os.path.join(output_dir, "document.jsonl"), "w") as f:
        for ann in all_annotations:
            f.write(json.dumps(ann) + "\n")

    # 2. Generate documents_content.jsonl (OCR/Layout) with Multiprocessing
    print(f"Extracting layout from PDFs (Parallelized over CPU cores)...")
    statuses = {"Success": 0, "Missing": 0, "Error": 0}

    with open(os.path.join(output_dir, "documents_content.jsonl"), "w") as f:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = [executor.submit(process_single_pdf, ann, pdf_dir) for ann in all_annotations]

            progress_format = "Status: {n_fmt}/{total_fmt} documents processed |{bar}| [{elapsed}<{remaining}, {rate_fmt}]"

            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                               bar_format=progress_format):
                result = future.result()
                statuses[result["status"]] += 1

                if result["content"]:
                    f.write(json.dumps(result["content"]) + "\n")

    print(f"\nFinal Status: {statuses['Success']} Succeeded | {statuses['Missing']} Missing | {statuses['Error']} Errors")
    print(f"DUE dataset preparation complete! Ready for Arctic-TILT.")


if __name__ == "__main__":
    # Ensure dependencies are installed: pip install pdfplumber tqdm codecarbon
    tracker = EmissionsTracker(measure_power_secs=1)

    print("--- Starting Data Processing & Emissions Tracking ---")
    tracker.start()

    try:
        # Update repo_dir and output_dir as needed based on your local environment setup
        prepare_due_dataset(repo_dir="kleister-nda", output_dir="arctic_ready_kleister")
    finally:
        emissions = tracker.stop()

    print("--- Processing Complete ---")
    print(f"Estimated Carbon Emissions for this run: {emissions:.5f} kg CO2eq")