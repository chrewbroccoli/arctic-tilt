import json
import re
import string
import csv
from collections import defaultdict
from dateutil import parser

# --- 1. Normalization Functions ---

WORD_TO_NUM = {
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
    'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
    'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90
}


def parse_number_from_text(text: str) -> str:
    """Helper to extract or convert numbers from text."""
    text = text.lower()
    # First, try to find numeric digits
    digits = re.findall(r'\d+', text)
    if digits:
        return digits[0]

    # Otherwise, try to sum up word values
    words = re.findall(r'[a-z]+', text)
    total = 0
    current = 0
    for w in words:
        if w in WORD_TO_NUM:
            current += WORD_TO_NUM[w]
        elif w == 'hundred':
            current *= 100
        elif w == 'and':
            continue
    total += current
    return str(total) if total > 0 else ""


def normalize_term(term_str: str) -> str:
    """
    Normalizes 'term' values to {number}_{units}.
    Example: 'eleven months' -> '11_months', 'five (5) years' -> '5_years'
    """
    if not term_str:
        return ""
    term_str = term_str.lower()

    # Identify the unit
    units_match = re.search(r'(year|month|day|week|hour)s?', term_str)
    unit = units_match.group(0) if units_match else ""

    # Identify the number
    number_str = term_str[:units_match.start()] if unit else term_str
    num = parse_number_from_text(number_str)

    if num and unit:
        return f"{num}_{unit}"
    elif unit:
        return unit
    else:
        # Fallback to general formatting if pattern isn't matched
        return normalize_general_attribute(term_str)


def normalize_date(date_str: str) -> str:
    """
    Normalizes expected dates to YYYY-MM-DD.
    """
    if not date_str:
        return ""
    try:
        parsed = parser.parse(date_str, fuzzy=True)
        return parsed.strftime("%Y-%m-%d")
    except (ValueError, TypeError, OverflowError):
        return normalize_general_attribute(date_str)


def normalize_general_attribute(s: str) -> str:
    """
    General normalization: replaces spaces and colons with underscores.
    """
    if s is None:
        return ""
    s = str(s).strip().lower()
    # Replace one or more spaces with a single underscore
    s = re.sub(r'\s+', '_', s)
    # Replace colons with underscores
    s = s.replace(':', '_')
    return s


def apply_kleister_normalization(key: str, val: str) -> str:
    """Routes the value to the correct normalization method based on the attribute key."""
    if not val:
        return ""

    key_lower = key.lower()
    if key_lower == "term":
        return normalize_term(val)
    elif "date" in key_lower:
        return normalize_date(val)
    else:
        return normalize_general_attribute(val)


# --- 2. Helper Functions ---

def parse_due_annotations(annotations: list) -> dict:
    """
    Converts DUE-format annotations into a flat dictionary.
    """
    parsed = defaultdict(list)
    for ann in annotations:
        key = ann.get("key")
        if not key:
            continue
        for val_dict in ann.get("values", []):
            val = val_dict.get("value")
            if val:
                parsed[key].append(val)
    return dict(parsed)


def load_jsonl(filepath: str) -> dict:
    """Loads a JSONL file and returns a mapping of filename -> flat annotations."""
    data = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            doc = json.loads(line)
            name = doc["name"]
            annotations = doc.get("annotations", [])
            data[name] = parse_due_annotations(annotations)
    return data


# --- 3. Main Evaluation Logic ---

def evaluate(pred_path: str, gt_path: str, output_csv_path: str = "evaluation_results.csv"):
    print(f"Loading predictions from: {pred_path}")
    preds = load_jsonl(pred_path)

    print(f"Loading ground truth from: {gt_path}")
    gts = load_jsonl(gt_path)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Entity-level trackers
    entity_tp = defaultdict(int)
    entity_fp = defaultdict(int)
    entity_fn = defaultdict(int)

    document_f1s = []
    document_ems = []
    document_field_ems = []

    # Evaluate document by document
    for doc_name, gold in gts.items():
        if doc_name not in preds:
            print(f"Warning: {doc_name} not found in predictions. Scoring as 0.")
            pred = {}
        else:
            pred = preds[doc_name]

        tp, fp, fn = 0, 0, 0

        # Calculate metrics for fields present in ground truth
        for key, gt_val in gold.items():
            if not gt_val:
                continue

            pred_val = pred.get(key, [])

            if not pred_val:
                fn += 1
                entity_fn[key] += 1
            else:
                # Apply strictly requested Kleister NDA normalization
                norm_gt = set(apply_kleister_normalization(key, x) for x in gt_val if x)
                norm_pred = set(apply_kleister_normalization(key, x) for x in pred_val if x)

                if norm_gt == norm_pred:
                    tp += 1
                    entity_tp[key] += 1
                else:
                    fp += 1
                    entity_fp[key] += 1

                    # Penalize for predicted fields not in ground truth
        for pred_key in pred:
            if pred_key not in gold and pred.get(pred_key):
                fp += 1
                entity_fp[pred_key] += 1

        # Track global counts for micro-average
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # Calculate Document-level metrics
        doc_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        doc_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        doc_f1 = 2 * (doc_precision * doc_recall) / (doc_precision + doc_recall) if (
                                                                                            doc_precision + doc_recall) > 0 else 0.0

        document_f1s.append(doc_f1)
        document_ems.append(1.0 if doc_f1 == 1.0 else 0.0)
        document_field_ems.append(doc_precision)

    # --- 4. Final Aggregation ---

    macro_f1 = sum(document_f1s) / len(document_f1s) if document_f1s else 0.0
    macro_em = sum(document_ems) / len(document_ems) if document_ems else 0.0
    macro_field_em = sum(document_field_ems) / len(document_field_ems) if document_field_ems else 0.0

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (
                                                                                                  micro_precision + micro_recall) > 0 else 0.0

    # Calculate Entity-level metrics
    entity_metrics = {}
    all_keys = set(entity_tp.keys()) | set(entity_fp.keys()) | set(entity_fn.keys())

    for key in sorted(all_keys):
        e_tp = entity_tp[key]
        e_fp = entity_fp[key]
        e_fn = entity_fn[key]

        e_prec = e_tp / (e_tp + e_fp) if (e_tp + e_fp) > 0 else 0.0
        e_rec = e_tp / (e_tp + e_fn) if (e_tp + e_fn) > 0 else 0.0
        e_f1 = 2 * (e_prec * e_rec) / (e_prec + e_rec) if (e_prec + e_rec) > 0 else 0.0

        entity_metrics[key] = {
            "Precision": e_prec,
            "Recall": e_rec,
            "F1": e_f1,
            "Support": e_tp + e_fn  # Number of true instances
        }

    average_entity_f1 = sum(m["F1"] for m in entity_metrics.values()) / len(entity_metrics) if entity_metrics else 0.0

    # Output to Console
    print("\n" + "=" * 50)
    print("                EVALUATION RESULTS")
    print("=" * 50)
    print(f"Documents evaluated: {len(gts)}")

    print(f"\n--- Entity-Level Metrics ---")
    for key, metrics in entity_metrics.items():
        print(
            f"{key:<20} | Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f} | F1: {metrics['F1']:.4f} | Support: {metrics['Support']}")
    print("-" * 50)
    print(f"Average Entity F1:   {average_entity_f1:.4f}")

    print(f"\n--- Macro Metrics (Averaged per document) ---")
    print(f"Average Field F1:    {macro_f1:.4f}")
    print(f"Average Field EM:    {macro_field_em:.4f}")
    print(f"Subset Exact Match:  {macro_em:.4f}")

    print(f"\n--- Micro Metrics (Aggregated across dataset) ---")
    print(f"Micro Precision:     {micro_precision:.4f} ({total_tp} TP, {total_fp} FP)")
    print(f"Micro Recall:        {micro_recall:.4f} ({total_tp} TP, {total_fn} FN)")
    print(f"Micro F1:            {micro_f1:.4f}")
    print("=" * 50)

    # --- 5. Output to CSV ---
    try:
        with open(output_csv_path, mode='w', newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)

            # Write Header
            writer.writerow(["Level", "Metric / Entity Key", "Precision", "Recall", "F1 Score", "Support / Extra Info"])

            # Write Entity-Level Metrics
            for key, metrics in entity_metrics.items():
                writer.writerow([
                    "Entity",
                    key,
                    f"{metrics['Precision']:.4f}",
                    f"{metrics['Recall']:.4f}",
                    f"{metrics['F1']:.4f}",
                    metrics['Support']
                ])

            writer.writerow([])  # Empty row separator

            # Write Macro Metrics
            writer.writerow(["Macro", "Average Entity F1", "", "", f"{average_entity_f1:.4f}", ""])
            writer.writerow(["Macro", "Average Field F1", "", "", f"{macro_f1:.4f}", ""])
            writer.writerow(["Macro", "Average Field EM", "", "", f"{macro_field_em:.4f}", ""])
            writer.writerow(["Macro", "Subset Exact Match", "", "", f"{macro_em:.4f}", ""])

            writer.writerow([])  # Empty row separator

            # Write Micro Metrics
            writer.writerow([
                "Micro",
                "Overall Micro Metrics",
                f"{micro_precision:.4f}",
                f"{micro_recall:.4f}",
                f"{micro_f1:.4f}",
                f"TP: {total_tp} | FP: {total_fp} | FN: {total_fn}"
            ])

        print(f"\n[SUCCESS] Results successfully saved to {output_csv_path}")
    except Exception as e:
        print(f"\n[ERROR] Failed to save CSV: {e}")


if __name__ == "__main__":
    # Point these paths to your generated files
    PREDICTIONS_PATH = "predictions/vllm_predictions_2026-05-21 18:49:44.789736.jsonl"
    GROUND_TRUTH_PATH = "arctic_ready_kleister/document.jsonl"
    OUTPUT_CSV_PATH = "results_kleister.csv"

    evaluate(PREDICTIONS_PATH, GROUND_TRUTH_PATH, OUTPUT_CSV_PATH)
