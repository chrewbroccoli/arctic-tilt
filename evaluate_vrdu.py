import json
import re
import string
import csv
from collections import defaultdict
from difflib import SequenceMatcher
from dateutil import parser  # Make sure to run: pip install python-dateutil


# --- 1. Normalization ---

def normalize_date(date_str: str) -> str:
    """Attempts to semantically parse a date into YYYY-MM-DD format."""
    if not date_str:
        return ""
    try:
        parsed = parser.parse(str(date_str), fuzzy=True)
        return parsed.strftime("%Y-%m-%d")
    except (ValueError, TypeError, OverflowError):
        return str(date_str)


def normalize_by_key(s: str, key: str) -> str:
    """
    Routes normalization: semantic parsing for dates,
    standard VRDU cleaning for everything else.
    """
    if s is None:
        return ""

    s_str = str(s)

    # Semantic Date Normalization
    if "date" in key.lower():
        parsed_date = normalize_date(s_str)
        if parsed_date != s_str:  # If parsing succeeded, return it immediately
            return parsed_date

    # Standard VRDU Text Normalization
    s_str = s_str.lower()
    s_str = re.sub(r'\b(a|an|the)\b', ' ', s_str)
    s_str = s_str.translate(str.maketrans('', '', string.punctuation))
    s_str = ' '.join(s_str.split())
    return s_str


# --- 2. VRDU Metrics (Modified to accept the field key) ---

def _token_f1(gold: str, preds: list[str], key: str) -> float:
    g = normalize_by_key(gold, key).split()
    if not g:
        return 1.0 if not any(normalize_by_key(p, key).split() for p in preds) else 0.0
    best = 0.0
    for p in preds:
        pt = normalize_by_key(p, key).split()
        if not pt: continue
        common = set(g) & set(pt)
        pr, re_score = len(common) / len(pt), len(common) / len(g)
        f1 = (2 * pr * re_score) / (pr + re_score) if (pr + re_score) > 0 else 0.0
        best = max(best, f1)
    return best


def _field_exact_em(g_vals: list[str], p_vals: list[str], key: str) -> float:
    gn = set(normalize_by_key(v, key) for v in g_vals if v)
    pn = set(normalize_by_key(v, key) for v in p_vals if v)
    return 1.0 if gn == pn else 0.0


def _field_token_f1(g_vals: list[str], p_vals: list[str], key: str) -> float:
    if not g_vals: return 1.0 if not p_vals else 0.0
    scores = [_token_f1(gv, p_vals, key) for gv in g_vals]
    return sum(scores) / len(scores)


def _field_substring_match(g_vals: list[str], p_vals: list[str], key: str) -> float:
    gn = [normalize_by_key(v, key) for v in g_vals if v]
    pn = [normalize_by_key(v, key) for v in p_vals if v]
    if not gn: return 1.0 if not pn else 0.0
    return sum(1.0 if any(g in p for p in pn) else 0.0 for g in gn) / len(gn)


def _field_fuzzy_similarity(g_vals: list[str], p_vals: list[str], key: str) -> float:
    gn = [normalize_by_key(v, key) for v in g_vals if v]
    pn = [normalize_by_key(v, key) for v in p_vals if v]
    if not gn or not pn: return 1.0 if not gn and not pn else 0.0
    return sum(max(SequenceMatcher(None, g, p).ratio() for p in pn) for g in gn) / len(gn)


# --- 3. Data Loading ---

def parse_due_annotations(annotations: list) -> dict:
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
    data = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            doc = json.loads(line)
            name = doc["name"]
            annotations = doc.get("annotations", [])
            data[name] = parse_due_annotations(annotations)
    return data


# --- 4. Main Evaluation Logic ---

def evaluate(pred_path: str, gt_path: str, output_csv_path: str = "vrdu_evaluation_results.csv"):
    print(f"Loading predictions from: {pred_path}")
    preds = load_jsonl(pred_path)

    print(f"Loading ground truth from: {gt_path}")
    gts = load_jsonl(gt_path)

    document_ems = []
    document_field_ems = []
    document_field_f1s = []
    document_field_subs = []
    document_field_fuzzys = []

    entity_scores = defaultdict(lambda: {"em": [], "f1": [], "sub": [], "fuzzy": []})

    evaluated_count = 0

    for doc_name, gold in gts.items():
        # ONLY Evaluate documents we generated predictions for
        if doc_name not in preds:
            continue

        evaluated_count += 1
        pred = preds[doc_name]
        gold_fields = set(gold.keys())

        per_field_em, per_field_f1, per_field_sub, per_field_fuzzy = [], [], [], []

        for f in gold_fields:
            gold_vals = gold.get(f, [])
            pred_vals = pred.get(f, [])

            if len(pred_vals) == 0:
                em, f1, sub, fuzzy = 0.0, 0.0, (1.0 if len(gold_vals) == 0 else 0.0), (
                    1.0 if len(gold_vals) == 0 else 0.0)
            else:
                # Pass the field name 'f' down so it knows when to parse dates
                em = _field_exact_em(gold_vals, pred_vals, f)
                f1 = _field_token_f1(gold_vals, pred_vals, f)
                sub = _field_substring_match(gold_vals, pred_vals, f)
                fuzzy = _field_fuzzy_similarity(gold_vals, pred_vals, f)

            per_field_em.append(em)
            per_field_f1.append(f1)
            per_field_sub.append(sub)
            per_field_fuzzy.append(fuzzy)

            entity_scores[f]["em"].append(em)
            entity_scores[f]["f1"].append(f1)
            entity_scores[f]["sub"].append(sub)
            entity_scores[f]["fuzzy"].append(fuzzy)

        avg = lambda x: sum(x) / len(x) if x else 0.0
        doc_field_em = avg(per_field_em)

        document_field_ems.append(doc_field_em)
        document_field_f1s.append(avg(per_field_f1))
        document_field_subs.append(avg(per_field_sub))
        document_field_fuzzys.append(avg(per_field_fuzzy))
        document_ems.append(1.0 if doc_field_em == 1.0 else 0.0)

    # --- 5. Final Aggregation & Output ---

    macro_avg = lambda x: sum(x) / len(x) if x else 0.0

    print("\n" + "=" * 60)
    print("                VRDU EVALUATION RESULTS")
    print("=" * 60)
    print(f"Documents evaluated: {evaluated_count}")

    print(f"\n--- Entity-Level Metrics ---")
    entity_results = []
    for key, scores in sorted(entity_scores.items()):
        em = macro_avg(scores["em"])
        f1 = macro_avg(scores["f1"])
        sub = macro_avg(scores["sub"])
        fuzzy = macro_avg(scores["fuzzy"])
        support = len(scores["em"])
        entity_results.append([key, em, f1, sub, fuzzy, support])

        print(f"{key:<20} | EM: {em:.4f} | F1: {f1:.4f} | Sub: {sub:.4f} | Fuzzy: {fuzzy:.4f} | Support: {support}")

    print(f"\n--- Macro Metrics (Averaged per document) ---")
    print(f"Subset Exact Match (All Fields 100% Correct): {macro_avg(document_ems):.4f}")
    print(f"Average Field EM:                           {macro_avg(document_field_ems):.4f}")
    print(f"Average Field F1:                           {macro_avg(document_field_f1s):.4f}")
    print(f"Average Field Substring:                    {macro_avg(document_field_subs):.4f}")
    print(f"Average Field Fuzzy:                        {macro_avg(document_field_fuzzys):.4f}")
    print("=" * 60)

    try:
        with open(output_csv_path, mode='w', newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                ["Level", "Entity Key / Metric", "Exact Match", "Token F1", "Substring Match", "Fuzzy Match",
                 "Support / Info"])

            for row in entity_results:
                writer.writerow(
                    ["Entity", row[0], f"{row[1]:.4f}", f"{row[2]:.4f}", f"{row[3]:.4f}", f"{row[4]:.4f}", row[5]])

            writer.writerow([])

            writer.writerow(["Macro", "Average Field Metrics", f"{macro_avg(document_field_ems):.4f}",
                             f"{macro_avg(document_field_f1s):.4f}", f"{macro_avg(document_field_subs):.4f}",
                             f"{macro_avg(document_field_fuzzys):.4f}", ""])
            writer.writerow(["Macro", "Subset Exact Match", f"{macro_avg(document_ems):.4f}", "", "", "",
                             "Requires perfect EM on all doc fields"])

        print(f"\n[SUCCESS] Results successfully saved to {output_csv_path}")
    except Exception as e:
        print(f"\n[ERROR] Failed to save CSV: {e}")

if __name__ == "__main__":
    # Update these paths
    PREDICTIONS_PATH = "predictions/vrdu_registrations.jsonl"
    GROUND_TRUTH_PATH = "arctic_ready_vrdu_registration/document.jsonl"
    OUTPUT_CSV_PATH = "results_vrdu.csv"

    evaluate(PREDICTIONS_PATH, GROUND_TRUTH_PATH, OUTPUT_CSV_PATH)