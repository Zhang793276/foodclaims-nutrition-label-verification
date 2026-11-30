"""Train and evaluate Chinese nutrition claim verification with table and photo evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
RULES = {
    "sugar_free": ("sugars", 0.5, ("无糖", "零糖", "0糖", "不含糖")),
    "low_sugar": ("sugars", 5.0, ("低糖", "糖分低", "低含糖量")),
    "fat_free": ("fat", 0.5, ("无脂肪", "零脂肪", "0脂肪", "不含脂肪")),
    "low_fat": ("fat", 3.0, ("低脂肪", "低脂", "脂肪含量低")),
}
CLASSES = ("supported", "refuted", "insufficient")
MODES = ("text", "table", "image", "fusion")
TEMPLATES = {
    "train": ("这款食品主打{claim}。", "商品卖点为{claim}，欢迎选购。"),
    "dev": ("适合偏爱{claim}食品的顾客。",),
    "test": ("选购提示：本品{claim}。",),
}
OCR_NAMES = {
    "sugars": r"\b(?:sugars?|sucres?|zu(c)?ker|az[úu]cares?|zuccheri|suikers?)\b|糖",
    "fat": r"\b(?:total fat|fat|mati[eè]res? grasses?|lipides?|fett|grasas?|grassi|vetten?)\b|脂肪",
}
EXCLUDED = r"satur|trans|added|ajout|añad|gesätt|koolhydr|碳水|反式|饱和|添加"
AMOUNT = re.compile(r"^(\d{1,3}(?:[.,]\d+)?)\s*(g|克)?$", re.I)
ENGLISH_CLAIMS = {
    "sugar_free": r"\b(?:sugar[-\s]+free|zero\s+sugar)\b",
    "low_sugar": r"\blow[-\s]+sugar\b",
    "fat_free": r"\b(?:fat[-\s]+free|zero\s+fat|0\s*%\s*fat)\b",
    "low_fat": r"\blow[-\s]+fat\b",
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_json(path, contents):
    Path(path).write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n")


def bucket(value):
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) % 100


def fold(row):
    # Group spelling/case variants of a named product even if they have distinct barcodes.
    name = unicodedata.normalize("NFKC", row.get("name") or "").casefold()
    key = "".join(char for char in name if char.isalnum()) or row["product_id"]
    number = bucket("split:" + key)
    return "train" if number < 70 else "dev" if number < 85 else "test"


def amount(value):
    if type(value) in (int, float) and 0 <= value <= 100:
        return float(value)
    return None


def recognize(text):
    text = unicodedata.normalize("NFKC", text)
    # Only affirmative, standalone nutrient claims are in scope.
    if re.search(r"无添加糖|不添加糖|零蔗糖|0蔗糖|糖醇|非低|并非|不算|不是|不属|不保证|是否|能否|[?？]|减糖|减脂|更低|较低|未宣称|无低|\b(?:not|no added sugar|reduced fat|reduced sugar)\b", text, re.I):
        return
    for key, (_, _, terms) in RULES.items():
        if any(term in text for term in terms) or re.search(ENGLISH_CLAIMS[key], text, re.I):
            yield key


def tokens_to_nutrition(tokens):
    if not tokens:
        return {}
    rows = []
    for token in sorted(tokens, key=lambda item: -item["y"]):
        nearest = next((row for row in rows
                        if abs(row[0]["y"] - token["y"]) < max(0.006, token["height"] * 0.57)), None)
        if nearest is None:
            rows.append([token])
        else:
            nearest.append(token)
    for row in rows:
        row.sort(key=lambda token: token["x"])

    anchors = []
    candidates = defaultdict(list)
    for row in rows:
        line = " ".join(token["text"] for token in row).lower()
        for index, token in enumerate(row):
            pair = row[index:index + 2]
            joined = "".join(t["text"] for t in pair).casefold()
            if re.match(r"^(?:/|每)?100(?:g\b|克)", joined):
                # Ignore footer prose and percent-intake reference sentences.
                if len(row) <= 14 and not re.search(r"reference|référence|apport|每日", line):
                    anchors.append((token["x"], token["y"]))
        if re.search(EXCLUDED, line, re.I):
            continue
        for nutrient, pattern in OCR_NAMES.items():
            if not re.search(pattern, line, re.I):
                continue
            for index, token in enumerate(row):
                if index > 0 and row[index - 1]["text"] in {"<", ">", "≤", "≥", "~", "≈"}:
                    continue
                match = AMOUNT.fullmatch(token["text"].strip("():|"))
                if not match:
                    continue
                if not match[2] and (index + 1 == len(row) or row[index + 1]["text"].lower() not in {"g", "克"}):
                    continue
                value = amount(float(match[1].replace(",", ".")))
                if value is not None:
                    candidates[nutrient].append((token["x"], token["y"], value))

    output = {}
    for nutrient, values in candidates.items():
        ranked = sorted((abs(x - ax), ay - y, value)
                        for x, y, value in values for ax, ay in anchors
                        if 0 < ay - y < 0.84 and abs(x - ax) < 0.16)
        if not ranked:
            continue
        if any(value != ranked[0][2] and distance - ranked[0][0] < 0.035
               for distance, _, value in ranked[1:]):
            continue
        output[nutrient] = ranked[0][2]
    if len(output) < len(OCR_NAMES):
        for nutrient, value in recover_nutrition_columns(tokens).items():
            output.setdefault(nutrient, value)
    return output


def recover_nutrition_columns(tokens):
    """Recover values when wrapped OCR rows defeat the first table parser."""
    ordered = sorted(tokens, key=lambda token: token["x"])
    anchors = []
    for token in ordered:
        word = token["text"].casefold().strip("():")
        if re.fullmatch(r"(?:\d+/|/|每)?100\s*(?:g|克)", word):
            anchors.append(token)
        elif re.fullmatch(r"(?:\d+/|/|每)?100", word):
            if any(other["text"].casefold().strip(":") in {"g", "克"}
                   and abs(other["y"] - token["y"]) < .018
                   and 0 < other["x"] - token["x"] < .07 for other in ordered):
                anchors.append(token)
    if not anchors:
        return {}
    candidates = defaultdict(set)
    single_column = defaultdict(list)
    heading = anchors[0]
    header_text = " ".join(token["text"] for token in ordered
                           if abs(token["y"] - heading["y"]) < .035)
    energy_labels = [token for token in ordered
                     if .02 < heading["y"] - token["y"] < .17
                     and re.search(r"^(?:énergie|energie|energy|energia|valor)$", token["text"], re.I)]
    centered_header = (len(anchors) == 1 and bool(energy_labels)
                       and re.search(r"\b(?:pour|per|pro|por)\s*100\s*g\b", header_text, re.I)
                       and not re.search(r"portion|serving|\d+\s*%|[/%±]\s*\d+",
                                         header_text, re.I))
    for token in ordered:
        match = AMOUNT.fullmatch(token["text"].strip("():|"))
        if not match:
            continue
        x, y = token["x"], token["y"]
        row = [other for other in ordered if abs(other["y"] - y) <= max(.012, min(.032, token["height"] * 1.10))]
        if any(re.search(r"[<>≤≥‹›~≈]", other["text"]) and 0 < x - other["x"] < .06 for other in row):
            continue
        unit = match[2] or any(other["text"].casefold() in {"g", "克"} and
                              0 < other["x"] - x < .10 for other in row)
        unit_column = any(other["text"].casefold() in {"g", "克"} and
                          .045 < x - other["x"] < .18 for other in row)
        if not unit and not unit_column:
            continue
        line = " ".join(other["text"] for other in row if other["x"] < x - .025)
        if re.search(EXCLUDED, line, re.I):
            continue
        value = amount(float(match[1].replace(",", ".")))
        if value is None:
            continue
        if centered_header and unit and .045 < heading["y"] - y < .87:
            same_row = [other for other in row if other is not token
                        and AMOUNT.fullmatch(other["text"])
                        and abs(other["x"] - x) > .06]
            if not same_row and line:
                single_column[round(x / .06)].append((line, value))
        for anchor in anchors:
            if not (.045 < anchor["y"] - y < .87 and abs(anchor["x"] - x) < .085):
                continue
            for nutrient, pattern in OCR_NAMES.items():
                if re.search(pattern, line, re.I):
                    candidates[nutrient].add(value)
    columns = [rows for rows in single_column.values() if len(rows) >= 3]
    if len(columns) == 1:
        for nutrient, pattern in OCR_NAMES.items():
            if nutrient not in candidates:
                candidates[nutrient].update(value for line, value in columns[0]
                                            if re.search(pattern, line, re.I))
    return {nutrient: next(iter(values)) for nutrient, values in candidates.items() if len(values) == 1}


def ocr(paths, *, language=None):
    binary = ROOT / "artifacts" / "vision_ocr"
    source = ROOT / "scripts" / "vision_ocr.swift"
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        binary.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="foodclaims-swift-") as cache:
            subprocess.run(["swiftc", "-module-cache-path", cache,
                            str(source), "-o", str(binary)], check=True)
    env = os.environ.copy()
    if language:
        env["FOOD_OCR_LANGUAGE"] = language
    result = subprocess.run([str(binary), *map(str, paths)], capture_output=True, text=True,
                            check=True, env=env)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return [json.loads(line) for line in result.stdout.splitlines()]


def extract_images():
    photos = sorted((ROOT / "data" / "photos").glob("*.jpg"))
    if not photos:
        raise SystemExit("No photos available in data/photos.")
    rows = []
    for start in range(0, len(photos), 20):
        batch = photos[start:start + 20]
        for path, tokens in zip(batch, ocr(batch), strict=True):
            rows.append({"product_id": path.stem, "tokens": tokens,
                         "nutrition": tokens_to_nutrition(tokens)})
    if not any(row["tokens"] for row in rows):
        raise SystemExit("OCR did not recognize text in any image. Check macOS Vision availability.")
    write_jsonl(ROOT / "data" / "ocr.jsonl", rows)
    print(f"{len(rows)} images, {sum(bool(row['nutrition']) for row in rows)} with extracted nutrients")


def reparse_images():
    path = ROOT / "data" / "ocr.jsonl"
    rows = read_jsonl(path)
    for row in rows:
        row["nutrition"] = tokens_to_nutrition(row["tokens"])
    write_jsonl(path, rows)
    print(f"{len(rows)} images, {sum(bool(row['nutrition']) for row in rows)} with extracted nutrients")


def make_examples(products, extracted):
    examples = []
    for row in products:
        product_id = row["product_id"]
        split = fold(row)
        for claim, (nutrient, threshold, synonyms) in RULES.items():
            key = f"{product_id}:{claim}"
            templates = TEMPLATES[split]
            text = templates[bucket("template:" + key) % len(templates)].format(
                claim=synonyms[bucket("word:" + key) % len(synonyms)])
            if list(recognize(text) or ()) != [claim]:
                raise ValueError(f"Unrecognized generated claim: {text}")
            table = amount(row["nutrition"].get(nutrient))
            photo = amount(extracted.get(product_id, {}).get(nutrient))
            label = verdict(table, threshold)
            examples.append({"product_id": product_id, "split": split, "claim": claim,
                             "text": text, "table": table, "image": photo, "label": label})
    return examples


def verdict(value, threshold):
    if value is None:
        return "insufficient"
    return "supported" if value <= threshold else "refuted"


def evidence(row, mode, hide_table=False):
    table = None if hide_table else row["table"]
    photo = row["image"]
    if mode == "table" or (mode == "fusion" and table is not None):
        return table, "table"
    if mode in {"image", "fusion"}:
        return photo, "image"
    return None, None


def features(claim, value):
    values = [1.0, *(float(claim == name) for name in RULES)]
    if value is not None:
        threshold = RULES[claim][1]
        # A continuous feature supplies distance information without giving the class bit.
        values.append(max(-5.0, min(5.0, math.log((value + 0.1) / (threshold + 0.1)))))
    return values


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-40, min(40, value))))


def probability(weights, inputs):
    return sigmoid(sum(weight * value for weight, value in zip(weights, inputs, strict=True)))


def fit(training, text_only):
    rows = []
    get_features = features if text_only else boundary_features
    for row in training:
        label = row["label"]
        if label == "insufficient":
            continue
        target = int(label == "supported")
        rows.append((get_features(row["claim"], None if text_only else row["table"]), target, 1.0))
        if not text_only and row["image"] is not None:
            rows.append((get_features(row["claim"], row["image"]), target, 0.25))
    counts = Counter()
    for _, label, weight in rows:
        counts[label] += weight
    if len(counts) != 2:
        raise ValueError("Training needs supported and refuted examples.")
    weights = [0.0] * len(rows[0][0])
    for _ in range(600):
        gradient = [0.0] * len(weights)
        for inputs, target, weight in rows:
            error = weight * (probability(weights, inputs) - target) / (2 * counts[target])
            for index, value in enumerate(inputs):
                gradient[index] += error * value
        weights = [weight - 0.35 * (delta + 0.001 * weight)
                   for weight, delta in zip(weights, gradient, strict=True)]
        if not text_only:
            weights[0] = max(0.01, weights[0])
    return weights


def boundary_features(claim, value):
    # The slope is learned, and the decision boundary stays at the published threshold.
    return [-features(claim, value)[-1]]


def predict(row, mode, models, masked=False):
    value, source = evidence(row, mode, masked)
    if mode != "text" and value is None:
        return "insufficient", None, None
    weights = models["text" if mode == "text" else "numeric"]
    anchored = mode != "text" and len(weights) == 1
    inputs = boundary_features(row["claim"], value) if anchored else features(row["claim"], value)
    score = probability(weights, inputs)
    if anchored:
        return verdict(value, RULES[row["claim"]][1]), source, score
    return ("supported" if score >= 0.5 else "refuted"), source, score


def metrics(gold, predicted):
    matrix = {label: {other: 0 for other in CLASSES} for label in CLASSES}
    for label, result in zip(gold, predicted, strict=True):
        matrix[label][result] += 1
    scores = {}
    for label in CLASSES:
        hit = matrix[label][label]
        actual = sum(matrix[label].values())
        selected = sum(matrix[other][label] for other in CLASSES)
        scores[label] = {"support": actual, "precision": hit / selected if selected else 0,
                         "recall": hit / actual if actual else 0,
                         "f1": 2 * hit / (actual + selected) if actual + selected else 0}
    present = [score["f1"] for score in scores.values() if score["support"]]
    resolved = [index for index, result in enumerate(predicted) if result != "insufficient"]
    return {"n": len(gold), "accuracy": sum(matrix[label][label] for label in CLASSES) / len(gold),
            "macro_f1": sum(present) / len(present), "coverage": len(resolved) / len(gold),
            "resolved_accuracy": (sum(gold[i] == predicted[i] for i in resolved) / len(resolved)
                                  if resolved else None),
            "per_class": scores, "confusion": matrix}


def evaluate(rows, models, mask_percent=0):
    predictions = {mode: [] for mode in (*MODES, "rule_table", "rule_fusion")}
    details = []
    for row in rows:
        masked = bucket("mask:" + row["product_id"]) < mask_percent
        record = dict(row, masked_table=masked, mask_percent=mask_percent)
        for mode in predictions:
            if mode.startswith("rule_"):
                value, source = evidence(row, mode.removeprefix("rule_"), masked)
                answer = verdict(value, RULES[row["claim"]][1])
                score = None
            else:
                answer, source, score = predict(row, mode, models, masked)
            predictions[mode].append(answer)
            record[mode] = {"label": answer, "source": source, "support_score": score}
        details.append(record)
    return {mode: metrics([row["label"] for row in rows], results)
            for mode, results in predictions.items()}, details


def train():
    products = read_jsonl(ROOT / "data" / "products.jsonl")
    ocr_path = ROOT / "data" / "ocr.jsonl"
    extracted = {row["product_id"]: row["nutrition"] for row in read_jsonl(ocr_path)} if ocr_path.exists() else {}
    rows = make_examples(products, extracted)
    partitions = {name: [row for row in rows if row["split"] == name] for name in TEMPLATES}
    models = {"text": fit(partitions["train"], True), "numeric": fit(partitions["train"], False)}
    report = {"dataset": {"products": len(products), "images_ocr": len(extracted),
                          "images_with_value": sum(bool(values) for values in extracted.values()),
                          "splits": {name: {"products": len({row["product_id"] for row in part}),
                                            "labels": dict(Counter(row["label"] for row in part))}
                                     for name, part in partitions.items()}}}
    details = []
    for split in ("dev", "test"):
        report[split], records = evaluate(partitions[split], models)
        details.extend(records)
    masked = [row for row in partitions["test"] if row["table"] is not None]
    report["test_half_masked_table"], records = evaluate(masked, models, mask_percent=50)
    report["test_half_masked_products"] = len({row["product_id"] for row in records if row["masked_table"]})
    details.extend(records)
    report["test_masked_table"], records = evaluate(masked, models, mask_percent=100)
    details.extend(records)
    paired = [row for row in masked if row["image"] is not None]
    if paired:
        comparable = {(row["product_id"], RULES[row["claim"]][0]): (row["image"], row["table"])
                      for row in paired}
        deviations = [abs(image - table) for image, table in comparable.values()]
        report["test_ocr_paired"] = {
            "claims": len(paired), "product_nutrients": len(comparable),
            "products": len({row["product_id"] for row in paired}),
            "within_0_5g": sum(delta <= 0.5 for delta in deviations) / len(deviations),
            "mean_absolute_error_g_per_100g": sum(deviations) / len(deviations),
        }
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    write_json(output / "model.json", models)
    write_json(output / "metrics.json", report)
    write_jsonl(output / "predictions.jsonl", details)
    write_jsonl(ROOT / "data" / "examples.jsonl", rows)
    print(json.dumps({name: {mode: {"macro_f1": round(metric["macro_f1"], 4),
                                  "coverage": round(metric["coverage"], 4)}
                                for mode, metric in report[name].items()}
                      for name in ("test", "test_half_masked_table", "test_masked_table")},
                     ensure_ascii=False, indent=2))


def verify(text, table, image, *, ocr_language=None):
    chinese = ocr_language in {"zh-Hant", "zh-Hans"}
    if chinese:
        from zh_nutrition import chinese_nutrition, normalize_chinese_claim
        text = normalize_chinese_claim(text)
    claims = list(recognize(text))
    if not claims:
        return [{"label": "insufficient", "reason": "unsupported_or_ambiguous_claim"}]
    models = json.loads((ROOT / "artifacts" / "model.json").read_text())
    from_image = {}
    if image:
        tokens = ocr([image], language=ocr_language)[0]
        from_image = chinese_nutrition(tokens) if chinese else tokens_to_nutrition(tokens)
    findings = []
    for claim in claims:
        nutrient, threshold, _ = RULES[claim]
        row = {"claim": claim, "table": amount(table.get(nutrient)), "image": from_image.get(nutrient)}
        value, _ = evidence(row, "fusion")
        label, source, score = predict(row, "fusion", models)
        table_label = verdict(row["table"], threshold)
        photo_label = verdict(row["image"], threshold)
        findings.append({"claim": claim, "label": label, "source": source, "value_g_per_100g": value,
                         "threshold_g_per_100g": threshold, "support_score": score,
                         "rule_label": verdict(value, threshold),
                         "table_g_per_100g": row["table"], "ocr_g_per_100g": row["image"],
                         "evidence_conflict": (table_label != photo_label
                                               if row["table"] is not None and row["image"] is not None
                                               else None)})
    return findings


def audit():
    cases = read_jsonl(ROOT / "data" / "retail_audit.jsonl")
    results = [dict(case, findings=verify(case["claim_excerpt"], case["nutrition_100g"], None))
               for case in cases]
    for row in results:
        if len(row["findings"]) != 1 or row["findings"][0].get("claim") != row["claim_type"]:
            raise ValueError(f"Audit claim recognition mismatch: {row['source_url']}")
    summary = {"cases": len(results),
               "learned_correct": sum(row["findings"][0]["label"] == row["expected"] for row in results),
               "rule_correct": sum(row["findings"][0]["rule_label"] == row["expected"] for row in results),
               "results": results}
    write_json(ROOT / "artifacts" / "retail_audit.json", summary)
    print(json.dumps({key: summary[key] for key in ("cases", "learned_correct", "rule_correct")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ocr")
    sub.add_parser("reparse-ocr")
    sub.add_parser("train")
    sub.add_parser("audit")
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("text")
    verify_parser.add_argument("--table-100g", type=json.loads, default={})
    verify_parser.add_argument("--image", type=Path)
    verify_parser.add_argument("--ocr-language", choices=["zh-Hant", "zh-Hans"])
    args = parser.parse_args()
    if args.command == "ocr":
        extract_images()
    elif args.command == "reparse-ocr":
        reparse_images()
    elif args.command == "train":
        train()
    elif args.command == "audit":
        audit()
    else:
        if not isinstance(args.table_100g, dict):
            parser.error("--table-100g must be a JSON object")
        print(json.dumps(verify(args.text, args.table_100g, args.image, ocr_language=args.ocr_language),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
