"""Train a lightweight OCR token ranker and evaluate nutrition evidence extraction."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from foodclaims import (EXCLUDED, OCR_NAMES, ROOT, RULES, amount, evaluate, fold, make_examples,
                        ocr, probability, read_jsonl, recognize, tokens_to_nutrition, verdict, write_json,
                        write_jsonl)
GRAM = re.compile(r"^(?:g|克|公克)[.:：]?$", re.I)
HEADER = re.compile(r"^(?:每|/|\d+/)?100\s*(?:g|克|公克)[.:：]?$", re.I)
COMPARATOR = re.compile(r"[<>≤≥‹›~≈]")
NAMES = {
    "sugars": r"\b(?:sugars?|sucres?|zucker|az[úu]cares?|zuccheri|suikers?)\b|糖",
    "fat": OCR_NAMES["fat"],
}
EXCLUDE = EXCLUDED + r"|糖醇|添加糖|飽和|反式|polyol"
FORM = re.compile(r"^(\d{1,3}(?:[.,]\d+)?)\s*(g|克|公克)?[.:：]?$", re.I)


def neighbor(tokens, point, dx, dy):
    return [token for token in tokens if token is not point and
            abs(token["x"] - point["x"]) <= dx and abs(token["y"] - point["y"]) <= dy]


def candidates(tokens, nutrient):
    """Pair plausible amount tokens with a nutrient row and 100 g header."""
    tokens = sorted(tokens or (), key=lambda t: t["x"])
    headers = []
    for token in tokens:
        txt = token["text"].strip("()")
        unit = any(GRAM.fullmatch(other["text"]) and other["x"] > token["x"]
                   for other in neighbor(tokens, token, .11, .024))
        if HEADER.fullmatch(txt) or (re.fullmatch(r"(?:每|/|\d+/)?100", txt) and unit):
            headers.append(token)
    if not headers:
        return []
    results = []
    for token in tokens:
        match = FORM.fullmatch(token["text"].strip("()|"))
        if not match:
            continue
        value = amount(float(match[1].replace(",", ".")))
        if value is None:
            continue
        x, y = token["x"], token["y"]
        neighborhood = neighbor(tokens, token, .85, .065)
        if any(COMPARATOR.search(other["text"]) and 0 < x - other["x"] < .06
               and abs(y - other["y"]) < .018 for other in neighborhood):
            continue
        grams = [other for other in neighborhood if GRAM.fullmatch(other["text"])
                 and abs(y - other["y"]) < .035]
        inline = bool(match[2]) or any(0 < other["x"] - x < .13 for other in grams)
        separate = any(.025 < x - other["x"] < .23 for other in grams)
        if not (inline or separate):
            continue
        above = [header for header in headers if .028 < header["y"] - y < .91]
        if not above:
            continue
        header = min(above, key=lambda t: abs(t["x"] - x) + .05 * (t["y"] - y))
        label_tokens = [other for other in neighborhood if other["x"] < x - .018
                        and re.search(r"[^\W\d_]", other["text"], re.UNICODE)]
        row = [other for other in label_tokens if abs(y - other["y"]) < .037]
        line = " ".join(other["text"] for other in row)
        pattern = NAMES[nutrient]
        label_matches = [other for other in label_tokens if re.search(pattern, other["text"], re.I)]
        if not label_matches and not re.search(pattern, line, re.I):
            continue
        label = min(label_matches or row, key=lambda t: abs(t["y"] - y))
        dx, dy = abs(header["x"] - x), abs(label["y"] - y)
        other_values = [other for other in neighborhood if abs(other["y"] - y) < .025
                        and FORM.fullmatch(other["text"]) and abs(other["x"] - x) > .045]
        same_column = sum(abs(other["x"] - x) < .055 and abs(other["y"] - y) > .02
                          and FORM.fullmatch(other["text"]) is not None for other in tokens)
        features = [1.0, float(inline), float(separate), float(bool(re.search(pattern, line, re.I))),
                    float(bool(re.search(EXCLUDE, line, re.I))), min(dx / .25, 2),
                    dy / .065, header["y"] - y, min(len(other_values), 3) / 3,
                    min(same_column, 8) / 8, min(len(headers), 4) / 4]
        results.append({"value": value, "value_token": token, "label_token": label,
                        "header_token": header, "unit_tokens": grams, "inline_unit": match[2],
                        "features": features})
    return results


def fit(groups, group_weights=None):
    points = []
    for key, options in groups.items():
        if not any(item["match"] for item in options):
            continue
        group_weight = group_weights[key] if group_weights else 1
        for item in options:
            points.append((item["features"], int(item["match"]), group_weight / len(options)))
    if not points or len({y for _, y, _ in points}) < 2:
        raise ValueError("Training needs positive and negative layout candidates.")
    weight = [0.0] * len(points[0][0])
    total = sum(w for _, _, w in points)
    for _ in range(900):
        gradient = [0.0] * len(weight)
        for vector, label, sample_weight in points:
            error = (probability(weight, vector) - label) * sample_weight / total
            for i, value in enumerate(vector):
                gradient[i] += error * value
        weight = [w - .6 * (g + .002 * w) for w, g in zip(weight, gradient, strict=True)]
    return weight


def select(options, weights, floor, margin):
    scores = {}
    for item in options:
        score = probability(weights, item["features"])
        value = item["value"]
        if value not in scores or score > scores[value][0]:
            scores[value] = score, item
    ordered = sorted(scores.values(), key=lambda item: -item[0])
    if not ordered or ordered[0][0] < floor:
        return None
    if len(ordered) > 1 and ordered[0][0] - ordered[1][0] < margin:
        return None
    return dict(ordered[0][1], score=ordered[0][0])


def extract_nutrition(tokens, model):
    extracted = {}
    for nutrient in NAMES:
        item = select(candidates(tokens, nutrient), model["weights"], model["floor"], model["margin"])
        if item is not None:
            extracted[nutrient] = item
    return extracted


def evidence_scores(products, values):
    pairs = [(target, values.get(p["product_id"], {}).get(nutrient))
             for p in products for nutrient, target in p["nutrition"].items() if nutrient in NAMES]
    decided = [(target, value) for target, value in pairs if value is not None]
    correct = sum(abs(target - value) <= .5 for target, value in decided)
    return {"references": len(pairs), "extracted": len(decided), "within_0_5g": correct,
            "evidence_coverage": len(decided) / len(pairs),
            "precision_at_0_5g": correct / len(decided) if decided else None}


def calibrate(groups, weights, baseline, dev):
    base = evidence_scores(dev, baseline)
    configs = []
    for floor in (.30, .40, .50, .60, .70, .80):
        for margin in (.025, .05, .10, .15):
            values = {}
            for p in dev:
                code = p["product_id"]
                values[code] = dict(baseline.get(code, {}))
                for nutrient in NAMES.keys() - values[code].keys():
                    item = select(groups.get((code, nutrient), ()), weights, floor, margin)
                    if item is not None:
                        values[code][nutrient] = item["value"]
            score = evidence_scores(dev, values)
            extra_errors = ((score["extracted"] - score["within_0_5g"])
                            - (base["extracted"] - base["within_0_5g"]))
            key = (score["within_0_5g"] - 2 * extra_errors, -extra_errors, floor, margin)
            configs.append((key, floor, margin, score))
    key, floor, margin, score = max(configs, key=lambda config: config[0])
    return key, {"weights": weights, "floor": floor, "margin": margin}, score


def train_layout(supplement=None):
    data, artifacts = ROOT / "data", ROOT / "artifacts"
    products = read_jsonl(data / "products.jsonl")
    images = {row["product_id"]: row for row in read_jsonl(data / "ocr.jsonl")}
    by_split = {split: [p for p in products if fold(p) == split] for split in ("train", "dev", "test")}
    groups = defaultdict(list)
    for product in by_split["train"] + by_split["dev"]:
        code = product["product_id"]
        for nutrient, reference in product["nutrition"].items():
            for item in candidates(images.get(code, {}).get("tokens"), nutrient):
                groups[(code, nutrient)].append(dict(item, match=abs(item["value"] - reference) <= .11,
                                                       database_reference=reference))
    training_codes = {p["product_id"] for p in by_split["train"]}
    train_groups = {key: options for key, options in groups.items() if key[0] in training_codes}
    baseline = {code: row["nutrition"] for code, row in images.items()}
    supplement_stats = None
    trials = []
    suffix = "_expanded" if supplement else ""
    if supplement:
        supplement_stats, *records = read_jsonl(supplement)
        extra = {("nutrisight", row["group_id"]): row["candidates"] for row in records}
        if len(extra) != len(records) or not extra:
            raise ValueError("Supplement must contain distinct, nonempty training groups.")
        combined = train_groups | extra
        chosen = []
        for factor in (.10, .25, .50, 1.0):
            weights = fit(combined, {key: factor if key in extra else 1.0 for key in combined})
            key, candidate, score = calibrate(groups, weights, baseline, by_split["dev"])
            trials.append({"nutrisight_group_weight": factor, "dev_evidence": score,
                           "objective": key[0], "floor": candidate["floor"], "margin": candidate["margin"]})
            chosen.append((key, factor, candidate))
        _, factor, model = max(chosen, key=lambda item: (item[0], -item[1]))
        model["nutrisight_group_weight"] = factor
    else:
        _, model, _ = calibrate(groups, fit(train_groups), baseline, by_split["dev"])
    write_json(artifacts / f"layout_model{suffix}.json", model)
    annotations = [{"product_id": code, "nutrient": nutrient, "basis": "100g",
                    "split": "train" if code in training_codes else "dev",
                    "annotation_method": "database_value_alignment",
                    "candidates": options} for (code, nutrient), options in groups.items()]
    if not supplement:
        write_jsonl(data / "layout_annotations.jsonl", annotations)
    learned = {}
    for code, image in images.items():
        learned[code] = {nutrient: item["value"] for nutrient, item in
                         extract_nutrition(image["tokens"], model).items()}
    hybrid = {code: dict(values, **baseline[code]) for code, values in learned.items()}
    verifier = {"numeric": [1.0], "text": [0.0] * 5}
    report = {"labels": {"groups": len(annotations), "train_groups_with_match":
                         sum(any(item["match"] for item in items) for items in train_groups.values())},
              "configuration": model, "evidence": {}, "claims": {}}
    if supplement_stats:
        report["supplement"] = supplement_stats
        report["validation_trials"] = trials
    for split in ("dev", "test"):
        report["evidence"][split] = {}
        report["claims"][split] = {}
        for name, values in (("rules", baseline), ("ranker", learned), ("hybrid", hybrid)):
            report["evidence"][split][name] = evidence_scores(by_split[split], values)
            rows = [r for r in make_examples(by_split[split], values) if r["table"] is not None]
            report["claims"][split][name] = {
                "partial_mask": evaluate(rows, verifier, mask_percent=50)[0]["fusion"],
                "full_mask": evaluate(rows, verifier, mask_percent=100)[0]["fusion"],
            }
    write_json(artifacts / f"layout_evaluation{suffix}.json", report)
    return report


def external_audit(model):
    data = ROOT / "data"
    samples = read_jsonl(data / "retail_zh_pilot.jsonl")
    images = {row["listing_id"]: row["tokens"] for row in read_jsonl(data / "retail_zh_ocr.jsonl")}
    rows = []
    for case in samples:
        claim = case["claim"]
        nutrient, threshold, _ = RULES[claim]
        parsed = list(recognize(case["claim_excerpt"].replace("無", "无")))
        recognized = parsed == [claim]
        output = dict(case, parsed_claims=parsed, reference_supplied_prediction=(
            verdict(case["value"], threshold) if recognized else "insufficient"))
        if case["listing_id"] in images:
            tokens = images[case["listing_id"]]
            old = tokens_to_nutrition(tokens)
            item = extract_nutrition(tokens, model).get(nutrient)
            selected = old.get(nutrient, item["value"] if item else None)
            output["image_only"] = {
                "rule_value": old.get(nutrient), "ranker_evidence": item,
                "hybrid_value": selected, "hybrid_prediction": verdict(selected, threshold),
            }
        rows.append(output)
    in_scope = [row for row in rows if row["expected"] in {"supported", "refuted"}]
    report = {"in_scope": len(in_scope), "recognized": sum(row["parsed_claims"] == [row["claim"]] for row in in_scope),
              "reference_supplied_correct": sum(row["reference_supplied_prediction"] == row["expected"] for row in in_scope),
              "image_samples": sum("image_only" in row for row in rows), "rows": rows}
    write_json(ROOT / "artifacts" / "retail_zh_evaluation.json", report)
    print({key: value for key, value in report.items() if key != "rows"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--external", action="store_true")
    action.add_argument("--image", type=Path)
    action.add_argument("--supplement", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "layout_model.json")
    args = parser.parse_args()
    if args.external or args.image:
        model = json.loads(args.model.read_text())
        if args.external:
            external_audit(model)
        else:
            tokens = ocr([args.image])[0]
            evidence = extract_nutrition(tokens, model)
            rules = tokens_to_nutrition(tokens)
            print(json.dumps({"rules": rules, "ranker": evidence,
                              "hybrid": dict({k: v["value"] for k, v in evidence.items()}, **rules)},
                             ensure_ascii=False, indent=2))
    else:
        report = train_layout(args.supplement)
        print(report["labels"], report["configuration"])
        for split in ("dev", "test"):
            for name, result in report["evidence"][split].items():
                claims = report["claims"][split][name]["partial_mask"]
                print(split, name, result, "fusion", claims["coverage"], claims["resolved_accuracy"])
