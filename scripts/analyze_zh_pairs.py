"""Analyze paired verification predictions without running inference."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from foodclaims import write_json


def load(path):
    return json.loads(path.read_text())


def index(rows):
    by_id = {row["pair_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate prediction IDs.")
    return by_id


def proportion(successes, total):
    result = {"successes": successes, "total": total, "rate": None, "wilson_95": None}
    if total:
        rate = successes / total
        z = 1.959963984540054
        denominator = 1 + z * z / total
        center = (rate + z * z / (2 * total)) / denominator
        radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
        result.update(rate=rate, wilson_95=[max(0, center - radius), min(1, center + radius)])
    return result


def assess(gold, outcome, value, nutrient):
    decided = outcome != "insufficient"
    correct = outcome == gold["expected"]
    if gold["subset"] == "core":
        numeric = (value is not None and nutrient == gold["nutrient"]
                   and abs(value - gold["printed_value_g"]) <= 0.5)
        return {
            "decided": decided, "correct": correct, "numeric_match": numeric,
            "joint_match": correct and bool(numeric),
            "correct_with_wrong_or_missing_reading": correct and not numeric,
        }
    return {"incorrect_decision": decided, "false_support": outcome == "supported"}


def summarize(cases, assessment):
    report = {}
    for subset in sorted({r["subset"] for r in cases.values()}):
        rows = [assessment[k] for k, row in cases.items() if row["subset"] == subset]
        report[subset] = {
            name: proportion(sum(r[name] for r in rows), len(rows)) for name in rows[0]
        }
        if subset == "core":
            report[subset]["accuracy_among_decided"] = proportion(
                sum(r["correct"] for r in rows), sum(r["decided"] for r in rows)
            )
    return report


def paired(cases, before, after):
    comparisons = {}
    for subset in sorted({row["subset"] for row in cases.values()}):
        ids = [k for k, row in cases.items() if row["subset"] == subset]
        scores = ("decided", "correct", "joint_match") if subset == "core" else ("incorrect_decision",)
        comparisons[subset] = {}
        for metric in scores:
            count = Counter((before[k][metric], after[k][metric]) for k in ids)
            gained, lost = count[False, True], count[True, False]
            comparisons[subset][metric] = {
                "changed_false_to_true": gained, "changed_true_to_false": lost,
                "denominator": len(ids), "paired_delta": (gained - lost) / len(ids),
                "false_to_true_ids": [k for k in ids if not before[k][metric] and after[k][metric]],
                "true_to_false_ids": [k for k in ids if before[k][metric] and not after[k][metric]],
            }
    return comparisons


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen", "nutrisight", "parser", "output"):
        args.add_argument(f"--{name}", required=True, type=Path)
    args.add_argument("--lock", type=Path, help="Frozen holdout lock.json. Omit for development only.")
    opts = args.parse_args()
    qwen, nutri, parser = (load(path) for path in (opts.qwen, opts.nutrisight, opts.parser))
    cases = index(qwen["rows"])
    gold_fields = ("image_sha256", "claim_excerpt", "expected", "nutrient",
                   "printed_value_g", "basis", "subset")
    if nutri["dataset"] != qwen["dataset"]:
        raise ValueError("Baseline dataset version mismatch.")
    if parser["version"] != qwen["dataset"]:
        raise ValueError("Parser dataset version mismatch.")
    for result in (nutri, parser):
        other = index(result["rows"])
        if cases.keys() != other.keys() or any(
            any(cases[k][field] != other[k][field] for field in gold_fields) for k in cases
        ):
            raise ValueError("Prediction files differ in sample inventory or gold evidence.")
        for field in ("dataset_sha256", "ocr_sha256"):
            if (field in result or opts.lock) and result.get(field) != qwen[field]:
                raise ValueError(f"Prediction files differ in {field}.")
    if opts.lock:
        lock = load(opts.lock)
        if lock["dataset"] != qwen["dataset"] or lock["pairs"] != len(cases):
            raise ValueError("Predictions do not match the frozen dataset version.")
        for name, field in (("pairs", "dataset_sha256"), ("ocr", "ocr_sha256")):
            path = opts.lock.with_name(f"{name}.jsonl")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != lock[f"{name}_sha256"] or digest != qwen[field]:
                raise ValueError(f"Frozen {name} checksum mismatch.")
        gold = index([json.loads(line) for line in opts.lock.with_name("pairs.jsonl").read_text().splitlines()])
        if cases.keys() != gold.keys() or any(
            gold[k]["review_status"] != "independently_reviewed"
            or any(cases[k][field] != gold[k][field] for field in gold_fields) for k in cases
        ):
            raise ValueError("Predictions differ from independently reviewed labels.")
    elif qwen["dataset"] == "synthetic-basis-v1":
        if not all(row.get("evidence_type") == "synthetic_diagnostic" for row in cases.values()):
            raise ValueError("Synthetic diagnostic contains a non-synthetic row.")
    elif qwen["dataset"] != "zh-paired-v1":
        raise ValueError("A frozen lock is required for non-development data.")

    qwen_ocr = index(qwen["ocr_mass_header_ablation"]["predictions"])
    if qwen_ocr.keys() != cases.keys():
        raise ValueError("Missing or additional OCR confirmation predictions.")
    assessments = {
        method: {
            k: assess(cases[k], row["verdict"], row["value_g_per_100g"],
                      cases[k]["nutrient_used"] if method == "qwen_ocr_header" else row["nutrient_used"])
            for k, row in predictions.items()
        }
        for method, predictions in (
            ("qwen", cases), ("qwen_ocr_header", qwen_ocr), ("nutrisight", index(nutri["rows"]))
        )
    }
    assessments["chinese_parser"] = {}
    assessments["qwen_ocr_value_agreement"] = {}
    for row in parser["rows"]:
        k = row["pair_id"]
        pred = row["predictions"]["zh_strict"]
        assessments["chinese_parser"][k] = assess(cases[k], pred["verdict"], pred["value"], pred["nutrient"])
        qwen_prediction = cases[k]
        value = qwen_prediction["value_g_per_100g"]
        nutrient = qwen_prediction["nutrient_used"]
        outcome = qwen_prediction["verdict"]
        agreement = (value is not None and pred["value"] is not None and pred["nutrient"] == nutrient
                     and abs(value - pred["value"]) <= 0.5 and outcome == pred["verdict"])
        assessments["qwen_ocr_value_agreement"][k] = assess(
            cases[k], outcome if agreement else "insufficient", value if agreement else None, nutrient
        )
    stratified = {}
    for nutrient in sorted({r["nutrient"] for r in cases.values() if r["subset"] == "core"}):
        group = {k: r for k, r in cases.items() if r["subset"] == "core" and r["nutrient"] == nutrient}
        stratified[nutrient] = {
            name: summarize(group, result)["core"] for name, result in assessments.items()
        }
    write_json(opts.output, {
        "dataset": qwen["dataset"],
        "status": ("frozen_holdout" if opts.lock else
                   "synthetic_diagnostic" if qwen["dataset"] == "synthetic-basis-v1" else
                   "development_regression"),
        "dataset_sha256": qwen["dataset_sha256"],
        "methods": {name: summarize(cases, result) for name, result in assessments.items()},
        "core_by_nutrient": stratified,
        "by_variant": {
            variant: {
                name: summarize({k: r for k, r in cases.items() if r.get("variant") == variant}, result)
                for name, result in assessments.items()
            }
            for variant in sorted({r["variant"] for r in cases.values() if "variant" in r})
        },
        "paired_qwen_header_effect": paired(cases, assessments["qwen"], assessments["qwen_ocr_header"]),
        "paired_qwen_value_agreement_effect": paired(
            cases, assessments["qwen"], assessments["qwen_ocr_value_agreement"]
        ),
        "per_pair": assessments,
    })


if __name__ == "__main__":
    main()
