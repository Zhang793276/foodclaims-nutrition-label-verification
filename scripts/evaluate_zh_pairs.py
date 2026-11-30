"""Evaluate a frozen layout model on the versioned Chinese retail image pairs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from foodclaims import ROOT, RULES, ocr, read_jsonl, recognize, tokens_to_nutrition, verdict, write_json, write_jsonl
from layout_extract import extract_nutrition
from zh_nutrition import chinese_nutrition, normalize_chinese_claim


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(rows, mode):
    decisions = [row for row in rows if row["predictions"][mode]["verdict"] != "insufficient"]
    exact = sum(row["predictions"][mode]["verdict"] == row["expected"] for row in decisions)
    numeric = sum(row["predictions"][mode].get("nutrient", row["predicted_nutrient"]) == row["nutrient"]
                  and row["predictions"][mode]["value"] is not None
                  and abs(row["predictions"][mode]["value"] - row["printed_value_g"]) <= .5
                  for row in rows)
    return {"n": len(rows), "decided": len(decisions), "correct": exact,
            "values_within_0_5g": numeric,
            "coverage": ratio(len(decisions), len(rows)),
            "accuracy_among_decided": ratio(exact, len(decisions)),
            "correct_over_all": ratio(exact, len(rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-ocr", action="store_true", help="Regenerate the local Vision OCR cache.")
    parser.add_argument("--optimized", action="store_true", help="Compare the Chinese-specific parser.")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "layout_model.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "retail_zh_pairs_evaluation.json")
    parser.add_argument("--dataset", default="zh-paired-v1")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data" / "retail_zh_pairs.jsonl")
    parser.add_argument("--ocr", type=Path, default=ROOT / "data" / "retail_zh_pairs_ocr.jsonl")
    args = parser.parse_args()
    manifest = read_jsonl(args.pairs)
    cache = args.ocr
    ids = [row["pair_id"] for row in manifest]
    if len(set(ids)) != len(ids) or len({row["image_sha256"] for row in manifest}) != len(ids):
        raise ValueError("Duplicate pair ID or duplicate image content.")
    images = [ROOT / row["image"] for row in manifest]
    for row, path in zip(manifest, images, strict=True):
        if row["image_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Image hash mismatch for {row['pair_id']}")
    if args.refresh_ocr:
        extracted = ocr(images, language="zh-Hant")
        if not any(extracted):
            raise ValueError("OCR returned no tokens for any test image.")
        write_jsonl(cache, [{"pair_id": row["pair_id"], "image_sha256": row["image_sha256"],
                            "tokens": tokens}
                           for row, tokens in zip(manifest, extracted, strict=True)])
    cache_rows = {row["pair_id"]: row for row in read_jsonl(cache)}
    model_path = args.model
    model = json.loads(model_path.read_text())
    checked = []
    for row in manifest:
        cached = cache_rows[row["pair_id"]]
        if cached["image_sha256"] != row["image_sha256"]:
            raise ValueError("OCR cache is stale. Run again with --refresh-ocr.")
        tokens = cached["tokens"]
        parsed = list(recognize(row["claim_excerpt"].translate(str.maketrans("無減", "无减"))))
        nutrient, threshold, _ = RULES[parsed[0]] if len(parsed) == 1 else (None, None, ())
        base_value = tokens_to_nutrition(tokens).get(nutrient) if nutrient else None
        candidate = extract_nutrition(tokens, model).get(nutrient) if nutrient else None
        ranker_value = candidate["value"] if candidate else None
        hybrid_value = base_value if base_value is not None else ranker_value
        predictions = {mode: {"value": value,
                              "verdict": verdict(value, threshold) if threshold is not None else "insufficient"}
                       for mode, value in (("rules", base_value), ("ranker", ranker_value),
                                           ("hybrid", hybrid_value))}
        if args.optimized:
            strict_claims = list(recognize(normalize_chinese_claim(row["claim_excerpt"])))
            strict_nutrient, strict_threshold, _ = (RULES[strict_claims[0]] if len(strict_claims) == 1
                                                    else (None, None, ()))
            strict = chinese_nutrition(tokens)
            strict_value = strict.get(strict_nutrient)
            predictions["zh_strict"] = {
                "value": strict_value, "nutrient": strict_nutrient,
                "verdict": verdict(strict_value, strict_threshold) if strict_threshold is not None else "insufficient",
            }
        checked.append(dict(row, parsed_claims=parsed, predicted_nutrient=nutrient,
                            predictions=predictions, ranker_evidence=candidate))
    core = [row for row in checked if row["subset"] == "core"]
    challenge = [row for row in checked if row["subset"] != "core"]
    modes = ("rules", "ranker", "hybrid", "zh_strict") if args.optimized else ("rules", "ranker", "hybrid")
    summary = {"version": args.dataset, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
               "dataset_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
               "ocr_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
               "subsets": dict(Counter(row["subset"] for row in checked)),
               "core_scores": {k: score(core, k) for k in modes},
               "challenge_expected_abstentions": {
                   mode: sum(row["predictions"][mode]["verdict"] == "insufficient" for row in challenge)
                   for mode in modes}}
    summary["challenge_incorrect_decision_rate"] = {
        mode: ratio(len(challenge) - summary["challenge_expected_abstentions"][mode], len(challenge))
        for mode in modes
    }
    summary["challenge_false_support_rate"] = {
        mode: ratio(sum(row["predictions"][mode]["verdict"] == "supported" for row in challenge),
                    len(challenge))
        for mode in modes
    }
    if args.dataset == "zh-paired-v1" or args.dataset.startswith("zh-regression-"):
        summary["evaluation_use"] = "regression_on_inspected_examples"
    write_json(args.output, dict(summary, rows=checked))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
