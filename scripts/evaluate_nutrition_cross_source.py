"""Replicate the fixed Qwen checks on real Chinese retail regression images."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from PIL import Image, ImageOps

from foodclaims import ROOT, RULES, read_jsonl, verdict, write_json, write_jsonl
from scripts.evaluate_nutrisight_public_test import NUTRIENTS, PROMPT, header_matches, load_qwen, score
from scripts.evaluate_nutrisight_row_column import METHODS, digest
from scripts.evaluate_public_baselines import MODELS, WEIGHT_HASHES, normalized_box
from scripts.nutrition_row_column import confirm_readings
from scripts.summarize_nutrisight_row_column import changes


def freeze(pairs, ocr_path, destination):
    cache = {row["pair_id"]: row for row in read_jsonl(ocr_path)}
    manifest = read_jsonl(pairs)
    eligible = [row for row in manifest if row["subset"] in {"core", "basis_challenge"}]
    if len({row["pair_id"] for row in manifest}) != len(manifest):
        raise ValueError("Duplicate case IDs.")
    if len({row["image_sha256"] for row in eligible}) != len(eligible):
        raise ValueError("Duplicate image bytes in the evaluated inventory.")
    locked = []
    for row in eligible:
        cached = cache[row["pair_id"]]
        if cached["image_sha256"] != row["image_sha256"] or digest(ROOT / row["image"]) != row["image_sha256"]:
            raise ValueError(f"Stale image or OCR: {row['pair_id']}")
        if row["subset"] == "core" and row["basis"] != "per_100g":
            raise ValueError(f"Expected a per-100 g reference: {row['pair_id']}")
        if row["subset"] == "basis_challenge" and row["basis"] == "per_100g":
            raise ValueError(f"Unexpected mass-based challenge: {row['pair_id']}")
        locked.append(dict(row, tokens=cached["tokens"]))
    write_jsonl(destination, locked)
    return Counter(row["subset"] for row in manifest)


def evaluate(rows, checkpoint):
    weight_hash = digest(checkpoint / "model.safetensors")
    if weight_hash != WEIGHT_HASHES["qwen"]:
        raise ValueError("Unexpected Qwen weights.")
    predict = load_qwen(checkpoint)
    results = []
    for row in rows:
        path = ROOT / row["image"]
        if digest(path) != row["image_sha256"]:
            raise ValueError(f"Image checksum mismatch: {row['pair_id']}")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        tokens = row["tokens"]
        words = [token["text"] for token in tokens]
        boxes = [normalized_box(token) for token in tokens]
        raw = predict(image, words, boxes)
        # Canonicalize the written gram unit for matching; keep image and original OCR untouched.
        header_words = [re.sub(r"公克|克", "g", word) for word in words]
        headers = header_matches(header_words, boxes)
        predictions = {
            "qwen": raw,
            "qwen_ocr_header": {"values": raw["values"] if headers else dict.fromkeys(NUTRIENTS),
                                "ocr_header_candidates": headers},
            "qwen_row_column": confirm_readings(raw["values"], tokens, NUTRIENTS),
        }
        values_g = dict.fromkeys(f"{n.upper()}_{basis}" for n in NUTRIENTS for basis in ("100G", "SERVING"))
        n = row["nutrient"]
        if row["subset"] == "core":
            values_g[f"{n.upper()}_100G"] = row["printed_value_g"]
        else:
            values_g[f"{n.upper()}_SERVING"] = row["printed_value_g"]
        results.append(dict({k: v for k, v in row.items() if k != "tokens"},
                            values_g=values_g, predictions=predictions))
        print(row["pair_id"], {method: predictions[method]["values"][n] for method in METHODS}, flush=True)
    return weight_hash, results


def summarize(results):
    core = [row for row in results if row["subset"] == "core"]
    challenge = [row for row in results if row["subset"] == "basis_challenge"]
    metrics = {}
    for method in METHODS:
        counts = Counter()
        for row in core:
            value = row["predictions"][method]["values"][row["nutrient"]]
            threshold = RULES[row["claim_type"]][1]
            reading_correct = value is not None and abs(value - row["printed_value_g"]) <= .5
            outcome_correct = verdict(value, threshold) == row["expected"]
            counts["readings"] += value is not None
            counts["accurate_readings"] += reading_correct
            counts["correct_verdicts"] += outcome_correct
            counts["jointly_correct"] += reading_correct and outcome_correct
        metrics[method] = {
            "core": len(core), **counts, "basis_challenges": len(challenge),
            "unsupported_mass_readings": sum(
                row["predictions"][method]["values"][row["nutrient"]] is not None for row in challenge
            ),
            "by_nutrient": score(core, method),
        }
    return metrics, changes(core)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("freeze")
    for name in ("pairs", "ocr", "manifest"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    run = sub.add_parser("run")
    for name in ("manifest", "checkpoint", "output"):
        run.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        print(freeze(args.pairs, args.ocr, args.manifest))
        return
    weight_hash, rows = evaluate(read_jsonl(args.manifest), args.checkpoint)
    metrics, deltas = summarize(rows)
    write_json(args.output, {
        "cohort": "chinese_retail_development_regression",
        "manifest_sha256": digest(args.manifest),
        "gate_code_sha256": digest(Path(__file__).with_name("nutrition_row_column.py")),
        "qwen_model": MODELS["qwen"], "qwen_weight_sha256": weight_hash, "qwen_prompt": PROMPT,
        "header_normalization": "Map Chinese gram spellings to g for header matching only.",
        "metrics": metrics, "changes_vs_direct": deltas, "rows": rows,
    })


if __name__ == "__main__":
    main()
