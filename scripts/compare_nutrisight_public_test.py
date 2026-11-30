"""Compare public test predictions with an independent OCR basis screen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from foodclaims import read_jsonl, write_json
from scripts.analyze_zh_pairs import proportion
from scripts.evaluate_nutrisight_public_test import NUTRIENTS, score


def index(rows):
    indexed = {(r["barcode"], r["image_id"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate image identity.")
    return indexed


def gate_changes(rows):
    result = {}
    for nutrient in NUTRIENTS:
        accepted = rejected = wrong = correct = 0
        for row in rows:
            gold = row["values_g"][f"{nutrient.upper()}_100G"]
            raw = row["predictions"]["qwen"]["values"][nutrient]
            gated = row["predictions"]["qwen_ocr_header"]["values"][nutrient]
            if gold is None or raw is None:
                continue
            accepted += 1
            if gated is None:
                rejected += 1
                if abs(raw - gold) <= .5:
                    correct += 1
                else:
                    wrong += 1
        result[nutrient] = {"original_readings": accepted, "suppressed_readings": rejected,
                            "correct_readings_suppressed": correct, "wrong_readings_suppressed": wrong}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("qwen", "nutrisight", "basis-screen", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    qwen, nutri = [json.loads(path.read_text()) for path in (args.qwen, args.nutrisight)]
    for key in ("split", "source_revision", "inventory_sha256", "parquet_sha256", "images"):
        if qwen[key] != nutri[key]:
            raise ValueError(f"Different test snapshots: {key}")
    qwen_rows, nutri_rows, screen = index(qwen["rows"]), index(nutri["rows"]), index(read_jsonl(args.basis_screen))
    if qwen_rows.keys() != nutri_rows.keys() or qwen_rows.keys() != screen.keys():
        raise ValueError("Prediction and screen inventories differ.")
    rows = []
    for key, row in qwen_rows.items():
        other = nutri_rows[key]
        if any(row[f] != other[f] for f in ("values_g", "spans", "image_sha256")):
            raise ValueError(f"Reference or image mismatch: {key}")
        if row["image_sha256"] != screen[key]["image_sha256"]:
            raise ValueError(f"Basis screen used a different image: {key}")
        rows.append(dict(row, basis_screen=screen[key]["ocr_basis_screen"],
                         predictions={**row["predictions"], **other["predictions"]}))
    cohorts = {"full_official_reference_tags": rows}
    for group in sorted({r["basis_screen"] for r in rows}):
        cohorts[group] = [r for r in rows if r["basis_screen"] == group]
    methods = ("nutrisight", "qwen", "qwen_ocr_header")
    volume = cohorts.get("volume_signal_only", [])
    outcome = {
        "source_revision": qwen["source_revision"], "parquet_sha256": qwen["parquet_sha256"],
        "basis_screen_sha256": hashlib.sha256(args.basis_screen.read_bytes()).hexdigest(),
        "images": len(rows), "basis_screen_counts": dict(Counter(r["basis_screen"] for r in rows)),
        "cohorts": {
            name: {"images": len(items), "methods": {m: score(items, m) for m in methods},
                   "qwen_gate_changes_on_exact_tags": gate_changes(items)}
            for name, items in cohorts.items()
        },
        "qwen_returned_mass_reading_on_volume_signal_only_images": {
            method: proportion(sum(any(v is not None for v in r["predictions"][method]["values"].values())
                                   for r in volume), len(volume))
            for method in ("qwen", "qwen_ocr_header")
        },
    }
    write_json(args.output, outcome)


if __name__ == "__main__":
    main()
