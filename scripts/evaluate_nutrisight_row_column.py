"""Run the row/column ablation on official predictions or frozen local product images."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
import pyarrow.parquet as pq

from foodclaims import ROOT, read_jsonl, write_json
from scripts.compare_nutrisight_public_test import index
from scripts.evaluate_nutrisight_public_test import (
    NUTRIENTS, PROMPT, TEST_SHA256, header_matches, load_qwen, score,
)
from scripts.evaluate_public_baselines import MODELS, WEIGHT_HASHES, normalized_box
from scripts.nutrition_row_column import confirm_readings, official_tokens
from scripts.prepare_nutrisight import normalize_barcode

METHODS = ("qwen", "qwen_ocr_header", "qwen_row_column")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(rows):
    return {"images": len(rows), "methods": {method: score(rows, method) for method in METHODS}}


def official(args):
    if digest(args.parquet) != TEST_SHA256:
        raise ValueError("Unexpected test Parquet checksum.")
    raw = json.loads(args.qwen.read_text())
    if raw["parquet_sha256"] != TEST_SHA256:
        raise ValueError("Qwen predictions use a different test Parquet.")
    predicted = index(raw["rows"])
    basis = index(read_jsonl(args.basis_screen))
    if predicted.keys() != basis.keys():
        raise ValueError("Mismatched basis-screen inventory.")
    rows = []
    for batch in pq.ParquetFile(args.parquet).iter_batches(
            batch_size=32, columns=["tokens", "bboxes", "meta"]):
        for row in batch.to_pylist():
            key = normalize_barcode(row["meta"]["barcode"]), row["meta"]["image_id"]
            record = predicted.pop(key)
            if record["image_sha256"] != basis[key]["image_sha256"]:
                raise ValueError(f"Basis screen image mismatch: {key}")
            predictions = record["predictions"]
            predictions["qwen_row_column"] = confirm_readings(
                predictions["qwen"]["values"], official_tokens(row["tokens"], row["bboxes"]), NUTRIENTS
            )
            rows.append(dict(record, basis_screen=basis[key]["ocr_basis_screen"]))
    if predicted or len(rows) != 199:
        raise ValueError("Incomplete official predictions.")
    cohorts = {key: summarize([r for r in rows if r["basis_screen"] == key])
               for key in sorted({r["basis_screen"] for r in rows})}
    volume = [r for r in rows if r["basis_screen"] == "volume_signal_only"]
    volume_outputs = {key: sum(any(x is not None for x in r["predictions"][key]["values"].values())
                               for r in volume) for key in METHODS}
    return {"cohort": "official_test", "source_sha256": digest(args.parquet),
            "qwen_predictions_sha256": digest(args.qwen),
            "cohorts": cohorts, "volume_only_images": len(volume),
            "mass_predictions_on_volume_only": volume_outputs, "rows": rows}


def replication(args):
    weight_hash = digest(args.checkpoint / "model.safetensors")
    if weight_hash != WEIGHT_HASHES["qwen"]:
        raise ValueError("Unexpected Qwen checkpoint checksum.")
    records = read_jsonl(args.manifest)
    index(records)
    predict = load_qwen(args.checkpoint)
    rows = []
    for record in records:
        path = ROOT / record["image"]
        if digest(path) != record["image_sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        tokens = record["tokens"]
        boxes = [normalized_box(token) for token in tokens]
        words = [token["text"] for token in tokens]
        raw_prediction = predict(image, words, boxes)
        values = raw_prediction["values"]
        header = header_matches(words, boxes)
        predictions = {
            "qwen": raw_prediction,
            "qwen_ocr_header": {"values": values if header else dict.fromkeys(NUTRIENTS),
                                "ocr_header_candidates": header},
            "qwen_row_column": confirm_readings(values, tokens, NUTRIENTS),
        }
        row = {key: value for key, value in record.items() if key != "tokens"}
        rows.append(dict(row, predictions=predictions))
        if len(rows) % 10 == 0:
            print(f"Replication: {len(rows)}/{len(records)}", flush=True)
    return {"cohort": "product_held_out_database_reference", "manifest_sha256": digest(args.manifest),
            "qwen_model": MODELS["qwen"], "qwen_weight_sha256": weight_hash,
            "qwen_prompt": PROMPT, **summarize(rows), "rows": rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="experiment", required=True)
    baseline = commands.add_parser("official")
    for name in ("parquet", "qwen", "basis-screen", "output"):
        baseline.add_argument(f"--{name}", type=Path, required=True)
    holdout = commands.add_parser("replication")
    for name in ("manifest", "checkpoint", "output"):
        holdout.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    result = official(args) if args.experiment == "official" else replication(args)
    result["gate_code_sha256"] = digest(Path(__file__).with_name("nutrition_row_column.py"))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
