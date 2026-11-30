"""Freeze a reviewed Chinese retail manifest and generate its Vision OCR cache."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

from foodclaims import ROOT, ocr, read_jsonl, write_json, write_jsonl


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(rows):
    by_id = {row["pair_id"]: row for row in rows}
    if len(by_id) != len(rows) or "" in by_id:
        raise ValueError("Duplicate or blank pair ID.")
    return by_id


def verified_rows(candidates, review):
    if candidates.keys() != review.keys() or not candidates:
        raise ValueError("Review must cover exactly the candidate pair IDs.")
    for pair_id, row in candidates.items():
        second = review[pair_id]
        for key in ("source_url", "image_url", "image", "claim_excerpt", "product"):
            if second[key] != row[key]:
                raise ValueError(f"{pair_id}: review references different evidence ({key}).")
        if not second["reviewer_id"].strip() or second["product_image_matches"].strip().lower() != "yes":
            raise ValueError(f"{pair_id}: independent reviewer ID and evidence confirmation are required.")
        for key in ("claim_type", "nutrient", "basis", "expected"):
            if second[key].strip() != row[key]:
                raise ValueError(f"{pair_id}: reconcile reviewer disagreement for {key}.")
        first_value = row["printed_value_g"]
        second_value = second["printed_value_g"].strip()
        if first_value is None:
            matches = second_value == ""
        else:
            try:
                matches = math.isclose(first_value, float(second_value), rel_tol=0, abs_tol=1e-9)
            except ValueError:
                matches = False
        if not matches:
            raise ValueError(f"{pair_id}: reconcile reviewer disagreement for printed_value_g.")
        yield dict(row, review_status="independently_reviewed", reviewer_id=second["reviewer_id"].strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for the manifest, cache and checksum record.")
    args = parser.parse_args()
    candidates = index(read_jsonl(args.candidates))
    with args.review.open(encoding="utf-8-sig", newline="") as stream:
        review = index(list(csv.DictReader(stream)))
    rows = list(verified_rows(candidates, review))
    if len({row["listing_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate listing IDs.")
    if len({row["image_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image hashes.")
    images = [ROOT / row["image"] for row in rows]
    for row, image in zip(rows, images, strict=True):
        if sha256(image) != row["image_sha256"]:
            raise ValueError(f"{row['pair_id']}: image hash mismatch.")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    tokens = ocr(images, language="zh-Hant")
    if len(tokens) != len(rows) or any(row_tokens is None for row_tokens in tokens):
        raise ValueError("Vision OCR failed for at least one image.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pairs_path = args.output_dir / "pairs.jsonl"
    ocr_path = args.output_dir / "ocr.jsonl"
    write_jsonl(pairs_path, rows)
    write_jsonl(ocr_path, [
        {"pair_id": row["pair_id"], "image_sha256": row["image_sha256"], "tokens": row_tokens}
        for row, row_tokens in zip(rows, tokens, strict=True)
    ])
    write_json(args.output_dir / "lock.json", {
        "dataset": args.output_dir.name, "pairs": len(rows),
        "pairs_sha256": sha256(pairs_path), "ocr_sha256": sha256(ocr_path),
        "review_sha256": sha256(args.review),
    })


if __name__ == "__main__":
    main()
