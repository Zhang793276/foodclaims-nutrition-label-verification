"""Freeze the local product-held-out replication before running either gate."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from foodclaims import ROOT, fold, read_jsonl, write_jsonl
from scripts.audit_nutrisight_test import read_split
from scripts.prepare_nutrisight import normalize_barcode


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--official-shards", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = ROOT / "data"
    products = read_jsonl(data / "products.jsonl")
    official_test = read_jsonl(data / "nutrisight_test_inventory.jsonl")
    official_train = [r["meta"] for r in read_split(
        sorted(args.official_shards.glob("train-*.parquet")), "train"
    )]
    if len(official_train) != 2884:
        raise ValueError("Expected the full official training split inventory.")
    codes = {normalize_barcode(row["barcode"]) for row in official_train}
    codes.update(r["barcode"] for r in official_test)
    codes.update(normalize_barcode(p["product_id"]) for p in products if fold(p) != "test")
    urls = {row["image_url"] for row in official_train + official_test}
    ocr = {r["product_id"]: r["tokens"] for r in read_jsonl(data / "ocr.jsonl")}
    train_hashes = {
        hashlib.sha256(path.read_bytes()).hexdigest()
        for p in products if fold(p) != "test"
        if (path := data / "photos" / f'{p["product_id"]}.jpg').is_file()
    }
    train_hashes.update(r["image_sha256"] for r in read_jsonl(data / "nutrisight_test_basis_screen.jsonl"))
    rows = []
    exclusions = Counter()
    seen_codes = set()
    seen_hashes = set()
    for p in products:
        if fold(p) != "test":
            continue
        code = normalize_barcode(p["product_id"])
        path = data / "photos" / f'{p["product_id"]}.jpg'
        if code in codes or p["image_url"] in urls:
            exclusions["overlap"] += 1
            continue
        if not path.is_file() or not ocr.get(p["product_id"]):
            exclusions["missing_image_or_ocr"] += 1
            continue
        img_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if img_hash in train_hashes or img_hash in seen_hashes or code in seen_codes:
            exclusions["duplicate"] += 1
            continue
        seen_codes.add(code)
        seen_hashes.add(img_hash)
        rows.append({
            "product_id": p["product_id"], "barcode": code, "image_id": "local",
            "image_url": p["image_url"], "image": path.relative_to(ROOT).as_posix(),
            "image_sha256": img_hash, "category": p["category"],
            "reference_origin": "openfoodfacts_structured_value_not_image_adjudicated",
            "values_g": {f"{n.upper()}_100G": p["nutrition"].get(n) if p["basis"] == "100g" else None
                         for n in ("sugars", "fat")}
                        | dict.fromkeys(("FAT_SERVING", "SUGARS_SERVING")),
            "tokens": ocr[p["product_id"]],
        })
    write_jsonl(args.output, rows)
    print(f"Frozen {len(rows)} product-held-out images. Exclusions: {dict(exclusions)}")


if __name__ == "__main__":
    main()
