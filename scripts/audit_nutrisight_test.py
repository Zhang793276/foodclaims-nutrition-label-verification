"""Audit the pinned NutriSight test split without loading image bytes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

from foodclaims import ROOT, RULES, read_jsonl, write_json, write_jsonl
from scripts.prepare_nutrisight import REVISION, normalize_barcode

TARGETS = ("SUGARS_100G", "SUGARS_SERVING", "FAT_100G", "FAT_SERVING")
GRAMS = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*g?", re.IGNORECASE)


def labeled_spans(tokens, tags):
    spans = {tag: [] for tag in TARGETS}
    active_code = None
    for token, tag in zip(tokens, tags, strict=True):
        code = tag[2:]
        if code in spans and tag.startswith("B-"):
            spans[code].append([token.strip()])
            active_code = code
        elif code == active_code and tag.startswith("I-"):
            spans[code][-1].append(token.strip())
        else:
            active_code = None
    return {key: [" ".join(span) for span in labels] for key, labels in spans.items()}


def exact_amount(spans):
    values = set()
    if not spans:
        return None, "unlabeled"
    for span in spans:
        text = unicodedata.normalize("NFKC", span).strip().rstrip(";").rstrip()
        match = GRAMS.fullmatch(text)
        if not match:
            return None, "non_exact_or_unparsed"
        value = float(match[1].replace(",", "."))
        if value > 100:
            return None, "outside_range"
        values.add(value)
    if len(values) != 1:
        return None, "conflicting_values"
    return next(iter(values)), "exact"


def read_split(files, split, with_labels=False):
    for path in files:
        reader = pq.ParquetFile(path)
        columns = ["meta", "tokens", "ner_tags"] if with_labels else ["meta"]
        if with_labels:
            metadata = json.loads(reader.schema_arrow.metadata[b"huggingface"])
            names = metadata["info"]["features"]["ner_tags"]["feature"]["names"]
        for batch in reader.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if row["meta"]["split"] != split:
                    raise ValueError(f"Incorrect split in {path}")
                if with_labels:
                    tags = [names[n] for n in row["ner_tags"]]
                    row["spans"] = labeled_spans(row["tokens"], tags)
                yield row


def summarize(rows):
    result = {"images": len(rows), "products": len({r["barcode"] for r in rows})}
    dual_images = set()
    for nutrient in ("sugars", "fat"):
        prefix = nutrient.upper()
        mass, serving = f"{prefix}_100G", f"{prefix}_SERVING"
        dual = [r for r in rows if r["values_g"][mass] is not None and r["values_g"][serving] is not None]
        dual_images.update((r["barcode"], r["image_id"]) for r in dual)
        result[nutrient] = {
            "mass_tag_present": sum(bool(r["spans"][mass]) for r in rows),
            "serving_tag_present": sum(bool(r["spans"][serving]) for r in rows),
            "both_tags_present": sum(bool(r["spans"][mass] and r["spans"][serving]) for r in rows),
            "mass_exact": sum(r["values_g"][mass] is not None for r in rows),
            "serving_exact": sum(r["values_g"][serving] is not None for r in rows),
            "serving_exact_mass_unlabeled": sum(
                r["values_g"][serving] is not None and not r["spans"][mass] for r in rows
            ),
            "dual_exact": len(dual),
            "dual_different": sum(r["values_g"][mass] != r["values_g"][serving] for r in dual),
            "threshold_flip_if_columns_swapped": {
                claim: sum((r["values_g"][mass] <= threshold) != (r["values_g"][serving] <= threshold)
                           for r in dual)
                for claim, (target, threshold, _) in RULES.items() if target == nutrient
            },
            "mass_status": dict(Counter(r["parse_status"][mass] for r in rows)),
            "serving_status": dict(Counter(r["parse_status"][serving] for r in rows)),
        }
    result["both_nutrients_exact_100g"] = sum(
        all(r["values_g"][key] is not None for key in ("SUGARS_100G", "FAT_100G")) for r in rows
    )
    result["either_nutrient_exact_100g"] = sum(
        any(r["values_g"][key] is not None for key in ("SUGARS_100G", "FAT_100G")) for r in rows
    )
    result["either_nutrient_dual_exact"] = len(dual_images)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("shard_dir", type=Path)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    args = cli.parse_args()
    train_files = [args.shard_dir / f"train-{i:05d}-of-00002.parquet" for i in range(2)]
    test_file = args.shard_dir / "test-00000-of-00001.parquet"
    train_meta = [r["meta"] for r in read_split(train_files, "train")]
    train_codes = {normalize_barcode(r["barcode"]) for r in train_meta}
    train_urls = {r["image_url"] for r in train_meta}
    local_codes = {normalize_barcode(r["product_id"]) for r in read_jsonl(ROOT / "data/products.jsonl")}
    rows = []
    for row in read_split([test_file], "test", with_labels=True):
        meta = row["meta"]
        barcode = normalize_barcode(meta["barcode"])
        parsed = {tag: exact_amount(spans) for tag, spans in row["spans"].items()}
        rows.append({
            "barcode": barcode, "original_barcode": meta["barcode"], "image_id": meta["image_id"],
            "image_url": meta["image_url"], "no_nutrition_table": meta["no_nutrition_table"],
            "official_train_barcode_overlap": barcode in train_codes,
            "official_train_image_url_overlap": meta["image_url"] in train_urls,
            "local_catalog_barcode_overlap": barcode in local_codes,
            "spans": row["spans"],
            "values_g": {tag: pair[0] for tag, pair in parsed.items()},
            "parse_status": {tag: pair[1] for tag, pair in parsed.items()},
        })
    identity = {(r["barcode"], r["image_id"]) for r in rows}
    if len(identity) != len(rows):
        raise ValueError("Duplicate test image identity.")
    tables = [r for r in rows if not r["no_nutrition_table"]]
    disjoint = [r for r in tables if not r["official_train_barcode_overlap"]
                and not r["official_train_image_url_overlap"] and not r["local_catalog_barcode_overlap"]]
    summary = {
        "dataset": "openfoodfacts/nutrient-detection-layout", "source_revision": REVISION,
        "official_train_rows": len(train_meta), "official_train_unique_barcodes": len(train_codes),
        "official_test_rows": len(rows), "official_test_unique_barcodes": len({r["barcode"] for r in rows}),
        "official_test_no_nutrition_table": len(rows) - len(tables),
        "official_train_test_barcode_overlap": sorted({r["barcode"] for r in rows if r["official_train_barcode_overlap"]}),
        "official_train_test_image_url_overlap": sorted({r["image_url"] for r in rows if r["official_train_image_url_overlap"]}),
        "local_catalog_test_barcode_overlap": sorted({r["barcode"] for r in rows if r["local_catalog_barcode_overlap"]}),
        "official_test_with_tables": summarize(tables),
        "test_with_tables_after_barcode_and_url_exclusions": summarize(disjoint),
    }
    write_json(args.summary, summary)
    write_jsonl(args.manifest, rows)


if __name__ == "__main__":
    main()
