"""Add source-checked original images to the versioned retail regression set."""
import argparse
from pathlib import Path
import re

from foodclaims import ROOT, RULES, ocr, read_jsonl, recognize, verdict, write_jsonl
from scripts.add_zh_holdout_candidates import (
    BARCODE_FIELDS, IDENTITY_FIELDS, NAME_FIELDS, image_signatures, keys,
)
from zh_nutrition import normalize_chinese_claim

DATA = ROOT / "data"
MANIFEST = DATA / "retail_zh_regression_v2.jsonl"
CACHE = DATA / "retail_zh_regression_v2_ocr.jsonl"
IMAGES = DATA / "retail_zh_regression_images"


def validate_label(row):
    if not row["source_url"].startswith("https://") or not row["image_url"].startswith("https://"):
        raise ValueError("Source and image must have HTTPS provenance.")
    if not row["evidence_note"].strip() or not row["claim_excerpt"].strip():
        raise ValueError("Each row needs a source claim and an evidence note.")
    claims = list(recognize(normalize_chinese_claim(row["claim_excerpt"])))
    if row["subset"] == "scope_challenge":
        if claims or row["expected"] != "insufficient":
            raise ValueError("Scope challenge must fall outside the recognized claims.")
        return
    if claims != [row["claim_type"]]:
        raise ValueError("Claim excerpt and label differ.")
    nutrient, threshold, _ = RULES[row["claim_type"]]
    value = row["printed_value_g"]
    if nutrient != row["nutrient"] or type(value) not in (int, float) or not 0 <= value <= 100:
        raise ValueError("Nutrient or transcribed amount is invalid.")
    if row["subset"] == "core":
        if row["basis"] != "per_100g" or row["expected"] != verdict(value, threshold):
            raise ValueError("Core label must agree with the transcribed mass-based value.")
    elif row["subset"] != "basis_challenge" or row["basis"] == "per_100g" or row["expected"] != "insufficient":
        raise ValueError("Invalid basis challenge.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path, help="JSONL transcriptions with local_image paths.")
    args = cli.parse_args()
    rows, cache = read_jsonl(MANIFEST), read_jsonl(CACHE)
    if [(r["pair_id"], r["image_sha256"]) for r in rows] != [
        (r["pair_id"], r["image_sha256"]) for r in cache
    ]:
        raise ValueError("Regression manifest and cache are out of sync.")
    exclusions = rows + [
        row for name in ("retail_zh_holdout_candidates", "products", "retail_zh_pilot", "retail_audit")
        for row in read_jsonl(DATA / f"{name}.jsonl")
    ]
    groups = (IDENTITY_FIELDS, NAME_FIELDS, BARCODE_FIELDS, ("product_group",))
    seen = {group: set().union(*(keys(row, group) for row in exclusions)) for group in groups}
    ids = {row["pair_id"] for row in exclusions if row.get("pair_id")}
    references = []
    for folder in ("photos", "external_photos", "retail_zh_holdout_images", IMAGES.name):
        for path in sorted((DATA / folder).iterdir()):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                digest, fingerprint, _ = image_signatures(path.read_bytes())
                references.append((path, digest, fingerprint))

    pending = []
    for original in read_jsonl(args.batch):
        row = dict(original)
        pair_id = row["pair_id"]
        if not re.fullmatch(r"regression-[a-z0-9-]+", pair_id) or pair_id in ids:
            raise ValueError(f"Invalid or duplicate ID: {pair_id}")
        validate_label(row)
        if any(keys(row, group) & seen[group] for group in groups):
            raise ValueError(f"{pair_id}: duplicate product identity.")
        local = Path(row.pop("local_image")).resolve()
        raw = local.read_bytes()
        digest, fingerprint, suffix = image_signatures(raw)
        if any(digest == sha for _, sha, _ in references):
            raise ValueError(f"{pair_id}: duplicate image.")
        distance, nearest = min(((fingerprint ^ old).bit_count(), path)
                                for path, _, old in references)
        if distance <= 10:
            raise ValueError(f"{pair_id}: possible near duplicate of {nearest}.")
        destination = IMAGES / (pair_id.removeprefix("regression-") + suffix)
        if destination.exists():
            raise FileExistsError(destination)
        row.update(image=destination.relative_to(ROOT).as_posix(), image_sha256=digest,
                   nearest_image=nearest.relative_to(ROOT).as_posix(),
                   nearest_dhash_distance_128=distance)
        references.append((destination, digest, fingerprint))
        ids.add(pair_id)
        for group in groups:
            seen[group].update(keys(row, group))
        pending.append((row, destination, raw, local))
    if not pending:
        return
    if len(rows) + len(pending) > 200:
        raise ValueError("This batch would exceed the 200-pair regression target.")
    tokens = ocr([local for _, _, _, local in pending], language="zh-Hant")
    if len(tokens) != len(pending) or any(not result for result in tokens):
        raise ValueError("Vision OCR did not return tokens for every image.")
    for (row, destination, raw, _), result in zip(pending, tokens, strict=True):
        destination.write_bytes(raw)
        rows.append(row)
        cache.append({"pair_id": row["pair_id"], "image_sha256": row["image_sha256"], "tokens": result})
    write_jsonl(MANIFEST, rows)
    write_jsonl(CACHE, cache)
    print(f"Added {len(pending)} regression pairs ({len(rows)}/200).")


if __name__ == "__main__":
    main()
