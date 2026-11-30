"""Add visually checked retail pairs to the holdout review queue."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import unicodedata

from PIL import Image, ImageOps

from foodclaims import ROOT, read_jsonl, write_jsonl

DATA = ROOT / "data"
MANIFEST = DATA / "retail_zh_holdout_candidates.jsonl"
REVIEW = DATA / "retail_zh_holdout_review.csv"
IMAGES = DATA / "retail_zh_holdout_images"
IDENTITY_FIELDS = ("listing_id", "source_url", "product_url", "image_url")
NAME_FIELDS = ("product", "name")
BARCODE_FIELDS = ("gtin", "product_id")
REVIEW_FIELDS = ("pair_id", "product", "claim_excerpt", "source_url", "image", "image_url")


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKC", str(value)).casefold() if c.isalnum())


def keys(row, fields):
    return {normalized(row[k]) for k in fields if row.get(k) and normalized(row[k])}


def image_signatures(raw):
    with Image.open(io.BytesIO(raw)) as im:
        gray = ImageOps.exif_transpose(im).convert("L")
        horizontal = list(gray.resize((9, 8), Image.Resampling.LANCZOS).getdata())
        vertical = list(gray.resize((8, 9), Image.Resampling.LANCZOS).getdata())
        extension = Image.registered_extensions()
        suffix = next(ext for ext in (".jpg", ".png", ".webp") if extension[ext] == im.format)
    comparisons = [
        horizontal[y * 9 + x] > horizontal[y * 9 + x + 1]
        for y in range(8) for x in range(8)
    ] + [
        vertical[y * 8 + x] > vertical[(y + 1) * 8 + x]
        for y in range(8) for x in range(8)
    ]
    fingerprint = sum(bit << i for i, bit in enumerate(reversed(comparisons)))
    return sha256(raw).hexdigest(), fingerprint, suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="JSONL of visually checked cases and local_image paths.")
    args = parser.parse_args()
    batch = read_jsonl(args.batch)
    existing = read_jsonl(MANIFEST)
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        review, fieldnames = list(reader), reader.fieldnames
    if [row["pair_id"] for row in existing] != [row["pair_id"] for row in review]:
        raise ValueError("Existing review table and candidate manifest are out of sync.")
    previous = existing + [
        row for name in ("products", "retail_zh_pairs", "retail_zh_pilot", "retail_audit")
        for row in read_jsonl(DATA / f"{name}.jsonl")
    ]
    for manifest in sorted(DATA.glob("retail_zh_regression_v[0-9]*.jsonl")):
        if not manifest.stem.endswith("_ocr"):
            previous.extend(read_jsonl(manifest))
    seen_ids = {row["pair_id"] for row in previous if row.get("pair_id")}
    groups = (IDENTITY_FIELDS, NAME_FIELDS, BARCODE_FIELDS)
    seen = {group: set().union(*(keys(row, group) for row in previous)) for group in groups}
    fingerprints = []
    folders = (DATA / "photos", DATA / "external_photos", IMAGES, DATA / "retail_zh_regression_images")
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                digest, fingerprint, _ = image_signatures(path.read_bytes())
                fingerprints.append((path, digest, fingerprint))

    pending = []
    for source in batch:
        row = dict(source)
        pair_id = row["pair_id"]
        if not re.fullmatch(r"holdout-[a-z0-9-]+", pair_id) or pair_id in seen_ids:
            raise ValueError(f"Invalid or existing candidate ID: {pair_id}")
        if any(keys(row, group) & seen[group] for group in groups):
            raise ValueError(f"{pair_id}: product identity matches an existing record.")
        raw = Path(row.pop("local_image")).read_bytes()
        digest, fingerprint, suffix = image_signatures(raw)
        if any(digest == old_digest for _, old_digest, _ in fingerprints):
            raise ValueError(f"{pair_id}: duplicate image bytes.")
        distance, nearest = min(((fingerprint ^ old).bit_count(), path)
                                for path, _, old in fingerprints)
        if distance <= 10:
            raise ValueError(f"{pair_id}: possible near duplicate of {nearest} ({distance}/128).")
        image = IMAGES / (pair_id.removeprefix("holdout-") + suffix)
        if image.exists():
            raise ValueError(f"{pair_id}: image destination already exists.")
        row.update(image=image.relative_to(ROOT).as_posix(), image_sha256=digest,
                   nearest_image=nearest.relative_to(ROOT).as_posix(),
                   nearest_dhash_distance_128=distance,
                   review_status="pending_independent_review")
        fingerprints.append((image, digest, fingerprint))
        seen_ids.add(pair_id)
        for group in groups:
            seen[group].update(keys(row, group))
        pending.append((row, image, raw))

    for row, image, raw in pending:
        image.write_bytes(raw)
        existing.append(row)
        review.append({key: row[key] for key in REVIEW_FIELDS})
    if pending:
        write_jsonl(MANIFEST, existing)
        with REVIEW.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(review)
    print(f"Queued {len(pending)} new pairs for independent review.")


if __name__ == "__main__":
    main()
