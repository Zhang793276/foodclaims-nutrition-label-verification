"""Convert pinned NutriSight training parquet shards to labeled layout candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from foodclaims import ROOT, read_jsonl, write_jsonl
from layout_extract import NAMES, candidates

REVISION = "7d3245ca596f0c8f41dc740ca0fa5987b1e0fd4d"
TAGS = {"sugars": {17, 18}, "fat": {27, 28}}
COLUMNS = ["ner_tags", "tokens", "bboxes", "meta"]


def normalize_barcode(code):
    return str(code).lstrip("0")


def prepare(shards):
    import pyarrow.parquet as pq

    data = ROOT / "data"
    local_codes = {normalize_barcode(row["product_id"]) for row in read_jsonl(data / "products.jsonl")}
    external_urls = {row["image_url"] for row in read_jsonl(data / "retail_zh_pairs.jsonl")}
    groups = []
    seen = set()
    stats = {"source_revision": REVISION, "source_rows_read": 0, "matching_local_barcodes_excluded": 0,
             "matching_external_image_urls_excluded": 0}
    for shard in sorted(shards):
        file = pq.ParquetFile(shard)
        for batch in file.iter_batches(batch_size=32, columns=COLUMNS):
            for row in batch.to_pylist():
                stats["source_rows_read"] += 1
                meta = row["meta"]
                if meta["split"] != "train":
                    raise ValueError("Only official NutriSight train rows may be imported.")
                code = meta["barcode"]
                if normalize_barcode(code) in local_codes:
                    stats["matching_local_barcodes_excluded"] += 1
                    continue
                if meta["no_nutrition_table"]:
                    continue
                if meta["image_url"] in external_urls:
                    stats["matching_external_image_urls_excluded"] += 1
                    continue
                identity = (code, meta["image_id"])
                if identity in seen:
                    continue
                seen.add(identity)
                tokens = []
                for text, box, tag in zip(row["tokens"], row["bboxes"], row["ner_tags"], strict=True):
                    x1, y1, x2, y2 = box
                    tokens.append({"text": text.strip(), "x": (x1 + x2) / 2000,
                                   "y": 1 - (y1 + y2) / 2000, "width": (x2 - x1) / 1000,
                                   "height": (y2 - y1) / 1000, "tag": tag})
                for nutrient in NAMES:
                    options = [{"features": item["features"], "match": item["value_token"]["tag"] in TAGS[nutrient]}
                               for item in candidates(tokens, nutrient)]
                    if not any(item["match"] for item in options):
                        continue
                    groups.append({"barcode": code, "image_id": meta["image_id"], "image_url": meta["image_url"],
                                   "nutrient": nutrient, "group_id": f'{code}:{meta["image_id"]}:{nutrient}',
                                   "candidates": options})
    if not groups:
        raise ValueError("No tagged nutrition candidates were extracted.")
    stats["usable_groups"] = len(groups)
    stats["usable_images"] = len({(r["barcode"], r["image_id"]) for r in groups})
    stats["usable_products"] = len({r["barcode"] for r in groups})
    destination = data / "nutrisight_layout_training.jsonl"
    write_jsonl(destination, [{"dataset": "openfoodfacts/nutrient-detection-layout", **stats}, *groups])
    print(json.dumps(stats, indent=2))


def download_columns(shard, destination):
    """Create a sparse local parquet with only columns used for training."""
    import pyarrow.parquet as pq

    url = f"https://huggingface.co/datasets/openfoodfacts/nutrient-detection-layout/resolve/{REVISION}/data/{shard}"

    def fetch(start, end):
        command = ["curl", "-fLsS", "--max-time", "30", "--retry", "1",
                   "-r", f"{start}-{end}", "-D", "-", f"{url}?offset={start}"]
        result = subprocess.check_output(command)
        # curl writes each redirect header as well as the final partial response.
        matches = list(re.finditer(rb"(?im)^content-range: bytes (\d+)-(\d+)/(\d+)\r?$", result))
        if not matches:
            raise ValueError(f"Missing HTTP Content-Range in response for {shard}.")
        match = matches[-1]
        got_start, got_end, size = map(int, match.groups())
        offset = result.index(b"\r\n\r\n", match.end() - 1) + 4
        content = result[offset:]
        if (got_start, got_end) != (start, end) or len(content) != end - start + 1:
            raise ValueError(f"Invalid range response for {shard}.")
        return size, content

    size, first = fetch(0, 3)
    _, trailer = fetch(size - 8, size - 1)
    length = int.from_bytes(trailer[:4], "little") + 8
    _, footer = fetch(size - length, size - 1)
    with destination.open("wb") as file:
        file.write(first)
        file.seek(size - length)
        file.write(footer)

    metadata = pq.ParquetFile(destination).metadata
    ranges = []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        for offset in range(group.num_columns):
            chunk = group.column(offset)
            if chunk.path_in_schema.split(".")[0] not in COLUMNS:
                continue
            start = chunk.dictionary_page_offset or chunk.data_page_offset
            ranges.append((start, start + chunk.total_compressed_size - 1))
    merged = []
    for start, end in sorted(ranges):
        if merged and start - merged[-1][1] <= 1024:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    with ThreadPoolExecutor(max_workers=5) as pool, destination.open("r+b") as file:
        for (start, _), (_, contents) in zip(merged, pool.map(lambda pos: fetch(*pos), merged), strict=True):
            file.seek(start)
            file.write(contents)
    print(f"{shard}: downloaded {len(merged)} non-image byte ranges", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="*")
    args = parser.parse_args()
    if args.shards:
        prepare(args.shards)
    else:
        with TemporaryDirectory(prefix="food-nutrisight-") as cache:
            shards = [Path(cache) / f"train-{index:05d}-of-00002.parquet" for index in range(2)]
            for destination in shards:
                download_columns(destination.name, destination)
            prepare(shards)
