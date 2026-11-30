"""Restore the revision-pinned public dataset, checkpoints and original image inputs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from urllib.parse import urlparse

from foodclaims import ROOT, ocr, read_jsonl, write_jsonl
from scripts.evaluate_public_baselines import MODELS, WEIGHT_HASHES

DATA = ROOT / "data"
HUB = "https://huggingface.co"
DATASET = "openfoodfacts/nutrient-detection-layout"
REVISION = "7d3245ca596f0c8f41dc740ca0fa5987b1e0fd4d"
TEST_FILE = "test-00000-of-00001.parquet"
TEST_SHA = "b4da7395d741da899349d56a07d95558e404729730d3a97043fe1d5ff0d7863e"


def sha(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def download(url, path, expected):
    if urlparse(url).scheme != "https" or not path.is_relative_to(ROOT):
        raise ValueError(f"Unexpected URL or path: {url} {path}")
    if path.is_file() and sha(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "2", "--max-time", "300", url, "-o", str(temporary)], check=True)
    if sha(temporary) != expected:
        temporary.unlink()
        raise ValueError(f"Unexpected bytes from {url}. Use the original version or cached results.")
    temporary.replace(path)


def restore_images(records):
    for row in records:
        path = (ROOT / row["image"]).resolve()
        if not path.is_relative_to(DATA):
            raise ValueError(f"Image is outside the data directory: {path}")
        download(row["image_url"], path, row["image_sha256"])


def retail():
    pairs = read_jsonl(DATA / "retail_zh_regression_v2.jsonl")
    restore_images(pairs)
    images = [ROOT / row["image"] for row in pairs]
    tokens = ocr(images, language="zh-Hant")
    if len(tokens) != len(pairs) or any(item is None for item in tokens):
        raise ValueError("OCR failed for one or more restored images.")
    for name in ("retail_zh_regression_v2", "retail_zh_pairs"):
        selected = {r["pair_id"] for r in read_jsonl(DATA / (name + ".jsonl"))}
        write_jsonl(DATA / (name + "_ocr.jsonl"), [
            {"pair_id": row["pair_id"], "image_sha256": row["image_sha256"], "tokens": result}
            for row, result in zip(pairs, tokens, strict=True) if row["pair_id"] in selected
        ])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("asset", choices=("official-test", "qwen", "nutrisight", "replication-images", "retail"))
    args = cli.parse_args()
    if args.asset == "official-test":
        download(f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/data/{TEST_FILE}?download=true",
                 DATA / "download" / TEST_FILE, TEST_SHA)
    elif args.asset == "replication-images":
        restore_images(read_jsonl(DATA / "nutrisight_rowcol_replication.jsonl"))
    elif args.asset == "retail":
        retail()
    else:
        from huggingface_hub import snapshot_download
        repo, rev = MODELS[args.asset]
        checkpoint = ROOT / "checkpoints" / args.asset
        snapshot_download(repo_id=repo, revision=rev, local_dir=checkpoint,
                          ignore_patterns=["*.bin", "onnx/*", "onnx/**", "*.msgpack", "*.h5", "*.ot"])
        if sha(checkpoint / "model.safetensors") != WEIGHT_HASHES[args.asset]:
            raise ValueError("Checkpoint SHA-256 does not match the recorded experiment.")
    print(f"Verified or restored: {args.asset}")


if __name__ == "__main__":
    main()
