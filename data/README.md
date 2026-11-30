# Data preparation

## Included

- `products.jsonl` and `ocr.jsonl` hold the frozen Open Food Facts catalog subset and OCR derived from public label images.
- `nutrisight_layout_training.jsonl` holds compact features from the official training split. It supports the supplemental training command without fetching source images. Rebuild it with `python -m scripts.prepare_nutrisight` after installing PyArrow and curl.
- `nutrisight_test_inventory.jsonl` and `nutrisight_test_basis_screen.jsonl` record labeled spans, product identity and OCR basis screening for the 199 official test images.
- `nutrisight_rowcol_replication.jsonl` is the 54-image product-held-out manifest. It includes original image URLs, SHA-256 and frozen OCR. The 10-image visual audit is a separate JSONL.
- The two retail manifests retain source links, short claim excerpts, image digests and labels. Original retailer images and their raw OCR caches are retrieved or regenerated locally.

## Restore

From the repository root, run `python -m scripts.restore_assets official-test`. It retrieves the official test Parquet from [NutriSight](https://huggingface.co/datasets/openfoodfacts/nutrient-detection-layout/tree/7d3245ca596f0c8f41dc740ca0fa5987b1e0fd4d) into `data/download/` and verifies the configured SHA-256. The test shard is about 41 MB and contains original image bytes, OCR tokens and boxes, metadata, and annotations.

Use `python -m scripts.restore_assets replication-images` to restore the original 54 product photographs into `data/photos/` by URL and hash. Use `python -m scripts.restore_assets retail` on macOS to retrieve listed retailer image versions into their manifest paths and regenerate OCR with `zh-Hant` and English. If a file differs from its historical hash, use the saved-output replay or obtain the original bytes before rerunning.

To recalculate official train/test overlap, retrieve the two pinned train shards with `download_columns` in `scripts.prepare_nutrisight`, then point `scripts.audit_nutrisight_test` at that directory. All three filenames are defined in the preparations and audit scripts. Rebuilding the local replication split also requires the original catalog photos and uses `scripts.freeze_nutrisight_replication`. The supplied frozen manifest is enough for its fresh inference.

## Checkpoints

Run the corresponding `scripts.restore_assets qwen` or `scripts.restore_assets nutrisight` command. It pins the snapshot revision and verifies the weights. The two large weight files are about 3.21 GB total and are external to the archive. See `configs/experiments.json`.

Open Food Facts data and images follow their published terms. Shop images and listing evidence were collected for research and are referenced by source URL. See the attribution file before redistributing any original assets.

Example overlap-audit commands from the repository root:

```sh
python -m scripts.restore_assets official-test
python - <<'PY'
from pathlib import Path
from scripts.prepare_nutrisight import download_columns

root = Path("data/download")
for index in range(2):
    name = f"train-{index:05d}-of-00002.parquet"
    download_columns(name, root / name)
PY
mkdir -p results/rerun
python -m scripts.audit_nutrisight_test data/download \
  --summary results/rerun/test_audit.json \
  --manifest results/rerun/test_inventory.jsonl
```
