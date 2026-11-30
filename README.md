# Nutrition-label evidence verification

This project evaluates when a visual reader confuses amounts per 100 g with amounts per serving or per 100 mL. The main study compares direct Qwen3-VL readings with a header check and a row–column confirmation check. NutriSight is a domain-specific reference on its official test split. Earlier project experiments train a lightweight layout candidate ranker and a claim-verification baseline.

## Repository map

| Path | Contents |
|---|---|
| `foodclaims.py`, `layout_extract.py`, `zh_nutrition.py` | Claim inference, deterministic baseline training, OCR layout ranker and Chinese nutrition parsing |
| `scripts/` | Data preparation, model inference, evaluation, summary replay and image OCR |
| `configs/experiments.json` | Dataset and weight revisions, hashes, training settings, input and metric definitions |
| `data/` | Dataset instructions, frozen inventories, reference values, public-source OCR and compact training features |
| `artifacts/` | Small project-trained JSON checkpoints used by the original CLIs |
| `results/`, `figures/` | Recorded predictions, metric summaries, experiment log and result plots |
| `ATTRIBUTION.md`, `AI_DISCLOSURE.md`, `LICENSE` | Code attribution, tool use and licensing status |

## Install

Use Python 3.11 and a runtime-specific virtual environment. Base replay requires Pillow and PyArrow and works on macOS or Linux. Internet access is needed to fetch missing public assets. Fresh local OCR uses Apple Vision and needs macOS with Swift Command Line Tools.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reported public runs used Python 3.11, Transformers 5.19.0, Pillow 12.3.0 and PyArrow 24.0.0. The recorded NutriSight run used PyTorch 2.14.1 on an Apple Silicon CPU. The recorded Qwen run used Apple Silicon with MLX 0.29.3 and MLX-VLM 0.3.9. Keep MLX and PyTorch installs in separate environments if dependencies conflict.

- **NVIDIA RTX A5000 (Linux).** Install a CUDA-enabled PyTorch/torchvision pair appropriate for your driver, plus the packages in `requirements-nutrisight.txt`. Check `torch.cuda.is_available()` before running `--device cuda`. The archive exposes a CUDA path for NutriSight. The paper reports the recorded CPU run, and the A5000 path has not been benchmarked in this package.
- **Apple Silicon.** Install `requirements-mlx.txt` for the pinned 4-bit Qwen checkpoint. The released MLX weights require MLX. Replaying stored outputs on Linux requires no MLX installation. The lightweight training experiments use CPU on either platform.

## Recompute the paper table from recorded predictions

```sh
python -m scripts.reproduce replay
```

This command reruns the scoring code, joining the saved predictions by image identity and verifying relevant image hashes. It writes `results/rerun/paper_table.csv`, `row_column.json` and `official_baselines.json`. It requires no model weights or images. `results/results.csv` is the reference table for this command. The retained predictions and official image/OCR screen are included.

| Qwen setting | Official mass screen, correct / returned | Product-held-out, correct / returned | Chinese retail, correct / returned |
|---|---:|---:|---:|
| Direct | 144/227 | 60/101 | 4/11 |
| Header | 132/210 | 53/85 | 4/11 |
| Row–column | 44/45 | 20/24 | 2/2 |

The denominators for total scorable items are 233, 107 and 11, respectively. Results report nutrient-level counts. The 20 visually checked official volume-only images yield 20, 0 and 0 unsupported mass outputs. The 3 retail basis challenges yield 3, 0 and 0.

## Train the project baselines

Use the included frozen product catalog and cached OCR. These commands fit project-owned lightweight weights. The public Qwen and NutriSight weights are reused for inference.

```sh
python foodclaims.py train
python layout_extract.py
python layout_extract.py --supplement data/nutrisight_layout_training.jsonl
python foodclaims.py verify '本品低糖' --table-100g '{"sugars":4.2}'
```

The learned checkpoints are written under `artifacts/`. The original CLIs also write metric files there. The layout ranker uses 900 full-batch steps, fixed initialization, a deterministic product split and development-only calibration. No random seed is used in these deterministic routines. Qwen inference uses temperature 0. Full labels and tested settings are listed in `configs/experiments.json`.

## Fresh model inference

Follow [data setup](data/README.md) to restore test data, checkpoints and optional retail images. The commands below write to `results/rerun/`.

```sh
python -m scripts.restore_assets official-test
python -m scripts.restore_assets nutrisight
python -m scripts.reproduce official-nutrisight
# On the course GPU, use the Linux CUDA environment.
python -m scripts.reproduce official-nutrisight --device cuda
# In the Apple Silicon MLX environment.
python -m scripts.restore_assets qwen
python -m scripts.reproduce official-qwen
# Reapply the row/column rule to archived official Qwen responses and original OCR.
python -m scripts.reproduce official-row-column
python -m scripts.restore_assets replication-images
python -m scripts.reproduce replication
python -m scripts.restore_assets retail
python -m scripts.reproduce retail
```

The official test uses embedded images and published OCR. Retail restore regenerates Chinese OCR with the local Vision runtime. OCR outputs can vary across macOS releases or fail to restore when a retailer changes a URL. The saved-output replay is available independently of those sources. The product-held-out references are structured database values, with a 10-image visual audit. The Chinese retail cohort is a prior development regression set.

## Submission, citations and AI use

The course requires an anonymously accessible public repository URL. The package is ready to copy into such a repository after the project owner confirms licensing and public distribution. The local archive and its contents do not create a public URL. Review [attribution](ATTRIBUTION.md), [AI disclosure](AI_DISCLOSURE.md) and [data requirements](data/README.md) before submitting.

To submit, copy this directory into an empty public GitHub repository and use that repository's root page URL. After pushing, open the URL in a private browser window to verify that access does not require signing in. Use the contents of the folder as the repository root so the README and dependencies appear immediately. Keep the public URL available for the full course period.
