# Attribution

| Asset | Source and role |
|---|---|
| Original project implementation | The project workspace contains task assembly, layout training, OCR adapters, inference, gates, data checks, scoring and experiment wrappers. Generative AI assisted code development and packaging. See the disclosure. |
| Open Food Facts product data and images | [Open Food Facts data and terms](https://world.openfoodfacts.org/data) and [image access documentation](https://openfoodfacts.github.io/openfoodfacts-server/api/how-to-download-images/). The source publishes its database and photos under distinct terms. |
| NutriSight data and pretrained model | [Pinned dataset](https://huggingface.co/datasets/openfoodfacts/nutrient-detection-layout) and [model card](https://huggingface.co/openfoodfacts/nutrition-extractor). This project consumes the data and model through external libraries. |
| LayoutLMv3 | Huang et al., ACM Multimedia 2022. [DOI](https://doi.org/10.1145/3503161.3548112). |
| Qwen3-VL | [Technical report](https://arxiv.org/abs/2511.21631) and [MLX Community quantized checkpoint](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit). |
| OCR and runtime dependencies | Apple Vision via `vision_ocr.swift`, Hugging Face Transformers and Hub, PyArrow, Pillow, PyTorch, and MLX-VLM. These are invoked through their public interfaces. Dependency versions are recorded in the requirements files. |
| Retail evidence | Each JSONL record identifies the source product page and evidence image. Product photographs remain with their sources. |

The original workspace files do not reliably establish line-by-line human versus AI authorship. The student should verify and describe their actual contributions before signing the submission.
