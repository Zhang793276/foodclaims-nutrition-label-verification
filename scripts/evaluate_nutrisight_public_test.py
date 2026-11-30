"""Evaluate the public NutriSight test images against their original annotations."""
import argparse
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image, ImageOps
import pyarrow.parquet as pq

from foodclaims import RULES, read_jsonl, write_json
from scripts.analyze_zh_pairs import proportion
from scripts.audit_nutrisight_test import TARGETS, exact_amount, labeled_spans
from scripts.evaluate_public_baselines import MODELS, WEIGHT_HASHES, parse_qwen
from scripts.prepare_nutrisight import REVISION, normalize_barcode

NUTRIENTS = ("sugars", "fat")
TEST_SHA256 = "b4da7395d741da899349d56a07d95558e404729730d3a97043fe1d5ff0d7863e"
PROMPT = (
    "Read this nutrition label, in whatever language it is printed. Extract total sugars and total fat "
    "in grams from an explicit per 100 g column. Use only per 100 g, never per serving or per 100 ml. "
    "Distinguish sugars from carbohydrates, added sugars, and polyols, and total fat from saturated fat. "
    "Leave a value null if its row, unit, or column is uncertain. Do not convert or estimate. "
    'Return one JSON object of the form {"sugars":{"value":null,"unit":null,"basis":null},'
    '"fat":{"value":null,"unit":null,"basis":null}}. For a readable amount set the value to a number, '
    'unit to "g" and basis to "100g".'
)
MASS = re.compile(r"(?<![\d.])100\s*g\b", re.IGNORECASE)
SERVING = re.compile(r"(?:serving size|portion size|portion de|portionsgr|tama.o de|每一份量)", re.I)


def header_matches(tokens, boxes):
    evidence = []
    for i, token in enumerate(tokens):
        following = " ".join(tokens[i:i + 2])
        if i + 1 < len(tokens):
            a, b = boxes[i], boxes[i + 1]
            if not (min(a[3], b[3]) > max(a[1], b[1]) and 0 <= b[0] - a[2] <= 65):
                following = token
        if not MASS.search(following):
            continue
        preceding = " ".join(tokens[max(0, i - 3):i + 1])
        if SERVING.search(preceding + " " + following):
            continue
        evidence.append({"token_index": i, "text": following.strip()})
    return evidence


def decode_qwen(response):
    trimmed = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.I)
    try:
        data = json.loads(trimmed)
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    fields = {key.strip(): value for key, value in data.items()}
    if len(fields) != len(data):
        fields = {}
    parsed = {nutrient: parse_qwen(json.dumps(fields.get(nutrient))) for nutrient in NUTRIENTS}
    return {"values": {n: pair[0] for n, pair in parsed.items()},
            "reasons": {n: pair[1] for n, pair in parsed.items()}, "response": response}


def load_qwen(path):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(str(path))
    prompt = apply_chat_template(processor, model.config, PROMPT, num_images=1)

    def predict(image, tokens, boxes):
        image.thumbnail((1400, 1400))
        output = generate(model, processor, prompt, image=[image], max_tokens=160,
                          temperature=0.0, verbose=False)
        return decode_qwen(output.text.strip())
    return predict


def load_nutrisight(path, device="cpu"):
    import torch
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

    torch.set_num_threads(4)
    processor = LayoutLMv3Processor.from_pretrained(path, apply_ocr=False, local_files_only=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch build and an available GPU are required.")
    model = LayoutLMv3ForTokenClassification.from_pretrained(path, local_files_only=True).to(device).eval()

    def predict(image, words, boxes):
        pairs = [(word.strip(), box) for word, box in zip(words, boxes, strict=True) if word.strip()]
        if not pairs:
            return {"values": {n: None for n in NUTRIENTS}, "reason": "no_official_ocr_tokens"}
        tokens, locations = map(list, zip(*pairs))
        encoded = processor(images=image, text=tokens, boxes=locations, truncation=True,
                            max_length=512, return_tensors="pt")
        ids = encoded.word_ids()
        with torch.inference_mode():
            labels = model(**encoded.to(device)).logits[0].argmax(dim=-1).tolist()
        aligned = [(tokens[k], model.config.id2label[labels[i]]) for i, k in enumerate(ids)
                   if k is not None and (i == 0 or ids[i-1] != k)]
        spans = labeled_spans(*zip(*aligned)) if aligned else dict.fromkeys(TARGETS, [])
        amounts = {n: exact_amount(spans[f"{n.upper()}_100G"]) for n in NUTRIENTS}
        return {"values": {n: pair[0] for n, pair in amounts.items()},
                "reasons": {n: pair[1] for n, pair in amounts.items()}, "predicted_spans": spans}
    return predict


def score(rows, method):
    metrics = {}
    for nutrient in NUTRIENTS:
        key = nutrient.upper()
        cases = [(row["predictions"][method]["values"][nutrient], row["values_g"][f"{key}_100G"],
                  row["values_g"][f"{key}_SERVING"]) for row in rows]
        mass = [(p, g, s) for p, g, s in cases if g is not None]
        decided = [(p, g, s) for p, g, s in mass if p is not None]
        dual = [(p, g, s) for p, g, s in mass if s is not None]
        separable = [(p, g, s) for p, g, s in dual if abs(g - s) > 0.5]
        correct = [(p, g, s) for p, g, s in decided if abs(p - g) <= 0.5]
        metrics[nutrient] = {
            "coverage": proportion(len(decided), len(mass)),
            "within_0_5g_all": proportion(len(correct), len(mass)),
            "within_0_5g_given_reading": proportion(len(correct), len(decided)),
            "dual_coverage": proportion(sum(p is not None for p, _, _ in dual), len(dual)),
            "dual_within_0_5g": proportion(sum(p is not None and abs(p-g) <= 0.5 for p,g,_ in dual), len(dual)),
            "matches_serving_not_mass": proportion(
                sum(p is not None and abs(p-s) <= 0.5 and abs(p-g) > 0.5 for p,g,s in separable),
                len(separable)
            ),
            "threshold_correct_all": {
                claim: proportion(sum(p is not None and (p <= t) == (g <= t) for p,g,_ in mass), len(mass))
                for claim, (n,t,_) in RULES.items() if n == nutrient
            },
        }
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("qwen", "nutrisight"))
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--inventory", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                     help="NutriSight backend. Qwen uses MLX.")
    args = cli.parse_args()
    if args.model == "qwen" and args.device != "cpu":
        cli.error("The pinned Qwen checkpoint uses MLX. CUDA is available for NutriSight.")
    with (args.checkpoint / "model.safetensors").open("rb") as f:
        weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if weight_hash != WEIGHT_HASHES[args.model]:
        raise ValueError("Unexpected checkpoint weights.")
    with args.parquet.open("rb") as f:
        parquet_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if parquet_hash != TEST_SHA256:
        raise ValueError("Unexpected official test Parquet checksum.")
    gold = {(row["barcode"], row["image_id"]): row for row in read_jsonl(args.inventory)}
    if len(gold) != 199:
        raise ValueError("Expected all 199 official test identities.")
    reader = pq.ParquetFile(args.parquet)
    names = json.loads(reader.schema_arrow.metadata[b"huggingface"])["info"]["features"]["ner_tags"]["feature"]["names"]
    predict = (load_qwen(args.checkpoint) if args.model == "qwen"
               else load_nutrisight(args.checkpoint, args.device))
    results = []
    seen = set()
    for batch in reader.iter_batches(batch_size=4, columns=["image", "tokens", "bboxes", "ner_tags", "meta"]):
        for row in batch.to_pylist():
            meta = row["meta"]
            identity = normalize_barcode(meta["barcode"]), meta["image_id"]
            record = gold[identity]
            spans = labeled_spans(row["tokens"], [names[t] for t in row["ner_tags"]])
            if (meta["split"] != "test" or meta["image_url"] != record["image_url"]
                    or record["spans"] != spans or identity in seen):
                raise ValueError(f"Parquet row diverges from the pinned inventory: {identity}")
            seen.add(identity)
            if any(record[key] for key in ("no_nutrition_table", "official_train_barcode_overlap",
                                           "official_train_image_url_overlap", "local_catalog_barcode_overlap")):
                continue
            raw = row["image"]["bytes"]
            with Image.open(BytesIO(raw)) as image:
                oriented = ImageOps.exif_transpose(image).convert("RGB")
            result = predict(oriented, row["tokens"], row["bboxes"])
            predictions = {args.model: result}
            if args.model == "qwen":
                header = header_matches(row["tokens"], row["bboxes"])
                predictions["qwen_ocr_header"] = {
                    "values": result["values"] if header else dict.fromkeys(NUTRIENTS),
                    "ocr_header_candidates": header,
                }
            results.append(dict(record, image_sha256=hashlib.sha256(raw).hexdigest(), predictions=predictions))
            if len(results) % 10 == 0:
                print(f"{args.model}: {len(results)} images", flush=True)
    if seen != gold.keys() or not results:
        raise ValueError("Incomplete evaluation.")
    packages = ("mlx", "mlx-vlm", "transformers") if args.model == "qwen" else ("torch", "transformers")
    report = {"source_revision": REVISION, "split": "official_test", "model": MODELS[args.model],
              "weight_sha256": weight_hash, "inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
              "parquet_sha256": parquet_hash,
              "qwen_prompt": PROMPT if args.model == "qwen" else None,
              "runtime": {p: version(p) for p in packages},
              "device": "mlx" if args.model == "qwen" else args.device,
              "images": len(results), "metrics": {method: score(results, method) for method in predictions},
              "rows": results}
    write_json(args.output, report)
    print(f"{args.model}: {len(results)} images evaluated", flush=True)


if __name__ == "__main__":
    main()
