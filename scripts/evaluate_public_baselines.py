"""Evaluate public NutriSight and Qwen checkpoints on the paired Chinese pilot."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import unicodedata

from foodclaims import ROOT, RULES, recognize, read_jsonl, verdict, write_json
from zh_nutrition import mass_headers, normalize_chinese_claim, tidy

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODELS = {
    "nutrisight": ("openfoodfacts/nutrition-extractor", "4c28d479f332339ffc367d9aae66036a4583127c"),
    "qwen": ("mlx-community/Qwen3-VL-2B-Instruct-4bit", "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"),
}
WEIGHT_HASHES = {
    "nutrisight": "3f81a1228baf9eb80cebba31650adbaa161dd31dfa4ca315dc5802150cacc8ca",
    "qwen": "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb",
}
NUMBER_WITH_UNIT = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*(公克|克|g)?", re.I)
QUOTED_NUMBER = re.compile(r"[0-9]{1,3}(?:\.[0-9]+)?")
PROMPT = (
    "閱讀圖片中的食品營養標示。找出{nutrient}在明確標為「每100公克」的欄位所列的數值。"
    "總糖與碳水化合物、糖醇、添加糖是不同欄位；總脂肪與飽和脂肪是不同欄位。"
    "不要用每份或每100毫升，也不要換算。若行名、欄頭、單位或數字不清楚，value填null。"
    '只回傳JSON，欄位為 "value"（克數或null）、"unit"（可讀時為"g"，否則null）、'
    '"basis"（可讀時為"100g"，否則null）。'
)


def get_spans(words, labels, confidences, target):
    """Keep token order, and use adjacent BIO tokens for the annotated value span."""
    spans = []
    active = None
    for word, label, confidence in zip(words, labels, confidences, strict=True):
        if label == "B-" + target:
            active = {"words": [word], "confidence": [confidence]}
            spans.append(active)
        elif label == "I-" + target and active is not None:
            active["words"].append(word)
            active["confidence"].append(confidence)
        else:
            active = None
    return spans


def normalized_box(item):
    x, y, w, h = (item[k] for k in ("x", "y", "width", "height"))
    def on_grid(value):
        return max(0, min(1000, round(value * 1000)))
    return [on_grid(x - w / 2), on_grid(1 - y - h / 2),
            on_grid(x + w / 2), on_grid(1 - y + h / 2)]


def has_ocr_mass_header(tokens):
    return bool(mass_headers([dict(token, word=tidy(token["text"])) for token in tokens or ()]))


def nutrisight_reader(path):
    import torch
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

    torch.set_num_threads(4)
    processor = LayoutLMv3Processor.from_pretrained(path, apply_ocr=False, local_files_only=True)
    model = LayoutLMv3ForTokenClassification.from_pretrained(path, local_files_only=True).eval()

    def extract(image, ocr_tokens, nutrient):
        tokens = [token for token in ocr_tokens or () if token["text"].strip()]
        if not tokens:
            return None, {"reason": "no_ocr_tokens"}
        # LayoutLMv3 was trained with reading-order OCR tokens.
        words = [t["text"] for t in tokens]
        encoded = processor(images=image, text=words, boxes=[normalized_box(t) for t in tokens],
                            truncation=True, max_length=512, return_tensors="pt")
        word_ids = encoded.word_ids()
        with torch.inference_mode():
            confidence, ids = model(**encoded).logits[0].softmax(dim=-1).max(dim=-1)
        aligned = [(words[word_id], model.config.id2label[ids[i].item()], confidence[i].item())
                   for i, word_id in enumerate(word_ids) if word_id is not None
                   and (i == 0 or word_ids[i-1] != word_id)]
        target = nutrient.upper() + "_100G"
        spans = get_spans(*zip(*aligned), target) if aligned else []
        note = {"predicted_spans": spans, "ocr_words": len(words), "model_words": len(aligned)}
        if not has_ocr_mass_header(tokens):
            return None, dict(note, reason="no_explicit_100g_header_in_ocr")
        values = set()
        for span in spans:
            text = unicodedata.normalize("NFKC", "".join(span["words"])).strip()
            match = NUMBER_WITH_UNIT.fullmatch(text)
            if match:
                value = float(match[1].replace(",", "."))
                if 0 <= value <= 100:
                    values.add(value)
        if len(values) != 1:
            return None, dict(note, reason="ambiguous_or_no_target_span")
        return next(iter(values)), note
    return extract


def parse_qwen(response):
    trimmed = response.strip()
    if trimmed.startswith("```"):
        trimmed = re.sub(r"^```(?:json)?\s*|\s*```$", "", trimmed, flags=re.I)
    try:
        record = json.loads(trimmed)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(record, dict):
        return None, "invalid_json_object"
    value = record.get("value")
    if isinstance(value, str) and QUOTED_NUMBER.fullmatch(value.strip()):
        value = float(value.strip())
    if (type(value) not in (int, float) or not 0 <= value <= 100 or
            record.get("basis") != "100g" or record.get("unit") != "g"):
        return None, "missing_value_or_100g_unit"
    return float(value), None


def qwen_reader(path):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(str(path))
    def extract(image, _tokens, nutrient):
        label = {"sugars": "總糖（糖）", "fat": "總脂肪（脂肪）"}[nutrient]
        prompt = apply_chat_template(processor, model.config, PROMPT.format(nutrient=label), num_images=1)
        # Set a resolution ceiling without enlarging or otherwise changing input image pixels.
        image.thumbnail((1400, 1400))
        output = generate(model, processor, prompt, image=[image], max_tokens=96,
                          temperature=0.0, verbose=False)
        response = output.text if hasattr(output, "text") else str(output)
        value, reason = parse_qwen(response)
        return value, {"raw_response": response, "reason": reason}
    return extract


def summary(rows):
    core = [r for r in rows if r["subset"] == "core"]
    decisions = [r for r in core if r["verdict"] != "insufficient"]
    matches = sum(r["verdict"] == r["expected"] for r in decisions)
    challenge = [r for r in rows if r["subset"] != "core"]
    incorrect_challenge_decisions = sum(r["verdict"] != "insufficient" for r in challenge)
    return {
        "core": len(core), "decided": len(decisions), "correct": matches,
        "coverage": len(decisions) / len(core),
        "accuracy_among_decided": matches / len(decisions) if decisions else None,
        "correct_over_all": matches / len(core),
        "values_within_0_5g": sum(abs(r["value_g_per_100g"] - r["printed_value_g"]) <= .5
                                   for r in decisions if r["nutrient_used"] == r["nutrient"]),
        "challenges": dict(Counter(r["subset"] for r in challenge)),
        "challenge_abstentions": sum(r["verdict"] == "insufficient" for r in challenge),
        "challenge_incorrect_decision_rate": (
            incorrect_challenge_decisions / len(challenge) if challenge else None
        ),
        "challenge_false_support_rate": (
            sum(r["verdict"] == "supported" for r in challenge) / len(challenge) if challenge else None
        ),
        "challenge_abstentions_by_subset": dict(Counter(
            r["subset"] for r in challenge if r["verdict"] == "insufficient"
        )),
    }


def main():
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=MODELS)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", default="zh-paired-v1")
    parser.add_argument("--pairs", type=Path, default=DATA / "retail_zh_pairs.jsonl")
    parser.add_argument("--ocr", type=Path, default=DATA / "retail_zh_pairs_ocr.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo, revision = MODELS[args.baseline]
    with (args.checkpoint / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if weight_hash != WEIGHT_HASHES[args.baseline]:
        raise ValueError(f"Checkpoint SHA256 mismatch for {repo}@{revision}")
    reader = (nutrisight_reader if args.baseline == "nutrisight" else qwen_reader)(args.checkpoint)
    pairs_path, ocr_path = args.pairs, args.ocr
    cache = {r["pair_id"]: r for r in read_jsonl(ocr_path)}
    rows = []
    ocr_confirmation_rows = []
    for row in read_jsonl(pairs_path):
        source = ROOT / row["image"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image sha256 mismatch for {row['pair_id']}")
        cached = cache[row["pair_id"]]
        if cached["image_sha256"] != row["image_sha256"]:
            raise ValueError(f"Stale OCR snapshot for {row['pair_id']}")
        claims = list(recognize(normalize_chinese_claim(row["claim_excerpt"])))
        nutrient, threshold, _ = RULES[claims[0]] if len(claims) == 1 else (None, None, ())
        value = None
        evidence = {"reason": "claim_outside_absolute_content_scope"}
        if nutrient:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            value, evidence = reader(image, cached["tokens"], nutrient)
        outcome = verdict(value, threshold) if nutrient else "insufficient"
        print(row["pair_id"], outcome, value, flush=True)
        rows.append(dict(row, parsed_claims=claims, nutrient_used=nutrient,
                         verdict=outcome, value_g_per_100g=value, evidence=evidence))
        if args.baseline == "qwen":
            confirmed = has_ocr_mass_header(cached["tokens"])
            ocr_confirmation_rows.append(dict(
                rows[-1], ocr_mass_header_detected=confirmed,
                verdict=outcome if confirmed else "insufficient",
                value_g_per_100g=value if confirmed else None,
            ))
    packages = ("torch", "transformers") if args.baseline == "nutrisight" else (
        "mlx", "mlx-vlm", "transformers"
    )
    result = {
        "baseline": args.baseline, "model_repo": repo, "revision": revision,
        "weight_sha256": weight_hash,
        "runtime": {name: version(name) for name in packages},
        "dataset": args.dataset,
        "dataset_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
        "ocr_sha256": hashlib.sha256(ocr_path.read_bytes()).hexdigest(),
        "summary": summary(rows), "rows": rows,
    }
    if args.baseline == "qwen":
        result["ocr_mass_header_ablation"] = {
            "summary": summary(ocr_confirmation_rows),
            "predictions": [
                {key: row[key] for key in ("pair_id", "ocr_mass_header_detected", "verdict",
                                          "value_g_per_100g")}
                for row in ocr_confirmation_rows
            ],
        }
    output = args.output or ARTIFACTS / f"public_baseline_{args.baseline}.json"
    write_json(output, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
