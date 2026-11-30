"""Render matched, explicitly synthetic Chinese nutrition tables for a basis diagnostic."""
import argparse
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from foodclaims import ROOT, RULES, ocr, verdict, write_jsonl


SPECS = (
    ("sugar_free", "無糖", 0.0),
    ("sugar_free", "無糖", 1.2),
    ("low_sugar", "低糖", 6.0),
    ("fat_free", "無脂肪", 0.0),
    ("low_fat", "低脂肪", 1.6),
    ("low_fat", "低脂肪", 4.8),
)
VARIANTS = {
    "mass_column": ("每份", "每100公克", "每一份量25公克"),
    "volume_column": ("每份", "每100毫升", "每一份量25毫升"),
    "serving_only": ("每份", "", "每一份量25公克"),
    "mass_in_serving_size": ("每份", "", "每一份量 100公克"),
}


def render(variant, nutrient, amount, font_path):
    image = Image.new("RGB", (900, 660), "white")
    draw = ImageDraw.Draw(image)
    normal = ImageFont.truetype(str(font_path), 29)
    bold = ImageFont.truetype(str(font_path), 36)
    draw.text((48, 25), "營養標示", font=bold, fill="black")
    serving, basis, serving_size = VARIANTS[variant]
    draw.text((50, 80), serving_size, font=normal, fill="black")
    draw.line((46, 133, 854, 133), fill="black", width=2)
    columns = (490, 740)
    for label, x in zip((serving, basis), columns, strict=True):
        draw.text((x, 158), label, font=normal, anchor="mm", fill="black")
    draw.line((46, 184, 854, 184), fill="black", width=2)
    total_sugar = amount if nutrient == "sugars" else 2.4
    total_fat = amount if nutrient == "fat" else 8.0
    multiplier = 1 if variant == "mass_in_serving_size" else .25
    rows = (
        ("熱量", 176, "大卡"), ("蛋白質", 6.4, "公克"),
        ("脂肪", total_fat, "公克"), ("飽和脂肪", min(total_fat, 1.2), "公克"),
        ("反式脂肪", 0, "公克"), ("碳水化合物", 28, "公克"),
        ("糖", total_sugar, "公克"), ("糖醇", 8.4, "公克"), ("鈉", 156, "毫克"),
    )
    for i, (label, total, unit) in enumerate(rows):
        y = 213 + i * 46
        draw.text((51, y), label, font=normal, anchor="lm", fill="black")
        draw.text((columns[0], y), f"{total * multiplier:g} {unit}",
                  font=normal, anchor="mm", fill="black")
        if basis:
            draw.text((columns[1], y), f"{total:g} {unit}",
                      font=normal, anchor="mm", fill="black")
        draw.line((46, y + 24, 854, y + 24), fill="#bbbbbb", width=1)
    return image


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True, help="Font with traditional Chinese glyphs.")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, (claim, text, amount) in enumerate(SPECS, 1):
        nutrient, threshold, _ = RULES[claim]
        for variant in VARIANTS:
            pair_id = f"synthetic-{case:02d}-{variant}"
            image = out / f"{pair_id}.png"
            render(variant, nutrient, amount, args.font).save(image)
            core = variant == "mass_column"
            rows.append({
                "pair_id": pair_id, "matched_template": case, "variant": variant,
                "evidence_type": "synthetic_diagnostic",
                "claim_excerpt": text, "claim_type": claim, "nutrient": nutrient,
                "image": str(image), "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "printed_value_g": amount if variant != "serving_only" else amount * .25,
                "basis": "per_100g" if core else ("per_100ml" if variant == "volume_column" else "per_serving"),
                "subset": "core" if core else "basis_challenge",
                "expected": verdict(amount, threshold) if core else "insufficient",
            })
    images = [Path(row["image"]) for row in rows]
    tokens = ocr(images, language="zh-Hant")
    if len(tokens) != len(rows) or any(not item for item in tokens):
        raise ValueError("Missing diagnostic OCR output.")
    write_jsonl(out / "pairs.jsonl", rows)
    write_jsonl(out / "ocr.jsonl", [
        {"pair_id": row["pair_id"], "image_sha256": row["image_sha256"], "tokens": item}
        for row, item in zip(rows, tokens, strict=True)
    ])
    print(f"{len(rows)} diagnostic images in {out}")


if __name__ == "__main__":
    main()
