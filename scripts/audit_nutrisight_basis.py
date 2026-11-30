"""Group official test images by the 100-unit evidence in a second OCR pass."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from foodclaims import read_jsonl, write_jsonl
from scripts.prepare_nutrisight import normalize_barcode

QUANTITY = re.compile(r"(?<![\d.,])100\s*(ml|gr(?:s|ammes?)?|g)(?![\w])", re.I)
SERVING = re.compile(r"(?:serving size|portion size|portion de|portionsgröße|tamaño de)", re.I)


def basis_signals(tokens):
    signals = {"mass": [], "volume": []}
    for i, token in enumerate(tokens):
        candidate = token["text"]
        if i + 1 < len(tokens) and candidate.strip() == "100":
            other = tokens[i + 1]
            # A split amount and unit must share a baseline and be horizontally adjacent.
            if (abs(token["y"] - other["y"]) <= min(token["height"], other["height"]) * 0.6
                    and 0 < other["x"] - token["x"] <= 0.1):
                candidate += " " + other["text"]
        normalized = unicodedata.normalize("NFKC", candidate)
        for found in QUANTITY.finditer(normalized):
            left = " ".join(row["text"] for row in tokens[max(i-3, 0):i])
            if SERVING.search(left + " " + normalized[:found.start()]):
                continue
            key = "volume" if found[1].lower() == "ml" else "mass"
            signals[key].append({"index": i, "text": candidate})
    return signals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inventory", type=Path, required=True)
    cli.add_argument("--ocr-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    expected = {(r["barcode"], r["image_id"]) for r in read_jsonl(args.inventory)}
    output = []
    seen = set()
    for paths_file in sorted(args.ocr_dir.glob("vision-*.ids")):
        paths = paths_file.read_text().splitlines()
        lines = paths_file.with_suffix(".jsonl").read_text().splitlines()
        for path, item in zip(paths, lines, strict=True):
            path = Path(path)
            code, image_id = path.stem.rsplit("-", 1)
            identity = normalize_barcode(code), image_id
            if identity in seen or identity not in expected:
                raise ValueError(f"Duplicate or unexpected image: {identity}")
            seen.add(identity)
            signals = basis_signals(json.loads(item) or [])
            mass, volume = bool(signals["mass"]), bool(signals["volume"])
            status = ("both_signals" if volume else "mass_signal_only") if mass else (
                "volume_signal_only" if volume else "no_signal"
            )
            output.append({"barcode": identity[0], "image_id": image_id,
                           "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "ocr_basis_screen": status, "signals": signals})
    if seen != expected:
        raise ValueError("Second OCR pass does not cover the test inventory.")
    output.sort(key=lambda row: (row["barcode"], row["image_id"]))
    write_jsonl(args.output, output)
    print(dict(Counter(row["ocr_basis_screen"] for row in output)))


if __name__ == "__main__":
    main()
