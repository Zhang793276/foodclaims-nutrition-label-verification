"""Collect a small Open Food Facts sample and its selected nutrition images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GROUPS = ["biscuits", "breakfast-cereals", "chocolates", "potato-chips",
          "breads", "pasta", "crackers", "jams"]
FIELDS = "code,product_name,nutriments,nutrition_data_per,brands,labels_tags,quantity,images"


def download(url, path):
    if path.is_file() and path.stat().st_size:
        return True
    temp = path.with_suffix(path.suffix + ".part")
    result = subprocess.run([
        "curl", "-fLsS", "--retry", "1", "--max-time", "30",
        "-A", "AcademicFoodClaims/1.0 (local research)", url, "-o", str(temp)
    ])
    if result.returncode or not temp.is_file() or not temp.stat().st_size:
        temp.unlink(missing_ok=True)
        return False
    temp.replace(path)
    return True


def image_url(row):
    code = row["code"]
    if not re.fullmatch(r"[0-9]{8,14}", code):
        return None
    directory = "/".join([code[:3], code[3:6], code[6:9], code[9:]]) if len(code) > 8 else code
    images = row.get("images") or {}
    candidates = sorted(k for k in images if re.fullmatch(r"nutrition_[a-z]{2}", k))
    for key in dict.fromkeys(["nutrition_fr", "nutrition_en", *candidates]):
        revision = str(images.get(key, {}).get("rev", ""))
        if revision.isdigit():
            return f"https://images.openfoodfacts.org/images/products/{directory}/{key}.{revision}.full.jpg"
    return None


def collect(limit, fetch_catalog):
    catalog = DATA / "catalog"
    photos = DATA / "photos"
    catalog.mkdir(parents=True, exist_ok=True)
    photos.mkdir(parents=True, exist_ok=True)
    if fetch_catalog:
        for category in GROUPS:
            query = urlencode({"categories_tags": f"en:{category}", "fields": FIELDS, "page_size": 60})
            download(f"https://world.openfoodfacts.org/api/v2/search?{query}", catalog / f"{category}.json")

    products = {}
    for path in sorted(catalog.glob("*.json")):
        if path.stem not in GROUPS:
            continue
        url = f"https://world.openfoodfacts.org/api/v2/search?" + urlencode(
            {"categories_tags": f"en:{path.stem}", "fields": FIELDS, "page_size": 60})
        for row in json.loads(path.read_text()).get("products", []):
            code = str(row.get("code", ""))
            if (not code.isdigit() or row.get("nutrition_data_per") != "100g"
                    or not re.search(r"\d\s*(?:kg|g)\b", row.get("quantity") or "", re.I)):
                continue
            row["code"] = code
            values = row.get("nutriments") or {}
            nutrients = {key: values[f"{key}_100g"] for key in ("sugars", "fat")
                         if isinstance(values.get(f"{key}_100g"), (int, float))
                         and 0 <= values[f"{key}_100g"] <= 100}
            if not nutrients:
                continue
            photo = image_url(row)
            products.setdefault(code, {
                "product_id": code, "name": row.get("product_name"), "brands": row.get("brands"),
                "category": path.stem, "basis": "100g", "nutrition": nutrients,
                "product_url": f"https://world.openfoodfacts.org/product/{code}",
                "catalog_url": url, "image_url": photo,
            })
    if not products:
        raise SystemExit("No eligible products in data/catalog. Run with --fetch-catalog.")
    image_rows = [row for row in products.values() if row["image_url"]]
    import random
    random.Random(37).shuffle(image_rows)
    selected = image_rows[:limit]

    def get_photo(row):
        url = row["image_url"]
        path = photos / f'{row["product_id"]}.jpg'
        if not download(url, path):
            download(url.replace(".full.jpg", ".400.jpg"), path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get_photo, selected))
    output = DATA / "products.jsonl"
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in products.values()))
    print(f"{len(products)} products, {len(image_rows)} with indexed photos, "
          f"{len(list(photos.glob('*.jpg')))} local photos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-catalog", action="store_true")
    parser.add_argument("--images", type=int, default=0)
    args = parser.parse_args()
    if args.images < 0:
        parser.error("--images must be nonnegative")
    collect(args.images, args.fetch_catalog)
