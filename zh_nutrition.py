"""Conservative extraction from Chinese nutrition tables with explicit 100 g columns."""
import re
import unicodedata

MASS_HEADER = re.compile(r"(?:每|以)?100(?:公克|克|g)")
SERVING = re.compile(r"每(?:一)?份")
GRAM_VALUE = re.compile(r"^(\d{1,3}(?:[.,]\d+)?)(?:公克|克|g)$")
BARE_VALUE = re.compile(r"^\d{1,3}(?:[.,]\d+)?$")
ROWS = {
    "sugars": {"糖", "总糖", "總糖", "糖分", "糖類", "糖类"},
    "fat": {"脂肪", "总脂肪", "總脂肪", "脂肪总量", "脂肪總量"},
    "energy": {"熱量", "热量", "能量"},
    "protein": {"蛋白質", "蛋白质"},
    "carbs": {"碳水化合物"},
    "fiber": {"膳食纖維", "膳食纤维"},
    "sodium": {"鈉", "钠"},
    "saturated_fat": {"飽和脂肪", "饱和脂肪", "飽和脂肪酸", "饱和脂肪酸"},
    "trans_fat": {"反式脂肪", "反式脂肪酸"},
}
COMPARATOR = {"<", ">", "≤", "≥", "≈", "~", "‹", "›"}
CLAIM_TRANSLATION = str.maketrans("無減較屬", "无减较属")


def normalize_chinese_claim(text):
    text = unicodedata.normalize("NFKC", text).translate(CLAIM_TRANSLATION)
    # Process descriptions and sugar addition need evidence beyond absolute amounts.
    if re.search(r"低糖\s*[腌醃漬渍]|无加糖|不加糖|低脂\s*[鲜鮮]奶(?:製|制)", text):
        return ""
    return re.sub(r"(?:零|0|无)脂(?!肪)", "无脂肪", text)


def tidy(value):
    return "".join(unicodedata.normalize("NFKC", value).casefold().split()).strip(":：；;。")


def same_row(a, b):
    return abs(a["y"] - b["y"]) <= .52 * min(a["height"], b["height"])


def mass_headers(tokens):
    headers = [t for t in tokens if MASS_HEADER.fullmatch(t["word"])]
    for token in tokens:
        if token["word"] not in {"每100", "以100", "100"}:
            continue
        units = [other for other in tokens if other["word"] in {"公克", "克", "g"}
                 and same_row(token, other) and 0 < other["x"] - token["x"] < .11]
        if units:
            unit = min(units, key=lambda other: other["x"])
            headers.append(dict(token, x=(token["x"] + unit["x"]) / 2))
    return headers


def gram_position(token, tokens):
    word = token["word"]
    found = GRAM_VALUE.fullmatch(word)
    if found is not None:
        return float(found[1].replace(",", "."))
    if BARE_VALUE.fullmatch(word) and any(
            other["word"] in {"公克", "克", "g"} and same_row(token, other)
            and 0 < other["x"] - token["x"] < .09 for other in tokens):
        return float(word.replace(",", "."))
    return None


def chinese_nutrition(tokens):
    normalized = [dict(t, word=tidy(t["text"])) for t in tokens or () if t["height"] > 0]
    headers = mass_headers(normalized)
    labels = {key: [t for t in normalized if t["word"] in words] for key, words in ROWS.items()}
    values = [(token, candidate) for token in normalized
              if (candidate := gram_position(token, normalized)) is not None]
    evidence = {}
    for header in headers:
        # A recognised table needs independent nutrient rows beneath the header.
        if sum(any(label["y"] < header["y"] and label["x"] < header["x"]
                   for label in labels[key]) for key in ("energy", "protein", "carbs", "sodium",
                                                         "saturated_fat", "trans_fat")) < 3:
            continue
        competitors = [t for t in normalized if SERVING.fullmatch(t["word"]) and same_row(t, header)
                       and abs(t["x"] - header["x"]) > .045]
        for key in ("sugars", "fat"):
            for label in labels[key]:
                if not 0 < header["y"] - label["y"] < .85 or not label["x"] < header["x"]:
                    continue
                matches = set()
                for token, value in values:
                    x = token["x"]
                    if not (0 <= value <= 100 and x > label["x"]
                            and same_row(token, label) and abs(x - header["x"]) < .135):
                        continue
                    if any(abs(x - col["x"]) <= abs(x - header["x"]) + .018 for col in competitors):
                        continue
                    if any(other["word"] in COMPARATOR and same_row(other, token) and
                           0 < token["x"] - other["x"] < .07 for other in normalized):
                        continue
                    matches.add(value)
                if len(matches) == 1:
                    evidence.setdefault(key, set()).update(matches)
    return {key: next(iter(options)) for key, options in evidence.items() if len(options) == 1}
