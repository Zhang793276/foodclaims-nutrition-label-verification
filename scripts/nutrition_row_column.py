"""Conservative, deterministic confirmation of OCR nutrition-row and column geometry."""
from layout_extract import candidates


def row_column_reading(tokens, nutrient):
    """Return a value only when all geometrically admissible readings agree."""
    qualified = []
    for item in candidates(tokens, nutrient):
        value, label, header = (item[key] for key in ("value_token", "label_token", "header_token"))
        row_distance = abs(value["y"] - label["y"])
        column_distance = abs(value["x"] - header["x"])
        row_tolerance = max(.012, .55 * max(value["height"], label["height"]))
        if (not item["features"][3] or item["features"][4]
                or row_distance > row_tolerance or column_distance > .075):
            continue
        qualified.append(item)
    values = {item["value"] for item in qualified}
    if len(values) != 1:
        return None
    best = min(qualified, key=lambda item: (
        abs(item["value_token"]["x"] - item["header_token"]["x"]),
        abs(item["value_token"]["y"] - item["label_token"]["y"]),
    ))
    return {key: best[key] for key in ("value", "value_token", "label_token", "header_token")}


def official_tokens(words, boxes):
    return [
        {"text": text.strip(), "x": (left + right) / 2000, "y": 1 - (top + bottom) / 2000,
         "width": (right - left) / 1000, "height": (bottom - top) / 1000}
        for text, (left, top, right, bottom) in zip(words, boxes, strict=True) if text.strip()
    ]


def confirm_readings(values, tokens, nutrients):
    evidence = {n: row_column_reading(tokens, n) for n in nutrients}
    confirmed = {
        n: values[n] if values[n] is not None and evidence[n] is not None
        and abs(values[n] - evidence[n]["value"]) <= .5 else None
        for n in nutrients
    }
    return {"values": confirmed, "row_column_evidence": evidence}
