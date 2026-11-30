"""Summarize the paired gate trade-off on both cohorts and the visual audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from foodclaims import read_jsonl, write_json
from scripts.compare_nutrisight_public_test import index
from scripts.evaluate_nutrisight_row_column import METHODS, summarize
from scripts.evaluate_nutrisight_public_test import NUTRIENTS


def changes(rows):
    outcome = {}
    for nutrient in NUTRIENTS:
        gold_key = f"{nutrient.upper()}_100G"
        outcome[nutrient] = {}
        for method in METHODS[1:]:
            counts = Counter()
            for row in rows:
                gold = row["values_g"][gold_key]
                before = row["predictions"]["qwen"]["values"][nutrient]
                after = row["predictions"][method]["values"][nutrient]
                if gold is None or before is None:
                    continue
                correct = abs(before-gold) <= .5
                counts["direct_correct" if correct else "direct_incorrect"] += 1
                if after is None:
                    counts["correct_filtered" if correct else "incorrect_filtered"] += 1
            outcome[nutrient][method] = dict(counts)
    return outcome


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("official", "replication", "visual-audit", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    opts = cli.parse_args()
    official, replication = (json.loads(path.read_text()) for path in (opts.official, opts.replication))
    if official["gate_code_sha256"] != replication["gate_code_sha256"]:
        raise ValueError("The two runs used different gate implementations.")
    if {r["barcode"] for r in official["rows"]} & {r["barcode"] for r in replication["rows"]}:
        raise ValueError("Cohorts contain repeated barcodes.")
    official_mass = [r for r in official["rows"] if r["basis_screen"] == "mass_signal_only"]
    ids = index(replication["rows"])
    audited = []
    agreement = Counter()
    for sample in read_jsonl(opts.visual_audit):
        row = ids[sample["barcode"], sample["image_id"]]
        if row["image_sha256"] != sample["image_sha256"]:
            raise ValueError("Visual annotation image checksum mismatch.")
        for field in ("SUGARS_100G", "FAT_100G"):
            visual = sample["values_g"][field]
            structured = row["values_g"][field]
            if visual is not None:
                agreement["exact_visual_references"] += 1
                if structured is None:
                    agreement["missing_in_database"] += 1
                else:
                    agreement["paired_database_and_visual_values"] += 1
                    agreement["pairs_within_0_5g"] += abs(visual-structured) <= .5
        audited.append(dict(row, values_g=sample["values_g"]))
    result = {
        "gate_code_sha256": official["gate_code_sha256"],
        "replication_manifest_sha256": replication["manifest_sha256"],
        "visual_audit_sha256": hashlib.sha256(opts.visual_audit.read_bytes()).hexdigest(),
        "official_mass_screen": {**summarize(official_mass), "changes_vs_direct": changes(official_mass)},
        "official_volume_only": {"images": official["volume_only_images"],
                                 "mass_predictions": official["mass_predictions_on_volume_only"]},
        "replication_database_reference": {**summarize(replication["rows"]),
                                            "changes_vs_direct": changes(replication["rows"])},
        "replication_single_visual_audit": {**summarize(audited), "changes_vs_direct": changes(audited),
                                            "database_agreement": dict(agreement)},
    }
    write_json(opts.output, result)


if __name__ == "__main__":
    main()
