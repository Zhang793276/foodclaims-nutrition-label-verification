"""Entry points for saved-result replay and fresh inference."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.evaluate_nutrition_cross_source import summarize
from scripts.evaluate_nutrisight_row_column import METHODS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/experiments.json").read_text())
OUT = "results/rerun"


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"scripts.{module}", *args], cwd=ROOT, check=True)


def replay():
    paths = CONFIG["cohorts"]
    run("compare_nutrisight_public_test", "--qwen", paths["official_prediction_files"][0],
        "--nutrisight", paths["official_prediction_files"][1], "--basis-screen", paths["basis_screen"],
        "--output", f"{OUT}/official_baselines.json")
    run("summarize_nutrisight_row_column",
        "--official", "results/nutrisight_rowcol_official.json",
        "--replication", "results/nutrisight_rowcol_replication.json",
        "--visual-audit", paths["replication_visual_audit"],
        "--output", f"{OUT}/row_column.json")
    combined = json.loads((ROOT / OUT / "row_column.json").read_text())
    retail = json.loads((ROOT / "results/nutrition_cross_source_retail_results.json").read_text())
    metrics, _ = summarize(retail["rows"])
    with (ROOT / OUT / "paper_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cohort", "method", "scorable", "returned", "correct", "unsupported_mass_outputs"])
        for cohort in ("official_mass_screen", "replication_database_reference"):
            for method in METHODS:
                values = combined[cohort]["methods"][method].values()
                counts = [sum(item[key][field] for item in values) for key, field in (
                    ("coverage", "total"), ("coverage", "successes"), ("within_0_5g_all", "successes")
                )]
                writer.writerow([cohort, method, *counts,
                    combined["official_volume_only"]["mass_predictions"][method]
                    if cohort == "official_mass_screen" else ""])
        for method in METHODS:
            m = metrics[method]
            writer.writerow(["chinese_retail", method, m["core"], m["readings"], m["accurate_readings"],
                             m["unsupported_mass_readings"]])
    print(f"Created {OUT}/paper_table.csv from the stored prediction rows.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", choices=("replay", "official-qwen", "official-nutrisight",
                                            "official-row-column", "replication", "retail"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    p = CONFIG["cohorts"]
    test = CONFIG["official_dataset"]["test_parquet"]
    if args.experiment == "replay":
        replay()
    elif args.experiment in ("official-qwen", "official-nutrisight"):
        model = args.experiment.removeprefix("official-")
        run("evaluate_nutrisight_public_test", model, "--checkpoint", CONFIG["models"][model]["path"],
            "--parquet", test, "--inventory", p["official_inventory"],
            "--output", f"{OUT}/{model}.json", "--device", args.device)
    elif args.experiment == "official-row-column":
        run("evaluate_nutrisight_row_column", "official", "--parquet", test, "--qwen",
            p["official_prediction_files"][0], "--basis-screen", p["basis_screen"],
            "--output", f"{OUT}/official_row_column.json")
    elif args.experiment == "replication":
        run("evaluate_nutrisight_row_column", "replication", "--manifest", p["replication"],
            "--checkpoint", CONFIG["models"]["qwen"]["path"], "--output", f"{OUT}/replication.json")
    else:
        with TemporaryDirectory(prefix="retail-freeze-", dir=ROOT / OUT) as directory:
            manifest = str(Path(directory) / "retail_manifest.jsonl")
            run("evaluate_nutrition_cross_source", "freeze", "--pairs", p["retail"],
                "--ocr", "data/retail_zh_regression_v2_ocr.jsonl", "--manifest", manifest)
            run("evaluate_nutrition_cross_source", "run", "--manifest", manifest,
                "--checkpoint", CONFIG["models"]["qwen"]["path"], "--output", f"{OUT}/retail.json")


if __name__ == "__main__":
    main()
