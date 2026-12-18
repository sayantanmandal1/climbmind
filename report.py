import argparse
import csv
import json
from pathlib import Path


def load_run(directory):
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    with (directory / "progress.csv").open(newline="", encoding="utf-8") as file:
        progress = [
            {"episode": int(r["episode"]), "distance": float(r["validation_median_m"])}
            for r in csv.DictReader(file)
        ]
    return report, progress


def main():
    parser = argparse.ArgumentParser(description="Build a standalone HTML training report.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report, progress = load_run(args.directory)
    data = json.dumps({"report": report, "progress": progress}, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    output = args.directory / "dashboard.html"
    output.write_text(template.replace("__REPORT_DATA__", data), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
