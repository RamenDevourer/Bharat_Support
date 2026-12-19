"""Summarize completed predictions without publishing model binaries or raw output."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate import LABELS, TEST, read_rows, score_file


def report(folder):
    meta = json.loads((folder / "run.json").read_text())
    if meta["test_sha256"] != hashlib.sha256(TEST.read_bytes()).hexdigest():
        raise ValueError("Holdout changed since inference")
    rows = read_rows(TEST)
    names = ["base", *meta["adapters"]]
    metrics = {m:score_file(rows, folder / f"{m}.csv") for m in names}
    outputs = {m:{r["id"]:r["prediction"].strip() for r in read_rows(folder / f"{m}.csv")} for m in names}
    lines = ["# Independent evaluation", "",
             "60 synthetic messages • 12 per label • 20 per language group", "",
             "| Model | Correct | Accuracy | Macro F1 | Invalid | English | Hinglish | Hindi |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in metrics.items():
        groups = result["by_language"]
        scores = " | ".join(f"{groups[lang]['accuracy']:.1%}" for lang in ("en","mixed","hi"))
        lines.append(f"| {name} | {round(result['accuracy']*len(rows))}/60 | {result['accuracy']:.1%} | "
                     f"{result['macro_f1']:.3f} | {result['invalid_rate']:.1%} | {scores} |")
    comparisons = [(name, "base") for name in names[1:]]
    if "v1" in names and "v2" in names:
        comparisons.append(("v2", "v1"))
    for name, reference in comparisons:
        change = (metrics[name]["accuracy"] - metrics[reference]["accuracy"]) * 100
        lines.extend(["",f"## {name} compared with {reference}", "",
                      f"Accuracy change of {change:+.1f} percentage points. IDs refer to holdout.csv.", "",
                      "| Group | Corrected errors | New errors |", "|---|---|---|"])
        for lang in ["en", "mixed", "hi"]:
            fixed, lost = [], []
            for r in rows:
                if r["language"] != lang:
                    continue
                i = r["id"]
                old = outputs[reference][i] == r["expected"]
                new = outputs[name][i] == r["expected"]
                if old != new:
                    (fixed if new else lost).append(i)
            lines.append(f"| {lang} | {', '.join(fixed) or '—'} | {', '.join(lost) or '—'} |")
    for name, result in metrics.items():
        lines.extend(["",f"## {name} confusion counts", "",
                      "| Expected | " + " | ".join((*LABELS, "invalid")) + " |",
                      "|---|" + "---:|" * (len(LABELS)+1)])
        for label, counts in result["confusion"].items():
            lines.append(f"| {label} | " + " | ".join(map(str,counts.values())) + " |")
    lines.extend(["", "These are descriptive results on a small synthetic sample. "
                  "The public Qwen checkpoint may differ from the training provider's copy."])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    content = report(folder)
    (folder / "report.md").write_text(content, encoding="utf8")
    print(content.split("##")[0])
