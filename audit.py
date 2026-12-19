"""Read-only BharatSupport audit. Run python audit.py dataset.jsonl or dataset.csv."""
import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = ("billing", "delivery", "return", "account", "clarify")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            return list(csv.DictReader(f))
        return [json.loads(line) for line in f if line.strip()]


def audit(rows):
    if not rows or not isinstance(rows[0], dict):
        raise ValueError("Expected one record per row.")
    for prompt, completion in [("enhanced_prompt", "enhanced_completion"),
                               ("prompt", "completion"), ("message", "label")]:
        if {prompt, completion} <= rows[0].keys():
            break
    else:
        raise ValueError(f"Check column names: {list(rows[0])}")
    test = read_rows(Path(__file__).with_name("pilot-test.csv"))
    counts, seen, flagged = Counter(), {}, {}
    for i, row in enumerate(rows, 1):
        q, label = row.get(prompt), row.get(completion)
        issues = []
        if label not in LABELS:
            issues.append("invalid label or extra text")
        else:
            counts[label] += 1
        if not isinstance(q, str) or not q.strip():
            issues.append("missing or non-text prompt")
        else:
            key = normalize(q)
            if key in seen:
                number, previous = seen[key]
                kind = "duplicate" if label == previous else "conflicting label"
                issues.append(f"{kind} with row {number}")
            else:
                seen[key] = (i, label)
            for item in test:
                if normalize(item["message"]) in key:
                    issues.append(f'possible pilot overlap with ID {item["id"]}')
        if issues:
            flagged[i] = issues
    return counts, flagged


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        data = read_rows(Path(sys.argv[1]))
        counts, flagged = audit(data)
    except (OSError, ValueError, csv.Error) as error:
        sys.exit(str(error))
    print(f"{len(data)} rows, {len(flagged)} flagged for review")
    for label in LABELS:
        print(f"{label}: {counts[label]}")
    for i, issues in flagged.items():
        print(f"Row {i}: {', '.join(issues)}")
    print("Manually verify meaning, language diversity and near-duplicates.")
