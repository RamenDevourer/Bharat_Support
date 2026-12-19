"""Use identical task instructions for training and the separate pilot evaluation."""
import csv
from pathlib import Path
from audit import read_rows

ROOT = Path(__file__).parent
INSTRUCTION = (
    "Classify the main request. Reply with exactly one lowercase label: "
    "billing (payments, invoices or pending refunds), delivery (shipping or missing parcels), "
    "return (returns, exchanges, wrong or damaged items), account (profile or login), "
    "or clarify (insufficient detail or no single primary request). Customer message: "
)


def export(source, target, training):
    rows = read_rows(ROOT / source)
    with (ROOT / target).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["prompt", "completion"] if training else ["id", "prompt"])
        for row in rows:
            if training:
                writer.writerow([INSTRUCTION + row["prompt"], row["completion"]])
            else:
                writer.writerow([row["id"], INSTRUCTION + row["message"]])


if __name__ == "__main__":
    export("BharatSupport-reviewed.csv", "BharatSupport-train.csv", True)
    export("pilot-test.csv", "pilot-prompts.csv", False)
