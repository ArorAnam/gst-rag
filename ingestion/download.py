"""Download GST dataset CSVs from Hugging Face into data/raw/.

Dataset: TechAZsure/gst-rates-india-2026 (CC-BY-4.0)
Files: rate_table.csv, test.csv, test_messy.csv
Prints the data-row count (excluding header) of each file.
"""

import csv
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "TechAZsure/gst-rates-india-2026"
FILES = ["rate_table.csv", "test.csv", "test_messy.csv"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def count_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=RAW_DIR,
        )
        path = Path(downloaded)
        print(f"{filename}: {count_rows(path)} rows")


if __name__ == "__main__":
    main()
