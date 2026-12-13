"""Validate a full prediction file against official queries and export a ZIP."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Reuse the strict metadata, finite bbox and ZIP helpers shipped in this package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "off_fullscene"))
from core import read_records, write_submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    targets = [args.output_dir / name for name in ("submission.json", "submission.zip")]
    if any(target.resolve() == source.resolve() for target in targets
           for source in (args.queries, args.predictions)):
        parser.error("export cannot overwrite an input; use a separate output directory")
    queries = read_records(args.queries, unlabelled=True)
    predictions = read_records(args.predictions)
    print(write_submission(queries, predictions, args.output_dir))


if __name__ == "__main__":
    main()
