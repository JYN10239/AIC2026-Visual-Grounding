"""Score complete predictions against local labelled records."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'off_fullscene'))
from core import read_records, valid_box, validate_predictions
from aic_common import compute_metrics


def score(labels, predictions):
    if not labels or any(not valid_box(r.get('bbox')) for r in labels.values()):
        raise ValueError('Every reference needs a normalized bbox')
    validate_predictions(labels, predictions)
    return compute_metrics(predictions, labels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels')
    parser.add_argument('predictions')
    args = parser.parse_args()
    print(json.dumps(score(read_records(args.labels), read_records(args.predictions)), indent=2))
