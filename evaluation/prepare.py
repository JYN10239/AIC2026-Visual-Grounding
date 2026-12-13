"""Write queries without labels to a new file. Keep reference labels separate."""
import argparse
import json
from pathlib import Path
from score import read_records, valid_box

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels')
    p.add_argument('output', type=Path)
    a = p.parse_args()
    rows = read_records(a.labels)
    for row in rows.values():
        if not valid_box(row.pop('bbox', None)) or 'bbox_2d' in row:
            raise ValueError('Expected one normalized bbox per row')
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False)
