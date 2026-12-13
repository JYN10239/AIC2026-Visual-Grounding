"""Explain saved bbox changes using existing outputs only; never infer correctness."""
import argparse
from collections import Counter
import json
from pathlib import Path

from result_repair import atomic_json, iou, read_json, valid_box


def build_report(baseline, predictions, audit_rows=()):
    if not isinstance(baseline, dict) or not isinstance(predictions, dict) or set(baseline) != set(predictions):
        raise ValueError("baseline and predictions must have identical ID sets")
    evidence = {}
    for row in audit_rows:
        if isinstance(row, dict) and row.get("phase") == "confirmation" and row.get("accepted"):
            evidence[row.get("id")] = row
    changes, bands = [], Counter()
    for key, old_record in baseline.items():
        new_record = predictions[key]
        if not all(valid_box(record.get("bbox")) for record in (old_record, new_record)):
            raise ValueError(f"{key}: invalid bbox")
        if {k:v for k,v in old_record.items() if k != "bbox"} != {k:v for k,v in new_record.items() if k != "bbox"}:
            raise ValueError(f"{key}: non-bbox fields changed")
        old, new = old_record["bbox"], new_record["bbox"]
        if old == new:
            continue
        overlap = iou(old, new)
        band = "iou_ge_0.9" if overlap >= .9 else "iou_0.5_to_0.9" if overlap >= .5 else "iou_0_to_0.5" if overlap > 0 else "no_overlap"
        bands[band] += 1
        row = evidence.get(key)
        matches = bool(row and row.get("primary_bbox") == new)
        changes.append({"id":key, "query":old_record.get("query"), "visible":old_record.get("visible"),
            "old_bbox":old, "new_bbox":new, "old_new_iou":overlap,
            "coordinate_delta":[b-a for a,b in zip(old,new)],
            "max_absolute_coordinate_delta":max(abs(b-a) for a,b in zip(old,new)),
            "geometry_band":band, "matching_confirmation_audit":matches,
            "new_views_iou":row.get("agreement_iou") if matches else None,
            "acceptance_reason":row.get("reason") if matches else None,
            "correctness":"unknown_without_independent_ground_truth"})
    changes.sort(key=lambda x:(x["old_new_iou"],x["id"]))
    summary = {"records":len(baseline), "changed":len(changes), "unchanged":len(baseline)-len(changes),
        "geometry_counts":dict(bands), "matched_confirmation_audits":sum(x["matching_confirmation_audit"] for x in changes),
        "accuracy_available":False,
        "interpretation":"These are coordinate changes, not verified corrections. IoU does not establish object identity or correctness."}
    return summary, changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    rows = []
    ignored = 0
    if args.audit:
        with args.audit.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        ignored += 1  # An actively written final line may be incomplete.
    summary, changes = build_report(read_json(args.baseline), read_json(args.predictions), rows)
    summary["ignored_invalid_audit_lines"] = ignored
    outputs = [args.output_dir / "change_summary.json", args.output_dir / "changes.json"]
    protected = {p.resolve() for p in (args.baseline, args.predictions, args.audit) if p}
    if any(p.resolve() in protected for p in outputs):
        raise ValueError("report cannot overwrite an input")
    atomic_json(outputs[0], summary)
    atomic_json(outputs[1], changes)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
