"""CPU-only geometry, strict final answers and query-agnostic risk ranking."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Sequence


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_box(box: Any) -> bool:
    return (isinstance(box, list) and len(box) == 4
            and all(isinstance(v, (float, int)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def area(box: Sequence[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max(1e-15, area(a) + area(b) - inter)


def parse_bbox_response(response: str, thinking: bool = False) -> list[float]:
    """The unchanged V14 prompt specifies a 0..1000 grid, NOT 0..1."""
    text = response.strip()
    if thinking or "<think>" in text or "</think>" in text:
        if "</think>" not in text:
            raise ValueError("unfinished_thinking")
        text = text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        raise ValueError("unfinished_thinking")
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1)
    value = json.loads(text)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict) or "bbox_2d" not in value or set(value) - {"bbox_2d", "label"}:
        raise ValueError("expected_single_final_bbox_json")
    raw = value["bbox_2d"]
    if (not isinstance(raw, list) or len(raw) != 4
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) or not 0 <= x <= 1000 for x in raw)):
        raise ValueError("invalid_grid_coordinates")
    box = [float(x) / 1000. for x in raw]
    if not valid_box(box):
        raise ValueError("degenerate_bbox")
    return box


def validate_prediction(key: str, pred: Any, record: dict) -> None:
    if not isinstance(pred, dict) or not valid_box(pred.get("bbox")):
        raise ValueError(f"{key}: baseline/alternate must contain a finite normalized bbox")
    for field in ("query", "visible", "infrared", "depth"):
        if field in record and pred.get(field) != record[field]:
            raise ValueError(f"{key}: {field} differs between input and prediction")


def load_inputs(input_path: Path, baseline_path: Path, alternates: list[Path]):
    records, baseline = read_json(input_path), read_json(baseline_path)
    if not isinstance(records, dict) or not records:
        raise ValueError("input must be a nonempty ID -> query object")
    if not isinstance(baseline, dict) or set(baseline) != set(records):
        raise ValueError("baseline IDs must exactly match input; do not mix the old 9551-query V5 dataset")
    for key, record in records.items():
        if not isinstance(record, dict) or "bbox" in record or "bbox_2d" in record:
            raise ValueError(f"{key}: use unlabelled queries.json, not labels or predictions")
        if not all(isinstance(record.get(f), str) and record[f].strip() for f in ("query", "visible")):
            raise ValueError(f"{key}: invalid query/visible")
        validate_prediction(key, baseline[key], record)
    others = []
    for path in alternates:
        data = read_json(path)
        if not isinstance(data, dict) or set(data) - set(records):
            raise ValueError(f"{path}: alternate contains IDs from a different dataset")
        for key, pred in data.items():
            validate_prediction(key, pred, records[key])
        others.append(data)
    return records, baseline, others


def inspect_images(records: dict, input_path: Path, data_root: Path):
    from PIL import Image
    images = {}
    for visible in sorted({r["visible"] for r in records.values()}):
        raw = Path(visible)
        choices = [raw] if raw.is_absolute() else [root / raw for root in (data_root, input_path.parent, input_path.parent.parent)]
        path = next((p.resolve() for p in choices if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(visible)
        with Image.open(path) as image:
            width, height = image.size
        stat = path.stat()
        images[visible] = {"path": str(path), "width": width, "height": height,
                           "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return images


def audit_risks(path: Path | None, baseline: dict) -> tuple[set[str], dict]:
    """Audit is a routing hint only: never overwrite the chosen baseline from it."""
    bad, matched = set(), 0
    if path is None:
        return bad, {"matched": 0, "risky": 0}
    latest = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict) and row.get("id") in baseline:
                    latest[row["id"]] = row
    for key, row in latest.items():
        if row.get("route") != "full_only" or row.get("final_bbox") != baseline[key]["bbox"]:
            continue
        matched += 1
        attempts = row.get("full_reasoning", {}).get("attempts", [])
        if not attempts:
            continue
        last = attempts[-1]
        try:
            box = parse_bbox_response(last["response"], thinking=last.get("level") != "off")
            if iou(box, baseline[key]["bbox"]) < .999999:
                bad.add(key)
        except (ValueError, KeyError, TypeError):
            bad.add(key)
    return bad, {"matched": matched, "risky": len(bad)}


def percentile(values: list[float], value: float) -> float:
    if values[0] == values[-1]:
        return 0.
    return (bisect_left(values, value) + bisect_right(values, value) - 1) / (2 * max(1, len(values) - 1))


def rank_records(records: dict, baseline: dict, alternates: list[dict], images: dict,
                 audit_bad: set[str], baseline_tokens: int = 1024,
                 small_pixels: float = 16., edge_pixels: float = 2.,
                 disagreement_threshold: float = .3) -> list[dict]:
    rows = []
    for key, record in records.items():
        box = baseline[key]["bbox"]
        image = images[record["visible"]]
        w, h = image["width"], image["height"]
        shrink = min(1., math.sqrt(baseline_tokens * 32**2 / (w * h)))
        short_px = min((box[2] - box[0]) * w, (box[3] - box[1]) * h) * shrink
        border_px = min(box[0] * w, box[1] * h, (1 - box[2]) * w, (1 - box[3]) * h) * shrink
        candidates = [box] + [d[key]["bbox"] for d in alternates if key in d]
        dispersion = max((1 - iou(a, b) for n, a in enumerate(candidates) for b in candidates[n + 1:]), default=0.)
        reasons = []
        if key in audit_bad:
            reasons.append("audit_parse_risk")
        if dispersion >= disagreement_threshold:
            reasons.append("cached_predictions_disagree")
        if short_px <= small_pixels:
            reasons.append("small_projected_target")
        if border_px <= edge_pixels:
            reasons.append("target_at_image_boundary")
        rows.append({"id": key, "audit_risk": key in audit_bad,
                     "eligible": bool(reasons), "risk_reasons": reasons,
                     "disagreement": dispersion, "smallness": 1 / max(.01, short_px),
                     "edge_risk": 1 / (1 + border_px), "projected_short_side_px": short_px})
    signals = ("disagreement", "smallness", "edge_risk")
    distributions = {s: sorted(row[s] for row in rows) for s in signals}
    for row in rows:
        ranks = [percentile(distributions[s], row[s]) for s in signals]
        row["risk_rank"] = max(ranks)
        row["risk_tiebreak"] = sum(ranks)
    return sorted(rows, key=lambda r: (-r["audit_risk"], -r["risk_rank"], -r["risk_tiebreak"], r["id"]))


def select_confirmed(primary: list[float], confirmation: list[float], threshold: float) -> list[float] | None:
    """No overlap with the old baseline is required."""
    if not valid_box(primary) or not valid_box(confirmation):
        return None
    return list(primary) if iou(primary, confirmation) >= threshold else None
