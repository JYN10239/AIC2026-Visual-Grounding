"""Deterministic candidate planning and strict, label-free replacement rules."""
from __future__ import annotations

import hashlib
import json
import random
import re

from core import valid_box

ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)|leftmost|rightmost)\b", re.I)
RELATION = re.compile(r"\b(between|behind|beside|nearest|closest|farthest|furthest|left|right|above|below|under|holding|wearing)\b|\bin front of\b|\bnext to\b", re.I)


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(1e-15, union)


def categories(query):
    return [name for name, regex in (("ordinal", ORDINAL), ("relation", RELATION)) if regex.search(query)] or ["other"]


def build_plan(records, baseline, alternates, limit=600, disagreement=.3, dedup_iou=.9):
    rows = []
    for key, row in records.items():
        candidates = [{"bbox": baseline[key]["bbox"], "sources": ["baseline"]}]
        for index, alternative in enumerate(alternates):
            box = alternative[key]["bbox"]
            same = next((c for c in candidates if iou(c["bbox"], box) >= dedup_iou), None)
            if same is not None:
                same["sources"].append(f"alternate_{index+1}")
            else:
                candidates.append({"bbox": box, "sources": [f"alternate_{index+1}"]})
        dispersion = max((1-iou(candidates[0]["bbox"], c["bbox"]) for c in candidates[1:]), default=0.)
        if len(candidates) < 2 or dispersion < disagreement:
            continue
        tags = categories(row["query"])
        rows.append({"id": key, "candidates": candidates, "disagreement": dispersion, "categories": tags,
                     "priority": dispersion + (.10 if "ordinal" in tags else .05 if "relation" in tags else 0)})
    rows.sort(key=lambda r: (-r["priority"], -r["disagreement"], r["id"]))
    selected = rows if limit == 0 else rows[:limit]
    return {"total": len(records), "eligible": len(rows), "selected": selected,
            "selection": "prediction_disagreement_then_query_semantics; no labels or human decisions",
            "labels_used": False, "dedup_iou": dedup_iou, "disagreement_threshold": disagreement}


def candidate_order(key, count, reverse=False):
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return list(reversed(order)) if reverse else order


def parse_choice(text, order, thinking=True):
    if thinking:
        if "</think>" not in text:
            raise ValueError("unfinished_thinking")
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text or "</think>" in text:
        raise ValueError("unexpected_thinking")
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)[:-3].strip()
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate_choice_field")
            result[k] = v
        return result
    answer = json.loads(text, object_pairs_hook=unique)
    if not isinstance(answer, dict) or set(answer) != {"choice"}:
        raise ValueError("expected_exact_choice_json")
    label = answer["choice"]
    allowed = {chr(65 + i): candidate for i, candidate in enumerate(order)}
    if label == "NONE":
        return None
    if not isinstance(label, str) or label not in allowed:
        raise ValueError("unknown_candidate_label")
    return allowed[label]


def decide(candidates, first, reverse, blind_box, threshold=.7, margin=.05):
    if first is None or first == 0:
        return {"applied": False, "reason": "judge_kept_baseline_or_none"}
    if first != reverse:
        return {"applied": False, "reason": "order_swap_disagrees"}
    if not valid_box(blind_box):
        return {"applied": False, "reason": "blind_localization_invalid"}
    chosen = candidates[first]["bbox"]
    candidate_iou, baseline_iou = iou(chosen, blind_box), iou(candidates[0]["bbox"], blind_box)
    support = {"blind_candidate_iou": candidate_iou, "blind_baseline_iou": baseline_iou}
    if candidate_iou < threshold or candidate_iou < baseline_iou + margin:
        return {"applied": False, "reason": "blind_localization_does_not_support_replacement", **support}
    return {"applied": True, "reason": "order_stable_and_blind_supported", "bbox": chosen,
            "candidate_index": first, "candidate_sources": candidates[first]["sources"], **support}
