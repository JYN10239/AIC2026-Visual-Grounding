"""Stop before export when a planned inference/review has not completed."""
import argparse
import json
from pathlib import Path


def check(stage, data):
    if stage == "v17":
        return data.get("stop_reason") == "all_risk_queries_finished" and data.get("queries_finished") == data.get("eligible_queries")
    if stage == "off":
        return data.get("status") == "complete" and data.get("missing") == 0
    if stage == "fusion":
        return data.get("review_complete") is True and data.get("pending_reviews") == 0 and data.get("stop_reason") == "all_selected_finished"
    if stage == "judge":
        return data.get("pending") == 0 and data.get("stop_reason") == "all_selected_finished"
    if stage == "recovery":
        return data.get("pending") == 0 and data.get("applied") == 9 and data.get("stop_reason") == "offline_parser_recovery"
    return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("v17", "off", "fusion", "judge", "recovery"))
    p.add_argument("summary", type=Path)
    a = p.parse_args()
    data = json.loads(a.summary.read_text(encoding="utf-8-sig"))
    if not check(a.stage, data):
        raise SystemExit(f"{a.stage}: incomplete run or unexpected correction count; inspect {a.summary}. No verified final export.")
    print(f"{a.stage}: completed")
