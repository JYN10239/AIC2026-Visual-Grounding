"""Full-image inference only, with identity-checked resume and a hard deadline."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from core import (RunLock, atomic_json, code_identity, inspect_images, model_identity,
                  read_json, read_records, sha256_file, validate_predictions, write_submission)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("check", "run"), default="check")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--min-image-tokens", type=int, default=128)
    p.add_argument("--max-image-tokens", type=int, default=1024)
    p.add_argument("--reasoning-mode", choices=("auto", "off", "low", "medium", "xhigh"), default="auto")
    p.add_argument("--low-max-new-tokens", type=int, default=128)
    p.add_argument("--medium-max-new-tokens", type=int, default=256)
    p.add_argument("--xhigh-max-new-tokens", type=int, default=768)
    p.add_argument("--max-hours", type=float, default=16,
                   help="Wall-clock budget in hours; 0 disables the deadline")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.batch_size < 1 or not 1 <= args.min_image_tokens <= args.max_image_tokens:
        p.error("Invalid batch size or image token bounds")
    if not math.isfinite(args.max_hours) or not 0 <= args.max_hours <= 24:
        p.error("max-hours must be in [0,24] (0 means unlimited)")
    if min(args.low_max_new_tokens, args.medium_max_new_tokens, args.xhigh_max_new_tokens) < 1:
        p.error("Generation budgets must be positive")
    return args


def identity(args, records, images):
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in {"mode", "resume", "worker", "output_dir"}}
    return {"schema": 1, "config": config, "input_sha256": sha256_file(args.input),
            "images": images, "model": model_identity(args.model, args.adapter),
            "code": code_identity(Path(__file__).parent), "records": len(records),
            "route": "full_image_only"}


def _write_summary(args, records, status, returncode=None):
    path = args.output_dir / "predictions.json"
    predictions = read_json(path) if path.exists() else {}
    validate_predictions(records, predictions, complete=False)
    complete = set(predictions) == set(records)
    result = {"status": "complete" if complete else status, "expected": len(records),
              "predicted": len(predictions), "missing": len(records) - len(predictions),
              "route": "full_image_only", "v5_enabled": False, "returncode": returncode,
              "accuracy_available": False}
    if complete:
        result["submission"] = write_submission(records, predictions, args.output_dir)
    atomic_json(args.output_dir / "summary.json", result)
    return result


def worker(args):
    # The parent has already validated identity and holds the output lock.
    from model_backend import Backend, LEVELS, level_for_query, run_batch
    records = read_records(args.input, unlabelled=True)
    predictions_path = args.output_dir / "predictions.json"
    predictions = read_json(predictions_path) if predictions_path.exists() else {}
    validate_predictions(records, predictions, complete=False)
    state_path = args.output_dir / "state.json"
    state = read_json(state_path)
    if set(predictions) == set(records):
        return 0
    if state["deadline_epoch"] is not None and time.time() >= state["deadline_epoch"]:
        return 2
    backend = Backend(args)
    grouped = {k: [] for k in LEVELS}
    for key, record in records.items():
        if key not in predictions:
            level = level_for_query(record["query"]) if args.reasoning_mode == "auto" else args.reasoning_mode
            grouped[level].append((key, record))
    errors = 0
    for level in LEVELS:
        for offset in range(0, len(grouped[level]), args.batch_size):
            if state["deadline_epoch"] is not None and time.time() >= state["deadline_epoch"]:
                return 2
            batch = grouped[level][offset:offset + args.batch_size]
            state["batches_started"] += 1
            atomic_json(state_path, state)
            try:
                result, audits = run_batch(backend, batch, args)
                validate_predictions(records, result, complete=False)
            except Exception as exc:
                result, audits = {}, [{"status": "error", "id": key, "error": str(exc)} for key, _ in batch]
            batch_id = state["batches_started"]
            with (args.output_dir / "audit.jsonl").open("a", encoding="utf-8") as stream:
                for row in audits:
                    stream.write(json.dumps({"batch_id": batch_id, **row}, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            predictions.update(result)
            atomic_json(predictions_path, predictions)
            errors += sum(row.get("status") == "error" for row in audits)
            state.update(predicted=len(predictions), updated_epoch=time.time())
            atomic_json(state_path, state)
            print(json.dumps({"event": "progress", "predicted": len(predictions), "total": len(records),
                              "batch_id": batch_id, "errors_this_run": errors}), flush=True)
    return 0 if len(predictions) == len(records) else 2


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        return worker(args)
    for source in (args.model, args.adapter):
        if source is not None and args.output_dir.resolve().is_relative_to(source.resolve()):
            raise ValueError("output-dir must be outside model and adapter directories")
    records = read_records(args.input, unlabelled=True)
    # Capture start before image/model hashing so preflight is within the budget.
    invocation_start = time.time()
    images = inspect_images(records, args.input, args.data_root)
    manifest = identity(args, records, images)
    if args.mode == "check":
        print(json.dumps({"status": "check_passed", "queries": len(records), "images": len(images),
                          "route": "full_image_only", "v5_enabled": False,
                          "gpu_loaded": False, "max_hours": args.max_hours}, ensure_ascii=False))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(args.output_dir):
        manifest_path, state_path = args.output_dir / "manifest.json", args.output_dir / "state.json"
        if args.resume:
            if not manifest_path.exists() or not state_path.exists():
                raise ValueError("Resume needs an existing manifest and state")
            if read_json(manifest_path) != manifest:
                raise ValueError("Run identity changed; use a new output directory")
            state = read_json(state_path)
        else:
            occupied = [p for p in args.output_dir.iterdir() if p.name != ".run.lock"]
            if occupied:
                raise ValueError("Output directory is not empty; use --resume or a new directory")
            state = {"started_epoch": invocation_start,
                     "deadline_epoch": None if args.max_hours == 0 else invocation_start + args.max_hours * 3600,
                     "batches_started": 0, "predicted": 0}
            atomic_json(manifest_path, manifest)
            atomic_json(state_path, state)
            atomic_json(args.output_dir / "predictions.json", {})
        predictions = read_json(args.output_dir / "predictions.json")
        validate_predictions(records, predictions, complete=False)
        if set(predictions) == set(records):
            print(json.dumps(_write_summary(args, records, "complete"), ensure_ascii=False))
            return 0
        remaining = (None if state["deadline_epoch"] is None
                     else state["deadline_epoch"] - time.time())
        if remaining is not None and remaining <= 0:
            print(json.dumps(_write_summary(args, records, "deadline_reached"), ensure_ascii=False))
            return 2
        original = list(sys.argv[1:] if argv is None else argv)
        command = [sys.executable, str(Path(__file__).resolve()), *original, "--worker"]
        process = subprocess.Popen(command)
        status = "incomplete"
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            code, status = 2, "deadline_reached"
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            code, status = 130, "interrupted"
        summary = _write_summary(args, records, status, code)
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if summary["status"] == "complete" else (code or 2)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
