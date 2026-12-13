"""CPU plan / supervised GPU candidate judging, with full baseline fallback."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import signal
import subprocess
import sys
import time

SHARED = Path(__file__).resolve().parents[1] / "off_fullscene"
sys.path.insert(0, str(SHARED))
from core import (RunLock, atomic_json, code_identity, inspect_images, model_identity,
                  read_json, read_records, sha256_file, validate_predictions, write_submission)
from policy import build_plan, decide

ROOT = Path(__file__).resolve().parent


def log(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True, help="Exact best complete predictions, not off")
    p.add_argument("--alternate", type=Path, action="append", required=True, help="Repeat for auto+V5 and off")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--expected-count", type=int)
    p.add_argument("--limit", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-hours", type=float, default=3,
                   help="Wall-clock budget in hours (0 disables the time limit; default: 3)")
    p.add_argument("--max-generations", type=int, default=1800)
    p.add_argument("--image-tokens", type=int, default=2048)
    p.add_argument("--judge-mode", choices=("low", "medium"), default="low")
    p.add_argument("--judge-tokens", type=int, default=512)
    p.add_argument("--blind-mode", choices=("low", "medium"), default="medium")
    p.add_argument("--blind-tokens", type=int, default=768)
    p.add_argument("--disagreement", type=float, default=.3)
    p.add_argument("--dedup-iou", type=float, default=.9)
    p.add_argument("--blind-iou", type=float, default=.7)
    p.add_argument("--blind-margin", type=float, default=.05)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if not 1 <= len(a.alternate) <= 3:
        p.error("Use 1 to 3 alternates (at most four candidates including baseline)")
    if a.limit < 0:
        p.error("limit must be nonnegative (0 means all eligible disagreements)")
    if min(a.batch_size, a.image_tokens, a.judge_tokens, a.blind_tokens) < 1:
        p.error("budgets and batch size must be positive")
    if a.max_generations < 0:
        p.error("max-generations must be nonnegative (0 means unlimited)")
    if a.expected_count is not None and a.expected_count < 1:
        p.error("expected-count must be positive")
    if not math.isfinite(a.max_hours) or not 0 <= a.max_hours <= 8 or a.image_tokens < 128:
        p.error("require 0 <= max-hours <= 8 (0 means unlimited) and image-tokens >= 128")
    if not all(math.isfinite(v) and 0 < v < 1 for v in (a.disagreement, a.dedup_iou, a.blind_iou, a.blind_margin)):
        p.error("thresholds must be finite and between zero and one")
    if a.mode == "run" and (a.model is None or a.adapter is None):
        p.error("run requires --model and --adapter")
    if a.resume and a.mode != "run":
        p.error("resume only works in run mode")
    return a


def protect_paths(args):
    output = args.output_dir.resolve()
    # A new run lives beside source files, never in the same directory.
    for p in [args.input, args.baseline, *args.alternate]:
        if p.resolve().is_relative_to(output):
            raise ValueError(f"Output directory contains an input file: {p}")
    for p in (args.model, args.adapter, ROOT):
        if p and output.is_relative_to(p.resolve()):
            raise ValueError(f"Output directory must be outside code/model/adapter: {p}")


def load_inputs(args):
    records = read_records(args.input, unlabelled=True)
    if args.expected_count is not None and len(records) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} records, got {len(records)}")
    baseline = read_records(args.baseline)
    validate_predictions(records, baseline)
    alternatives = [read_records(p) for p in args.alternate]
    for other in alternatives:
        validate_predictions(records, other)
    return records, baseline, alternatives


def gpu_available(index):
    result = subprocess.run(["nvidia-smi", "-i", str(index), "--query-compute-apps=pid",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError("nvidia-smi failed: " + result.stderr.strip())
    values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if any(not line.isdecimal() for line in values):
        raise RuntimeError("Cannot interpret GPU process list: " + repr(values))
    if values:
        raise RuntimeError("GPU is busy; existing processes were not stopped. PIDs: " + ",".join(values))


class Deadline(Exception):
    pass


class Worker:
    def __init__(self, config, deadline, target):
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=target, args=(child, config), daemon=True)
        self.deadline = deadline
        self.process.start()
        child.close()

    def receive(self):
        while True:
            poll_seconds = .2
            if self.deadline is not None:
                remaining = self.deadline-time.monotonic()
                if remaining <= 0:
                    raise Deadline()
                poll_seconds = min(poll_seconds, remaining)
            if self.connection.poll(poll_seconds):
                try:
                    return self.connection.recv()
                except EOFError as exc:
                    raise RuntimeError("GPU worker closed its pipe") from exc
            if not self.process.is_alive():
                raise RuntimeError(f"GPU worker exited with {self.process.exitcode}")

    def request(self, request):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise Deadline()
        self.connection.send(request)
        return self.receive()

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(.5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(.5)
        self.connection.close()


def consume(entry, answer, candidates, args):
    phase = entry["stage"]
    entry["attempts"][phase] = answer
    if answer.get("status") != "ok":
        entry.update(done=True, applied=False, reason=phase + "_failed")
    elif phase == "first":
        choice = answer.get("choice")
        if choice is None or choice == 0:
            entry.update(done=True, applied=False, reason="judge_kept_baseline_or_none")
        elif not isinstance(choice, int) or isinstance(choice, bool) or not 0 <= choice < len(candidates):
            entry.update(done=True, applied=False, reason="invalid_choice")
        else:
            entry["stage"] = "reverse"
    elif phase == "reverse":
        if answer.get("choice") != entry["attempts"]["first"]["choice"]:
            entry.update(done=True, applied=False, reason="order_swap_disagrees")
        else:
            entry["stage"] = "blind"
    else:
        result = decide(candidates, entry["attempts"]["first"]["choice"],
                        entry["attempts"]["reverse"]["choice"], answer.get("bbox"), args.blind_iou, args.blind_margin)
        entry.update(result, done=True)


def save(args, records, baseline, state, reason):
    predictions = copy.deepcopy(baseline)
    changes = []
    for key, entry in state["entries"].items():
        if entry.get("applied") and entry.get("done"):
            predictions[key]["bbox"] = entry["bbox"]
            changes.append({"id": key, "old_bbox": baseline[key]["bbox"], "new_bbox": entry["bbox"],
                            "source": entry["candidate_sources"], "reason": entry["reason"],
                            "blind_candidate_iou": entry["blind_candidate_iou"], "blind_baseline_iou": entry["blind_baseline_iou"]})
    validate_predictions(records, predictions)
    complete = sum(v.get("done", False) for v in state["entries"].values())
    summary = {"submission_complete": True, "expected": len(records), "predicted": len(predictions), "missing": 0,
               "selected": len(state["entries"]), "completed_reviews": complete, "pending_reviews": len(state["entries"])-complete,
               "review_complete": complete == len(state["entries"]), "applied": len(changes), "generations_reserved": state["calls"],
               "effective_batch_size": state["effective_batch_size"], "stop_reason": reason,
               "elapsed_wall_seconds": round(time.time()-state["started_at"], 2), "deadline_unix": state["deadline_at"],
               "baseline_sha256": state["manifest"]["inputs"][str(args.baseline.resolve())],
               "accuracy_available": False, "training": False, "human_review_used": False,
               "reasons": dict(Counter(e.get("reason", "pending") for e in state["entries"].values()))}
    if state.get("last_error"):
        summary["last_error"] = state["last_error"]
    # State is the recovery authority. Published files are regenerated from it on resume.
    atomic_json(args.output_dir / "state.json", state)
    summary["artifacts"] = write_submission(records, predictions, args.output_dir)
    summary["submission_json_sha256"] = sha256_file(args.output_dir / "submission.json")
    atomic_json(args.output_dir / "changes.json", changes)
    atomic_json(args.output_dir / "summary.json", summary)
    return summary


def run(args, records, baseline, plan, images, manifest, started, *, worker_target=None, check_gpu=True):
    if worker_target is None:
        from judge_backend import worker_main
        worker_target = worker_main
    selected = plan["selected"]
    by_id = {row["id"]: row for row in selected}
    state_path = args.output_dir / "state.json"
    if args.resume:
        state = read_json(state_path)
        if state.get("manifest") != manifest or list(state["entries"]) != list(by_id):
            raise ValueError("Resume mismatch: source/config/images/model/code changed")
        # An interrupted generation remains charged; only its unfinished stage is retried.
        state["inflight"] = None
    else:
        if state_path.exists():
            raise ValueError("Existing state: use --resume or a new output directory")
        state = {"schema": 1, "manifest": manifest, "started_at": started,
                 "deadline_at": None if args.max_hours == 0 else started + args.max_hours*3600,
                 "calls": 0, "inflight": None,
                 "effective_batch_size": args.batch_size, "pilot_reported": False,
                 "entries": {k: {"stage": "first", "attempts": {}, "done": False, "applied": False} for k in by_id}}
    save(args, records, baseline, state, "starting")
    worker = None
    stop_reason = "all_selected_finished"
    single_ooms = 0
    try:
        if all(e["done"] for e in state["entries"].values()):
            return save(args, records, baseline, state, stop_reason)
        if state["deadline_at"] is not None and time.time() >= state["deadline_at"]:
            raise Deadline()
        if args.max_generations and state["calls"] >= args.max_generations:
            return save(args, records, baseline, state, "generation_budget")
        if check_gpu:
            gpu_available(args.gpu)
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        config = {k: getattr(args, k) for k in ("batch_size", "image_tokens", "judge_mode", "judge_tokens", "blind_mode", "blind_tokens")}
        config.update(model=str(args.model), adapter=str(args.adapter))
        deadline = (None if state["deadline_at"] is None else
                    time.monotonic() + max(0., state["deadline_at"]-time.time()))
        worker = Worker(config, deadline, worker_target)
        ready = worker.receive()
        if ready.get("status") != "ready":
            raise RuntimeError(ready.get("error", "worker_not_ready"))
        ready_at = time.monotonic()
        finished_at_load = sum(e["done"] for e in state["entries"].values())
        pilot_ids = list(by_id)[:32]
        while True:
            remaining = [k for k, e in state["entries"].items() if not e["done"]]
            if not remaining:
                break
            if state["deadline_at"] is not None and time.time() >= state["deadline_at"]:
                raise Deadline()
            budget = (None if args.max_generations == 0
                      else args.max_generations-state["calls"])
            if budget is not None and budget <= 0:
                stop_reason = "generation_budget"
                break
            pilot_remaining = [k for k in pilot_ids if k in remaining]
            pool = pilot_remaining or remaining
            phase = state["entries"][pool[0]]["stage"]
            batch_size = (state["effective_batch_size"] if budget is None
                          else min(state["effective_batch_size"], budget))
            batch = [k for k in pool if state["entries"][k]["stage"] == phase][:batch_size]
            jobs = [{"id": k, "query": records[k]["query"], "candidates": by_id[k]["candidates"],
                     "image_path": images[records[k]["visible"]]["path"]} for k in batch]
            state["calls"] += len(batch)
            state["inflight"] = {"phase": phase, "ids": batch}
            atomic_json(state_path, state)
            response = worker.request({"command": "generate", "phase": phase, "jobs": jobs})
            state["inflight"] = None
            if response.get("status") == "oom":
                state["effective_batch_size"] = max(1, state["effective_batch_size"]//2)
                if len(batch) == 1:
                    state["entries"][batch[0]].update(done=True, applied=False, reason="single_sample_oom")
                    single_ooms += 1
                    if single_ooms >= 3:
                        raise RuntimeError("Three consecutive single-sample OOM failures; stopped with baseline fallback")
                log(event="oom_backoff", phase=phase, attempted=len(batch), next_batch=state["effective_batch_size"])
            elif response.get("status") != "ok":
                raise RuntimeError(response.get("error", "worker_generation_failed"))
            else:
                single_ooms = 0
                answers = response.get("answers", [])
                if len(answers) != len(batch) or [a.get("id") for a in answers] != batch:
                    raise RuntimeError("worker_response_ids_mismatch")
                for key, answer in zip(batch, answers):
                    consume(state["entries"][key], answer, by_id[key]["candidates"], args)
            summary = save(args, records, baseline, state, "running")
            log(event="progress", phase=phase, completed=summary["completed_reviews"], selected=len(selected),
                applied=summary["applied"], generations=state["calls"], elapsed_minutes=round((time.time()-state["started_at"])/60, 1))
            if not state["pilot_reported"] and all(state["entries"][k]["done"] for k in pilot_ids):
                completed = summary["completed_reviews"]-finished_at_load
                rate = completed / max(.01, time.monotonic()-ready_at)
                pilot = {"completed": summary["completed_reviews"], "reviews_per_hour_since_load": round(rate*3600, 2),
                         "estimated_remaining_hours": round(summary["pending_reviews"]/max(rate, 1e-9)/3600, 2),
                         "note": "Timing estimate only. Later candidates may need more calls; no accuracy estimate."}
                state["pilot_reported"] = True
                atomic_json(args.output_dir / "pilot_timing.json", pilot)
                log(event="pilot_timing", **pilot)
    except Deadline:
        stop_reason = "time_budget"
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        stop_reason = "worker_failed"
        state["last_error"] = str(exc)
    finally:
        if worker:
            worker.close()
    return save(args, records, baseline, state, stop_reason)


def execute(args):
    started = time.time()
    protect_paths(args)
    records, baseline, alternatives = load_inputs(args)
    plan = build_plan(records, baseline, alternatives, args.limit, args.disagreement, args.dedup_iou)
    # The judge reads only shortlisted images; each is content-hashed for resume.
    subset = {r["id"]: records[r["id"]] for r in plan["selected"]}
    images = inspect_images(subset, args.input, args.data_root) if subset else {}
    settings = {k: (str(v.resolve()) if isinstance(v, Path) else [str(p.resolve()) for p in v] if isinstance(v, list) else v)
                for k, v in vars(args).items() if k not in {"mode", "resume", "output_dir"}}
    manifest = {"schema": 1, "settings": settings, "images": images,
                "inputs": {str(p.resolve()): sha256_file(p) for p in [args.input, args.baseline, *args.alternate]},
                "code": code_identity(ROOT), "shared": code_identity(SHARED), "weights": model_identity(args.model, args.adapter)}
    with RunLock(args.output_dir):
        if not args.resume and (args.output_dir / "state.json").exists():
            raise ValueError("Existing run directory; use --resume or choose a new output directory")
        if not args.resume and (args.output_dir / "manifest.json").exists():
            raise ValueError("Use a fresh output-dir for run or plan")
        if args.mode == "plan":
            atomic_json(args.output_dir / "plan.json", plan)
            atomic_json(args.output_dir / "manifest.json", manifest)
            result = {"mode": "plan", "total": len(records), "eligible": plan["eligible"], "selected": len(plan["selected"]),
                      "maximum_generations": (None if args.max_generations == 0
                                              else min(3*len(plan["selected"]), args.max_generations)),
                      "accuracy_available": False,
                      "baseline_sha256": manifest["inputs"][str(args.baseline.resolve())]}
            atomic_json(args.output_dir / "summary.json", result)
        else:
            if not args.resume:
                atomic_json(args.output_dir / "plan.json", plan)
                atomic_json(args.output_dir / "manifest.json", manifest)
            # Separate output directories cannot accidentally launch two copies on GPU 0.
            with RunLock(ROOT.parent / (".candidate_compare_gpu_" + str(args.gpu))):
                result = run(args, records, baseline, plan, images, manifest, started)
        log(**result)
        return result


def main(argv=None):
    args = arguments(argv)
    def terminate(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        result = execute(args)
        return 2 if result.get("stop_reason") == "worker_failed" else 130 if result.get("stop_reason") == "interrupted" else 0
    except (ValueError, OSError, RuntimeError) as exc:
        log(event="fatal", error=str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
