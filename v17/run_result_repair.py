"""V17 reviews all automatically eligible queries, without time or call caps."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import time
import uuid

from result_repair import (atomic_json, audit_risks, inspect_images, iou, load_inputs,
                           parse_bbox_response, rank_records, read_json, select_confirmed,
                           sha256_file)

ROOT = Path(__file__).resolve().parent
SCHEMA = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--alternate", type=Path, action="append", default=[])
    p.add_argument("--baseline-audit", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("plan", "run"), default="plan")
    p.add_argument("--model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--backend-dir", type=Path, default=ROOT.parent / "v14")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--image-tokens", type=int, default=2048)
    p.add_argument("--confirm-image-tokens", type=int, default=1536)
    p.add_argument("--baseline-image-tokens", type=int, default=1024)
    p.add_argument("--min-image-tokens", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--reasoning-mode", choices=("off", "low", "medium", "xhigh"), default="low")
    p.add_argument("--confirm-iou", type=float, default=.7)
    p.add_argument("--apply-confirmed", action="store_true",
                   help="Opt in to unvalidated replacement; default saves candidates separately")
    p.add_argument("--risk-small-pixels", type=float, default=16.)
    p.add_argument("--risk-edge-pixels", type=float, default=2.)
    p.add_argument("--risk-disagreement", type=float, default=.3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-all", action="store_true",
                   help="review every record in the input, including records outside geometry risk gates")
    p.add_argument("--confirm-identical", action="store_true",
                   help="run the confirmation pass even when the primary bbox equals the baseline")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        p.error("batch-size and max-new-tokens must be positive")
    if not 0 < args.confirm_iou <= 1:
        p.error("confirm-iou must be in (0,1]")
    if any(not math.isfinite(x) or x < 0 for x in (args.risk_small_pixels, args.risk_edge_pixels)):
        p.error("risk pixel thresholds must be finite and nonnegative")
    if not 0 < args.risk_disagreement <= 1:
        p.error("risk-disagreement must be in (0,1]")
    if not 1 <= args.min_image_tokens <= args.confirm_image_tokens < args.image_tokens:
        p.error("require 1 <= min-image-tokens <= confirm-image-tokens < image-tokens")
    if args.baseline_image_tokens < 1:
        p.error("baseline-image-tokens must be positive")
    if args.mode == "run" and (args.model is None or args.adapter is None):
        p.error("run requires existing --model and --adapter")
    return args


@contextmanager
def run_lock(directory: Path):
    """OS lock is released on crash; no stale PID lock to remove manually."""
    stream = (directory / "run.lock").open("a+b")
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        stream.close()


def artifact_identity(path: Path, full: bool = False):
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = {}
    for item in sorted(path.rglob("*")):
        if not item.is_file() or item.suffix not in (".json", ".safetensors", ".bin", ".model", ".jinja", ".txt"):
            continue
        stat = item.stat()
        identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if full or item.suffix not in (".safetensors", ".bin"):
            identity["sha256"] = sha256_file(item)
        files[str(item.relative_to(path))] = identity
    if not files:
        raise ValueError(f"empty model/adapter directory: {path}")
    return {"path": str(path.resolve()), "files": files,
            "weight_identity": "sha256" if full else "size_and_mtime_only"}


def manifest_for(args, images):
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ("resume", "output_dir", "alternate")}
    settings["alternate"] = [str(p.resolve()) for p in args.alternate]
    files = [args.input, args.baseline, *args.alternate]
    if args.baseline_audit:
        files.append(args.baseline_audit)
    sources = [ROOT / "result_repair.py", ROOT / "run_result_repair.py", ROOT / "summarize_changes.py"]
    sources += [args.backend_dir / name for name in ("infer_qwen38_27b.py", "aic_common.py", "v5_geometry.py")]
    identity = {"schema": SCHEMA, "settings": settings,
                "inputs": {str(p.resolve()): sha256_file(p) for p in files},
                "code": {str(p.resolve()): sha256_file(p) for p in sources},
                "images": images, "image_identity": "size_and_mtime_only"}
    if args.mode == "run":
        identity["model"] = artifact_identity(args.model)
        identity["adapter"] = artifact_identity(args.adapter, full=True)
    return identity


def build_backend(args):
    sys.path.insert(0, str(args.backend_dir.resolve()))
    spec = importlib.util.spec_from_file_location("v17_existing_v14", args.backend_dir / "infer_qwen38_27b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = argparse.Namespace(model=args.model, adapter=args.adapter,
        min_image_tokens=args.min_image_tokens, max_image_tokens=args.image_tokens,
        refine_image_tokens=args.confirm_image_tokens, batch_size=args.batch_size,
        low_max_new_tokens=args.max_new_tokens, medium_max_new_tokens=args.max_new_tokens,
        xhigh_max_new_tokens=args.max_new_tokens, reasoning_mode=args.reasoning_mode)
    backend = module.Backend(settings)
    from jinja2 import Environment, meta
    template = backend.processor.chat_template
    if isinstance(template, dict):
        template = template.get("default")
    variables = meta.find_undeclared_variables(Environment().parse(template)) if isinstance(template, str) else set()
    if "enable_thinking" not in variables:
        raise RuntimeError("processor template does not expose enable_thinking; cannot enforce the requested thinking mode")
    return backend


class ImageCache:
    def __init__(self, images, capacity=4):
        self.images, self.capacity, self.cache = images, capacity, OrderedDict()

    def get(self, visible):
        from PIL import Image
        if visible not in self.cache:
            with Image.open(self.images[visible]["path"]) as source:
                self.cache[visible] = source.convert("RGB").copy()
            while len(self.cache) > self.capacity:
                _, old = self.cache.popitem(last=False)
                old.close()
        self.cache.move_to_end(visible)
        return self.cache[visible].copy()

    def close(self):
        for image in self.cache.values():
            image.close()


class Runner:
    def __init__(self, args, records, baseline, ranking, images, state, backend_factory=build_backend):
        self.args, self.records, self.baseline = args, records, baseline
        self.ranking, self.images, self.state = ranking, images, state
        self.backend_factory = backend_factory
        self.backend = None
        self.clock = None
        self.cache = ImageCache(images)
        self.reason = "not_started"

    def checkpoint(self):
        if self.clock is not None:
            now = time.monotonic()
            self.state["wall_used_seconds"] += now - self.clock
            self.clock = now
            self.state["active_since_epoch"] = time.time()
        atomic_json(self.args.output_dir / "state.json", self.state)

    def start_clock(self):
        self.clock = time.monotonic()
        self.state["active_since_epoch"] = time.time()
        self.checkpoint()

    def materialize(self):
        candidates = dict(self.baseline)
        for key, result in self.state["results"].items():
            if result.get("accepted"):
                candidates[key] = {**self.baseline[key], "bbox": result["bbox"]}
        atomic_json(self.args.output_dir / "candidate_predictions.json", candidates)
        predictions = candidates if self.args.apply_confirmed else self.baseline
        atomic_json(self.args.output_dir / "predictions.json", predictions)
        return sum(predictions[k]["bbox"] != self.baseline[k]["bbox"] for k in predictions)

    def candidate_changes(self):
        return sum(result.get("accepted", False) and result["bbox"] != self.baseline[key]["bbox"]
                   for key, result in self.state["results"].items())

    def event(self, value):
        with (self.args.output_dir / "audit.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

    def recover_interrupted(self):
        active = self.state.get("active_since_epoch")
        if active is not None:
            # The actual crash time is unknown; do not report downtime as runtime.
            self.state["unknown_interruption_gap_seconds"] += max(0., time.time() - active)
            self.state["active_since_epoch"] = None
        pending = self.state.get("inflight")
        if pending:
            for key in pending["ids"]:
                self.state["results"][key] = {"accepted": False, "reason": "interrupted_call_kept_baseline"}
                self.state["primary"].pop(key, None)
            self.event({"event": "interrupted_reservation", **pending})
            self.state["inflight"] = None
        self.checkpoint()

    def generate(self, ids, phase):
        args = self.args
        ids = sorted(ids, key=lambda key: (self.records[key]["visible"], key))
        assert len(ids) > 0
        token_budget = args.image_tokens if phase == "primary" else args.confirm_image_tokens
        reservation = {"batch_id": uuid.uuid4().hex, "phase": phase, "ids": ids,
                       "image_tokens": token_budget, "calls": len(ids)}
        self.state["calls_used"] += len(ids)
        self.state["inflight"] = reservation
        self.checkpoint()  # Record attempted calls before GPU work for crash auditing.
        self.event({"event": "reserved", **reservation})
        pictures = []
        started = time.monotonic()
        try:
            for key in ids:
                pictures.append(self.cache.get(self.records[key]["visible"]))
            responses, timing = self.backend.predict_batch(pictures, [self.records[k]["query"] for k in ids],
                                                           args.reasoning_mode, token_budget)
            if len(responses) != len(ids):
                raise ValueError("backend response count differs from batch size")
            for key, response in zip(ids, responses):
                detail = {"id": key, "phase": phase, "response": response,
                          "image_tokens": token_budget, "model_info": timing,
                          "batch_id": reservation["batch_id"]}
                try:
                    box = parse_bbox_response(response, thinking=args.reasoning_mode != "off")
                except (ValueError, TypeError) as exc:
                    detail.update(accepted=False, reason="invalid_final_answer", error=str(exc))
                    self.state["results"][key] = {"accepted": False, "reason": "invalid_final_answer"}
                    self.state["primary"].pop(key, None)
                else:
                    detail["bbox"] = box
                    if phase == "primary":
                        if box == self.baseline[key]["bbox"] and not args.confirm_identical:
                            self.state["results"][key] = {"accepted": False, "reason": "primary_identical_to_baseline"}
                        else:
                            self.state["primary"][key] = detail.copy()
                        detail.update(accepted=False, reason="awaiting_confirmation" if key in self.state["primary"] else "primary_identical_to_baseline")
                    else:
                        primary = self.state["primary"].pop(key)
                        selected = select_confirmed(primary["bbox"], box, args.confirm_iou)
                        accepted = selected is not None
                        reason = "two_full_views_agree" if accepted else "two_full_views_disagree"
                        detail.update(accepted=accepted, applied=accepted and args.apply_confirmed,
                                      reason=reason, agreement_iou=iou(primary["bbox"], box),
                                      primary_bbox=primary["bbox"], baseline_iou=iou(self.baseline[key]["bbox"], primary["bbox"]))
                        self.state["results"][key] = {"accepted": accepted, "reason": reason,
                            "bbox": selected if accepted else self.baseline[key]["bbox"],
                            "primary": primary, "confirmation": detail.copy()}
                self.event(detail)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            for key in ids:
                if oom:
                    # Keep the item pending so the next loop retries it after
                    # the effective batch size has been reduced. During the
                    # confirmation phase the primary evidence remains valid.
                    if phase != "confirmation":
                        self.state["primary"].pop(key, None)
                    self.state["results"].pop(key, None)
                else:
                    self.state["primary"].pop(key, None)
                    self.state["results"][key] = {"accepted": False, "reason": "batch_failed_kept_baseline", "error": str(exc)}
            self.event({"event": "batch_error", **reservation, "error": str(exc), "oom": oom})
            if oom:
                self.state["effective_batch_size"] = max(1, self.state["effective_batch_size"] // 2)
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass
            self.state["consecutive_batch_errors"] += 1
            if self.state["consecutive_batch_errors"] >= 3:
                self.reason = "three_consecutive_batch_failures"
        else:
            self.state["consecutive_batch_errors"] = 0
        finally:
            for picture in pictures:
                picture.close()
        self.state["batch_seconds"].append(time.monotonic() - started)
        self.state["inflight"] = None
        self.checkpoint()
        changed = self.materialize()
        print(json.dumps({"event": "progress", "calls_used": self.state["calls_used"],
            "eligible_queries": sum(r["eligible"] for r in self.ranking),
            "queries_finished": len(self.state["results"]),
            "changed": changed, "candidate_changes": self.candidate_changes(),
            "wall_used_seconds": round(self.state["wall_used_seconds"], 1),
            "batch_size": self.state["effective_batch_size"]}), flush=True)

    def run(self):
        self.recover_interrupted()
        self.materialize()
        if self.args.mode == "plan":
            self.reason = "cpu_plan_only"
            return self.finish()
        if not self.state["primary"] and all(not r["eligible"] or r["id"] in self.state["results"] for r in self.ranking):
            self.reason = "all_risk_queries_finished"
            return self.finish()
        self.start_clock()  # Track elapsed time; never use it to stop scheduling.
        failure = None
        try:
            self.backend = self.backend_factory(self.args)
            self.checkpoint()
            while True:
                if self.state["consecutive_batch_errors"] >= 3:
                    self.reason = "three_consecutive_batch_failures"
                    break
                if self.state["primary"]:
                    ids = list(self.state["primary"])[:self.state["effective_batch_size"]]
                    phase = "confirmation"
                else:
                    available = [r["id"] for r in self.ranking if r["eligible"] and r["id"] not in self.state["results"]]
                    if not available:
                        self.reason = "all_risk_queries_finished"
                        break
                    count = self.state["effective_batch_size"]
                    ids, phase = available[:count], "primary"
                self.generate(ids, phase)
        except (KeyboardInterrupt, SystemExit):
            self.reason = "interrupted"
        except Exception as exc:
            self.reason = "backend_error"
            failure = exc
            self.event({"event": "fatal_error", "error": str(exc)})
        finally:
            self.checkpoint()
            self.clock = None
            self.state["active_since_epoch"] = None
            self.checkpoint()
            self.cache.close()
            self.finish()
        if failure:
            raise failure
        if self.reason == "three_consecutive_batch_failures":
            raise RuntimeError("three consecutive batches failed; see audit.jsonl; complete baseline-preserving output saved")
        if self.reason == "interrupted":
            raise SystemExit(130)

    def finish(self):
        changed = self.materialize()
        from summarize_changes import build_report
        proposals = read_json(self.args.output_dir / "candidate_predictions.json")
        confirmations = [r["confirmation"] for r in self.state["results"].values() if "confirmation" in r]
        change_summary, changes = build_report(self.baseline, proposals, confirmations)
        atomic_json(self.args.output_dir / "candidate_change_summary.json", change_summary)
        atomic_json(self.args.output_dir / "candidate_changes.json", changes)
        summary = {"mode": self.args.mode, "stop_reason": self.reason, "total_queries": len(self.records),
                   "calls_used": self.state["calls_used"], "time_or_call_limit": None,
                   "eligible_queries": sum(r["eligible"] for r in self.ranking),
                   "wall_used_seconds": round(self.state["wall_used_seconds"], 3),
                   "unknown_interruption_gap_seconds": self.state["unknown_interruption_gap_seconds"],
                   "queries_finished": len(self.state["results"]),
                   "unconfirmed_kept_baseline": len(self.state["primary"]), "changed": changed,
                   "candidate_changes": self.candidate_changes(),
                   "output_policy": "apply_confirmed_unvalidated" if self.args.apply_confirmed else "candidates_only",
                   "baseline_kept": len(self.records) - changed, "accuracy_available": False,
                   "output": str((self.args.output_dir / "predictions.json").resolve())}
        atomic_json(self.args.output_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def new_state(args):
    return {"schema": SCHEMA, "calls_used": 0, "wall_used_seconds": 0., "active_since_epoch": None,
            "unknown_interruption_gap_seconds": 0.,
            "inflight": None, "primary": {}, "results": {}, "effective_batch_size": args.batch_size,
            "batch_seconds": [], "consecutive_batch_errors": 0}


def main():
    args = parse_args()
    protected = [args.input, args.baseline, *args.alternate]
    if args.baseline_audit:
        protected.append(args.baseline_audit)
    out = args.output_dir.resolve()
    for source in protected:
        if source.resolve().is_relative_to(out):
            raise ValueError("output directory cannot contain input/baseline/cache files")
    for source in (args.model, args.adapter, args.backend_dir, args.data_root):
        if source and (out.is_relative_to(source.resolve()) or source.resolve().is_relative_to(out)):
            raise ValueError("output directory must be separate from model/adapter/backend/data directories")
    records, baseline, alternates = load_inputs(args.input, args.baseline, args.alternate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output_dir):
        state_path = args.output_dir / "state.json"
        manifest_path = args.output_dir / "manifest.json"
        if not args.resume and any(p.name != "run.lock" for p in args.output_dir.iterdir()):
            raise FileExistsError("run directory is not empty; choose a new RUN_ID or --resume")
        if args.resume and (not state_path.is_file() or not manifest_path.is_file()):
            raise FileNotFoundError("resume requires existing state.json and manifest.json")
        images = inspect_images(records, args.input, args.data_root)
        manifest = manifest_for(args, images)
        if args.resume:
            if read_json(manifest_path) != manifest:
                raise ValueError("resume identity mismatch: inputs/code/settings/model/image metadata changed; do not reuse RUN_ID")
            state = read_json(state_path)
            if state.get("schema") != SCHEMA:
                raise ValueError("old V17 state is incompatible")
        else:
            state = new_state(args)
            atomic_json(manifest_path, manifest)
            atomic_json(state_path, state)
        bad, audit_info = audit_risks(args.baseline_audit, baseline)
        ranking = rank_records(records, baseline, alternates, images, bad, args.baseline_image_tokens,
                               args.risk_small_pixels, args.risk_edge_pixels, args.risk_disagreement)
        if args.force_all:
            for row in ranking:
                row["eligible"] = True
                if "forced_input_selection" not in row["risk_reasons"]:
                    row["risk_reasons"].append("forced_input_selection")
        atomic_json(args.output_dir / "plan.json", {"total_queries": len(records), "unique_images": len(images),
            "eligible_queries": sum(r["eligible"] for r in ranking), "time_or_call_limit": None,
            "audit_routing": audit_info, "alternate_files": len(alternates), "ranking": ranking})
        print(json.dumps({"event": "ready", "mode": args.mode, "queries": len(records), "images": len(images),
            "eligible_queries": sum(r["eligible"] for r in ranking), "time_or_call_limit": None,
            "baseline": str(args.baseline),
            "output_dir": str(args.output_dir)}), flush=True)
        def terminate(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        Runner(args, records, baseline, ranking, images, state).run()


if __name__ == "__main__":
    main()
