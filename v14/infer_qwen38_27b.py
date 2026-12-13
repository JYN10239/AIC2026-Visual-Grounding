"""Qwen3.8-VL-27B 4-bit inference with automatic reasoning budgets.

``--reasoning-mode auto`` selects low, medium, or xhigh from the referring
expression and retries at the next budget only when the first answer cannot be
parsed. ``--use-v5-refinement`` enables a freshly implemented copy of the V5
full-image then local-crop route; it never loads the old 8B adapter.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

import torch
from jinja2 import Environment, meta
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from aic_common import (QWEN_SPATIAL_COMPRESSION, SYSTEM_PROMPT, atomic_write_json, build_grounding_prompt, compute_metrics, find_json_file, is_valid_normalized_bbox, load_records, parse_qwen_bbox, resolve_visible_path)
from v5_geometry import blend_boxes, box_area, box_iou, crop_image, expanded_crop, map_box_from_crop


LEVELS = ("off", "low", "medium", "xhigh")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--reasoning-mode", choices=("auto",) + LEVELS, default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--min-image-tokens", type=int, default=128)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--refine-image-tokens", type=int, default=1024)
    parser.add_argument("--low-max-new-tokens", type=int, default=128)
    parser.add_argument("--medium-max-new-tokens", type=int, default=256)
    parser.add_argument("--xhigh-max-new-tokens", type=int, default=512)
    parser.add_argument("--use-v5-refinement", action="store_true")
    parser.add_argument("--refine-scales", type=float, nargs="+", default=[4.5])
    parser.add_argument("--refine-area-threshold", type=float, default=0.02)
    parser.add_argument("--refine-max-side", type=float, default=0.20)
    parser.add_argument("--refine-min-crop-side", type=float, default=0.32)
    parser.add_argument("--refine-max-crop-side", type=float, default=0.85)
    parser.add_argument("--agreement-iou", type=float, default=0.10)
    parser.add_argument("--blend-weight", type=float, default=0.70)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--rerun-first", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.save_every < 1 or args.rerun_first < 0:
        parser.error("batch-size and save-every must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    return args


def level_for_query(query: str) -> str:
    text = query.lower()
    high = ("leftmost", "rightmost", "from left", "from right", "first", "second", "third", "behind", "in front", "between", "nearest", "farthest", "located")
    medium = ("left", "right", "above", "below", "next to", "beside", "near", "under", "over", "multiple", "two ", "three ")
    if any(token in text for token in high) or len(text) > 110:
        return "xhigh"
    if any(token in text for token in medium):
        return "medium"
    return "low"


def higher_level(level: str) -> str | None:
    order = ["off", "low", "medium", "xhigh"]
    try:
        index = order.index(level)
    except ValueError:
        return "low"
    return order[min(index + 1, len(order) - 1)] if index + 1 < len(order) else None


def max_tokens_for(level: str, args: argparse.Namespace) -> int:
    return {"off": args.low_max_new_tokens, "low": args.low_max_new_tokens, "medium": args.medium_max_new_tokens, "xhigh": args.xhigh_max_new_tokens}[level]


def template_kwargs(level: str) -> dict[str, Any]:
    if level == "off":
        return {"enable_thinking": False}
    return {"enable_thinking": True, "reasoning_effort": level}


def apply_template(processor: Any, messages: list[dict[str, Any]], level: str, processor_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
    template = processor.chat_template
    if isinstance(template, dict):
        template = template.get("default")
    template_variables = meta.find_undeclared_variables(Environment().parse(template)) if isinstance(template, str) else set()
    options = {key: value for key, value in template_kwargs(level).items() if key in template_variables}
    if "processor_kwargs" in inspect.signature(processor.apply_chat_template).parameters:
        return processor.apply_chat_template(
            messages, processor_kwargs=processor_kwargs or {}, **options, **kwargs,
        )
    return processor.apply_chat_template(
        messages, **(processor_kwargs or {}), **options, **kwargs,
    )


class Backend:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.processor = AutoProcessor.from_pretrained(args.model, min_pixels=args.min_image_tokens * QWEN_SPATIAL_COMPRESSION**2, max_pixels=max(args.max_image_tokens, args.refine_image_tokens) * QWEN_SPATIAL_COMPRESSION**2, local_files_only=True, trust_remote_code=False)
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForImageTextToText.from_pretrained(args.model, quantization_config=quantization, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa", local_files_only=True, trust_remote_code=False)
        self.model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False, local_files_only=True) if args.adapter else base
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.processor.tokenizer.padding_side = "left"
        template = self.processor.chat_template
        if isinstance(template, dict):
            template = template.get("default")
        template_variables = meta.find_undeclared_variables(Environment().parse(template)) if isinstance(template, str) else set()
        print(json.dumps({
            "event": "inference_template",
            "enable_thinking_supported": "enable_thinking" in template_variables,
            "reasoning_effort_supported": "reasoning_effort" in template_variables,
            "batch_size": args.batch_size,
        }), flush=True)

    def predict_batch(self, images: list[Image.Image], queries: list[str], level: str, image_tokens: int) -> tuple[list[str], dict[str, Any]]:
        messages = [
            [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": build_grounding_prompt(query)},
                ]},
            ]
            for image, query in zip(images, queries)
        ]
        processor_kwargs = {
            "min_pixels": self.args.min_image_tokens * QWEN_SPATIAL_COMPRESSION**2,
            "max_pixels": image_tokens * QWEN_SPATIAL_COMPRESSION**2,
            "padding": True,
        }
        started = time.time()
        inputs = apply_template(
            self.processor, messages, level, processor_kwargs=processor_kwargs,
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        input_width = inputs.input_ids.shape[1]
        prepared_at = time.time()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=max_tokens_for(level, self.args),
                do_sample=False, use_cache=True,
            )
        responses = self.processor.batch_decode(
            generated[:, input_width:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return responses, {
            "level": level, "max_new_tokens": max_tokens_for(level, self.args),
            "batch_size": len(images), "elapsed_seconds": round(time.time() - started, 3),
            "prepare_seconds": round(prepared_at - started, 3),
            "generated_tokens_per_sequence": int(generated.shape[1] - input_width),
        }

    def predict(self, image: Image.Image, query: str, level: str, image_tokens: int) -> tuple[str, dict[str, Any]]:
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": build_grounding_prompt(query)}]}]
        processor_kwargs = {"min_pixels": self.args.min_image_tokens * QWEN_SPATIAL_COMPRESSION**2, "max_pixels": image_tokens * QWEN_SPATIAL_COMPRESSION**2}
        inputs = apply_template(self.processor, messages, level, processor_kwargs=processor_kwargs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.device)
        input_width = inputs.input_ids.shape[1]
        started = time.time()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens_for(level, self.args), do_sample=False, use_cache=True)
        response = self.processor.batch_decode(generated[:, input_width:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return response, {"level": level, "max_new_tokens": max_tokens_for(level, self.args), "elapsed_seconds": round(time.time() - started, 3)}

    def predict_with_auto(self, image: Image.Image, query: str, image_tokens: int, minimum_level: str | None = None) -> tuple[list[float], str, dict[str, Any]]:
        selected = level_for_query(query) if self.args.reasoning_mode == "auto" else self.args.reasoning_mode
        if minimum_level is not None:
            order = ["off", "low", "medium", "xhigh"]
            if order.index(selected) < order.index(minimum_level):
                selected = minimum_level
        attempts: list[dict[str, Any]] = []
        fallback_attempted = False
        current: str | None = selected
        while current is not None:
            response, info = self.predict(image, query, current, image_tokens)
            attempt = {**info, "response": response}
            try:
                box = parse_qwen_bbox(response, thinking=current != "off")
                attempts.append({**attempt, "parsed": True})
                return box, current, {"selected_level": current, "attempts": attempts}
            except Exception as exc:
                attempts.append({**attempt, "parsed": False, "parse_error": str(exc)})
                if self.args.reasoning_mode != "auto":
                    break
                # Local V5 crops can exhaust a reasoning budget before
                # emitting JSON.  Give them one short no-thinking attempt
                # before treating the refinement as unusable.
                if current == "xhigh" and not fallback_attempted:
                    current = "off"
                    fallback_attempted = True
                elif fallback_attempted and current == "off":
                    current = None
                else:
                    current = higher_level(current)
        raise ValueError(json.dumps({"reasoning_attempts": attempts}, ensure_ascii=False))


def should_refine(box: list[float], args: argparse.Namespace) -> bool:
    width, height = box[2] - box[0], box[3] - box[1]
    return box_area(box) <= args.refine_area_threshold or max(width, height) <= args.refine_max_side


def refine_from_full(
    backend: Backend,
    record_id: str,
    record: dict[str, Any],
    full_box: list[float],
    full_level: str,
    full_reasoning: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = resolve_visible_path(record["visible"], args.input, args.data_root)
    with Image.open(path) as source:
        image = source.convert("RGB").copy()
    try:
        final_box = full_box
        audit: dict[str, Any] = {"id": record_id, "route": "full_only", "full_bbox": full_box, "full_reasoning": full_reasoning}
        if args.use_v5_refinement and should_refine(full_box, args):
            candidates = []
            refine_level = higher_level(full_level) or full_level
            for scale in args.refine_scales:
                crop = expanded_crop(full_box, scale, args.refine_min_crop_side, args.refine_max_crop_side)
                local_image = crop_image(image, crop)
                try:
                    local_box, _, local_audit = backend.predict_with_auto(local_image, record["query"], args.refine_image_tokens, minimum_level=refine_level)
                    mapped = map_box_from_crop(local_box, crop)
                    candidates.append({"scale": scale, "mapped_bbox": mapped, "agreement_iou": box_iou(full_box, mapped), "reasoning": local_audit, "crop": crop})
                finally:
                    local_image.close()
            if candidates:
                selected = max(candidates, key=lambda item: item["agreement_iou"])
                audit["refine_candidates"] = candidates
                if selected["agreement_iou"] >= args.agreement_iou:
                    final_box = blend_boxes(full_box, selected["mapped_bbox"], args.blend_weight)
                    audit.update({"route": "full_then_zoom_blended", "selected_scale": selected["scale"], "selected_agreement_iou": selected["agreement_iou"]})
                else:
                    audit.update({"route": "zoom_rejected_by_disagreement", "selected_agreement_iou": selected["agreement_iou"]})
        return {**record, "bbox": final_box}, {**audit, "final_bbox": final_box}
    finally:
        image.close()


def run_one(backend: Backend, record_id: str, record: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the single-item path used by direct callers and compatibility checks."""
    path = resolve_visible_path(record["visible"], args.input, args.data_root)
    with Image.open(path) as source:
        image = source.convert("RGB").copy()
    try:
        full_box, full_level, full_reasoning = backend.predict_with_auto(image, record["query"], args.max_image_tokens)
    finally:
        image.close()
    return refine_from_full(backend, record_id, record, full_box, full_level, full_reasoning, args)


def run_batch(backend: Backend, batch: list[tuple[str, dict[str, Any]]], args: argparse.Namespace) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Process a group with one initial reasoning level and batched escalation."""
    images: dict[str, Image.Image] = {}
    results: dict[str, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = []
    attempts: dict[str, list[dict[str, Any]]] = {record_id: [] for record_id, _ in batch}
    records = dict(batch)
    level = level_for_query(batch[0][1]["query"]) if args.reasoning_mode == "auto" else args.reasoning_mode
    remaining: list[str] = []

    def generate(ids: list[str], current_level: str) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, Any]]:
        try:
            responses, timing = backend.predict_batch(
                [images[record_id] for record_id in ids],
                [records[record_id]["query"] for record_id in ids],
                current_level, args.max_image_tokens,
            )
            if len(responses) != len(ids):
                raise RuntimeError("model returned a different number of responses")
            return dict(zip(ids, responses)), [], timing
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            if len(ids) == 1:
                return {}, [{"status": "error", "id": ids[0], "error": f"CUDA OOM: {exc}"}], {}
            midpoint = len(ids) // 2
            left, left_errors, left_timing = generate(ids[:midpoint], current_level)
            right, right_errors, right_timing = generate(ids[midpoint:], current_level)
            return {**left, **right}, left_errors + right_errors, {
                "level": current_level, "batch_size": len(ids),
                "elapsed_seconds": round(left_timing.get("elapsed_seconds", 0) + right_timing.get("elapsed_seconds", 0), 3),
                "max_new_tokens": max_tokens_for(current_level, args),
            }

    fallback_attempted = False
    try:
        for record_id, record in batch:
            try:
                path = resolve_visible_path(record["visible"], args.input, args.data_root)
                with Image.open(path) as source:
                    images[record_id] = source.convert("RGB").copy()
                remaining.append(record_id)
            except Exception as exc:
                audits.append({"status": "error", "id": record_id, "error": str(exc)})
        while remaining:
            current = remaining
            remaining = []
            responses, generation_errors, timing = generate(current, level)
            audits.extend(generation_errors)
            for record_id, response in responses.items():
                attempt = {**timing, "response": response}
                try:
                    box = parse_qwen_bbox(response, thinking=level != "off")
                    attempts[record_id].append({**attempt, "parsed": True})
                    results[record_id] = {**records[record_id], "bbox": box}
                    audits.append({
                        "status": "ok", "id": record_id, "route": "full_only",
                        "full_bbox": box, "final_bbox": box,
                        "full_reasoning": {"selected_level": level, "attempts": attempts[record_id]},
                    })
                except Exception as exc:
                    attempts[record_id].append({**attempt, "parsed": False, "parse_error": str(exc)})
                    remaining.append(record_id)
            # Some difficult prompts can spend the whole xhigh budget in
            # analysis and never emit the required JSON.  A short no-thinking
            # retry is more useful than marking the sample permanently failed.
            if remaining and args.reasoning_mode == "auto" and level == "xhigh" and not fallback_attempted:
                next_level = "off"
                fallback_attempted = True
            else:
                next_level = higher_level(level) if args.reasoning_mode == "auto" and level != "off" else None
            if remaining and next_level is None:
                for record_id in remaining:
                    audits.append({"status": "error", "id": record_id, "reasoning_attempts": attempts[record_id]})
                break
            level = next_level or level
    finally:
        for image in images.values():
            image.close()
    return results, audits


def run_v5_batch(backend: Backend, batch: list[tuple[str, dict[str, Any]]], args: argparse.Namespace) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Batch the full-image pass, then refine each predicted crop.

    A crop depends on its full-image box, so local refinement remains per item;
    the expensive initial 27B generation still benefits from ``--batch-size``.
    """
    full_predictions, full_audits = run_batch(backend, batch, args)
    full_audit_by_id = {
        item["id"]: item
        for item in full_audits
        if item.get("status") == "ok" and item.get("id") in full_predictions
    }
    results: dict[str, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = [item for item in full_audits if item.get("status") == "error"]
    for record_id, record in batch:
        if record_id not in full_predictions:
            continue
        full_audit = full_audit_by_id[record_id]
        full_reasoning = full_audit.get("full_reasoning", {})
        full_level = full_reasoning.get("selected_level") or level_for_query(record["query"])
        full_box = full_predictions[record_id]["bbox"]
        try:
            prediction, audit = refine_from_full(
                backend,
                record_id,
                record,
                full_box,
                full_level,
                full_reasoning,
                args,
            )
        except torch.cuda.OutOfMemoryError as exc:
            # A failed local crop must not discard the already valid full-image
            # prediction or turn the whole surrounding batch into failures.
            torch.cuda.empty_cache()
            prediction = {**record, "bbox": full_box}
            audit = {
                "id": record_id,
                "route": "full_only_refine_failed",
                "full_bbox": full_box,
                "final_bbox": full_box,
                "full_reasoning": full_reasoning,
                "refine_error": f"CUDA OOM: {exc}",
            }
        except Exception as exc:
            # Parsing, crop, or image errors are item-level failures.  Keep the
            # full-image answer and make the degraded route explicit in audit.
            prediction = {**record, "bbox": full_box}
            audit = {
                "id": record_id,
                "route": "full_only_refine_failed",
                "full_bbox": full_box,
                "final_bbox": full_box,
                "full_reasoning": full_reasoning,
                "refine_error": str(exc),
            }
        results[record_id] = prediction
        audits.append({"status": "ok", **audit})
    return results, audits


def main() -> None:
    args = parse_args()
    if args.input is None:
        args.input = find_json_file(args.data_root)
    records = load_records(args.input)
    all_items = list(records.items())[: args.limit] if args.limit else list(records.items())
    selected = all_items[args.shard_index::args.num_shards]
    selected_ids = {record_id for record_id, _ in selected}
    predictions: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.is_file():
        previous = load_records(args.output)
        predictions = {record_id: record for record_id, record in previous.items() if record_id in selected_ids and is_valid_normalized_bbox(record.get("bbox"))}
        for record_id, _ in selected[:args.rerun_first]:
            predictions.pop(record_id, None)
    pending = [(record_id, record) for record_id, record in selected if record_id not in predictions]
    backend = Backend(args)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    unsaved = 0
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {level: [] for level in LEVELS}
    for item in pending:
        level = level_for_query(item[1]["query"]) if args.reasoning_mode == "auto" else args.reasoning_mode
        grouped[level].append(item)
    work = [grouped[level][offset:offset + args.batch_size] for level in LEVELS for offset in range(0, len(grouped[level]), args.batch_size)]
    for index, batch in enumerate(work, start=1):
        started = time.time()
        try:
            if args.use_v5_refinement:
                batch_predictions, batch_audits = run_v5_batch(backend, batch, args)
            else:
                batch_predictions, batch_audits = run_batch(backend, batch, args)
            predictions.update(batch_predictions)
            unsaved += len(batch_predictions)
            failures += sum(item["status"] == "error" for item in batch_audits)
        except Exception as exc:
            failures += len(batch)
            batch_audits = [{"status": "error", "id": record_id, "error": str(exc)} for record_id, _ in batch]
        with args.audit.open("a", encoding="utf-8") as stream:
            for audit in batch_audits:
                stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
        if unsaved >= args.save_every or index == len(work):
            atomic_write_json(args.output, predictions)
            unsaved = 0
        if index % max(1, 10 // args.batch_size) == 0 or index == len(work):
            elapsed = time.time() - started
            print(json.dumps({"done": len(predictions), "total": len(selected), "failures": failures, "batch_size": len(batch), "batch_seconds": round(elapsed, 3), "items_per_second": round(len(batch) / elapsed, 3)}, ensure_ascii=False), flush=True)
    atomic_write_json(args.output, predictions)
    metrics = compute_metrics(predictions, dict(selected))
    if args.metrics_output:
        atomic_write_json(args.metrics_output, metrics)
    print(json.dumps({"event": "complete", "input": str(args.input), "output": str(args.output), "predictions": len(predictions), "expected": len(selected), "failures": failures, "metrics": metrics}, ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(f"{failures} predictions failed; rerun with --resume")


if __name__ == "__main__":
    main()
