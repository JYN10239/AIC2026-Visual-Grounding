"""Full RGB grounding backend. No training or local refinement is performed here."""
from __future__ import annotations
import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from aic_common import QWEN_SPATIAL_COMPRESSION, SYSTEM_PROMPT, build_grounding_prompt, parse_qwen_bbox, resolve_visible_path
LEVELS = ("off", "low", "medium", "xhigh")

def _load_ml():
    global torch, Image, Environment, meta, PeftModel, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    import torch
    from PIL import Image
    from jinja2 import Environment, meta
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

def clean_response(text, tokenizer):
    # Preserve think delimiters for strict final-answer parsing.
    endings = {"<|im_end|>", "<|endoftext|>"}
    for name in ("eos_token", "pad_token"):
        token = getattr(tokenizer, name, None)
        if isinstance(token, str) and token not in {"<think>", "</think>"}:
            endings.add(token)
    result = text.strip()
    changed = True
    while changed:
        changed = False
        for token in endings:
            if token and result.endswith(token):
                result = result[:-len(token)].rstrip()
                changed = True
    return result


@dataclass
class Prepared:
    inputs: Any
    fingerprint: str
    level: str


class FullImageBackend:
    """Frozen, single-image API used by the supervised review worker."""
    def __init__(self, model, adapter, min_image_tokens=128, reasoning_mode="low"):
        from argparse import Namespace
        self.backend = Backend(Namespace(model=model, adapter=adapter,
            min_image_tokens=min_image_tokens, max_image_tokens=2048, batch_size=1, reasoning_mode=reasoning_mode,
            low_max_new_tokens=512, medium_max_new_tokens=512, xhigh_max_new_tokens=512))
        self.min_image_tokens = min_image_tokens

    def prepare(self, image_path, query, image_tokens, level="low"):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            try:
                messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image", "image": image},
                    {"type": "text", "text": build_grounding_prompt(query)}]}]
                inputs = apply_template(self.backend.processor, messages, level,
                    processor_kwargs={"min_pixels": self.min_image_tokens * 32**2,
                                      "max_pixels": image_tokens * 32**2},
                    tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt")
            finally:
                image.close()
        digest = hashlib.sha256()
        for key in sorted(inputs):
            value = inputs[key]
            digest.update(key.encode())
            if torch.is_tensor(value):
                value = value.detach().cpu().contiguous()
                digest.update(str((str(value.dtype), tuple(value.shape))).encode())
                digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
            else:
                digest.update(json.dumps(value, sort_keys=True).encode())
        return Prepared(inputs, digest.hexdigest(), level)

    def generate(self, prepared, max_new_tokens=512):
        start = time.monotonic()
        inputs = {k: v.to(self.backend.device) if torch.is_tensor(v) else v
                  for k, v in prepared.inputs.items()}
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generated = self.backend.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                                     do_sample=False, use_cache=True)
        response = self.backend.processor.batch_decode(generated[:, width:],
                    skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        response = clean_response(response, self.backend.processor.tokenizer)
        result = {"response": response, "input_fingerprint": prepared.fingerprint,
                  "level": prepared.level, "elapsed_seconds": time.monotonic() - start}
        try:
            result.update(status="ok", bbox=parse_qwen_bbox(response, thinking=prepared.level != "off"))
        except Exception as exc:
            result.update(status="error", bbox=None, error=str(exc))
        return result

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
        _load_ml()
        self.args = args
        self.processor = AutoProcessor.from_pretrained(args.model, min_pixels=args.min_image_tokens * QWEN_SPATIAL_COMPRESSION ** 2, max_pixels=args.max_image_tokens * QWEN_SPATIAL_COMPRESSION ** 2, local_files_only=True, trust_remote_code=False)
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForImageTextToText.from_pretrained(args.model, quantization_config=quantization, torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa', local_files_only=True, trust_remote_code=False)
        self.model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False, local_files_only=True) if args.adapter else base
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.processor.tokenizer.padding_side = 'left'
        template = self.processor.chat_template
        if isinstance(template, dict):
            template = template.get('default')
        template_variables = meta.find_undeclared_variables(Environment().parse(template)) if isinstance(template, str) else set()
        if getattr(args, "reasoning_mode", "auto") != "off" and "enable_thinking" not in template_variables:
            raise ValueError("The model template does not support thinking; explicitly select --reasoning-mode off or use the intended model")
        print(json.dumps({'event': 'inference_template', 'enable_thinking_supported': 'enable_thinking' in template_variables, 'reasoning_effort_supported': 'reasoning_effort' in template_variables, 'batch_size': args.batch_size}), flush=True)

    def predict_batch(self, images: list[Image.Image], queries: list[str], level: str, image_tokens: int) -> tuple[list[str], dict[str, Any]]:
        messages = [[{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]}, {'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': build_grounding_prompt(query)}]}] for image, query in zip(images, queries)]
        processor_kwargs = {'min_pixels': self.args.min_image_tokens * QWEN_SPATIAL_COMPRESSION ** 2, 'max_pixels': image_tokens * QWEN_SPATIAL_COMPRESSION ** 2, 'padding': True}
        started = time.time()
        inputs = apply_template(self.processor, messages, level, processor_kwargs=processor_kwargs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(self.device)
        input_width = inputs.input_ids.shape[1]
        prepared_at = time.time()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens_for(level, self.args), do_sample=False, use_cache=True)
        responses = self.processor.batch_decode(generated[:, input_width:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        responses = [clean_response(text, self.processor.tokenizer) for text in responses]
        return (responses, {'level': level, 'max_new_tokens': max_tokens_for(level, self.args), 'batch_size': len(images), 'elapsed_seconds': round(time.time() - started, 3), 'prepare_seconds': round(prepared_at - started, 3), 'generated_tokens_per_sequence': int(generated.shape[1] - input_width)})

    def predict(self, image: Image.Image, query: str, level: str, image_tokens: int) -> tuple[str, dict[str, Any]]:
        messages = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]}, {'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': build_grounding_prompt(query)}]}]
        processor_kwargs = {'min_pixels': self.args.min_image_tokens * QWEN_SPATIAL_COMPRESSION ** 2, 'max_pixels': image_tokens * QWEN_SPATIAL_COMPRESSION ** 2}
        inputs = apply_template(self.processor, messages, level, processor_kwargs=processor_kwargs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(self.device)
        input_width = inputs.input_ids.shape[1]
        started = time.time()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens_for(level, self.args), do_sample=False, use_cache=True)
        response = self.processor.batch_decode(generated[:, input_width:], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        response = clean_response(response, self.processor.tokenizer)
        return (response, {'level': level, 'max_new_tokens': max_tokens_for(level, self.args), 'elapsed_seconds': round(time.time() - started, 3)})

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
