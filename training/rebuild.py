"""Post-competition single-GPU reconstruction. Default: CPU-only data audit."""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "off_fullscene"))
from core import read_records, valid_box, atomic_json
from aic_common import SYSTEM_PROMPT, build_grounding_prompt, normalized_box_to_qwen

CFG = json.loads((ROOT / "configs/run_config.json").read_text())
LORA = json.loads((ROOT / "configs/adapter_config.json").read_text())


def audit(train, val):
    report = {}
    for name, data in [('train', train), ('validation', val)]:
        areas = []
        for key, row in data.items():
            if not valid_box(row.get('bbox')):
                raise ValueError(f'Invalid bbox in {name}: {key}')
            x, y, X, Y = row['bbox']
            areas.append((X-x)*(Y-y))
        report[name] = dict(records=len(data), below_1pct=sum(a < .01 for a in areas),
                            below_2pct=sum(a < .02 for a in areas))
    images = lambda d: {r['visible'] for r in d.values()}
    if train.keys() & val.keys() or images(train) & images(val):
        raise ValueError('Shared IDs or visible paths')
    return report


def crop_plan(box, w, h, rng):
    x, y, X, Y = box
    prob = CFG['local_crop_prob']
    if (X-x)*(Y-y) < .02:
        prob += CFG['small_object_crop_bonus']
    if rng.random() >= prob:
        return (0, 0, w, h), box
    scale = rng.uniform(CFG['local_crop_scale_min'], CFG['local_crop_scale_max'])
    size = max(X-x, Y-y)
    side = max(size, CFG['local_crop_min_side'], min(CFG['local_crop_max_side'], size*scale))
    left = min(1-side, max(0., (x+X-side)/2))
    top = min(1-side, max(0., (y+Y-side)/2))
    import math
    l, t = int(left*w), int(top*h)
    r, b = min(w, math.ceil((left+side)*w)), min(h, math.ceil((top+side)*h))
    local = [(x*w-l)/(r-l), (y*h-t)/(b-t), (X*w-l)/(r-l), (Y*h-t)/(b-t)]
    return (l, t, r, b), [max(0., min(1., v)) for v in local]


def encode(processor, image, query, box):
    import torch
    messages = [
        dict(role='system', content=SYSTEM_PROMPT),
        dict(role='user', content=[dict(type='image'), dict(type='text', text=build_grounding_prompt(query))])]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    answer = json.dumps({'bbox_2d': normalized_box_to_qwen(box)}, separators=(',', ':'))
    def tokenize(text):
        return processor(text=[text], images=[image], return_tensors='pt', add_special_tokens=False)
    prefix = tokenize(prompt)['input_ids']
    batch = tokenize(prompt + answer + '<|im_end|>')
    n = prefix.shape[1]
    if n >= batch['input_ids'].shape[1] or not torch.equal(prefix, batch['input_ids'][:, :n]):
        raise RuntimeError('Unexpected tokenizer boundary. Inspect the local chat template.')
    labels = batch['input_ids'].clone()
    labels[:, :n] = -100
    batch['labels'] = labels
    return batch.to('cuda:0')


def train(args, records):
    import torch
    import bitsandbytes as bnb
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig,
                              get_linear_schedule_with_warmup, set_seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU required')
    out = args.output
    keys = sorted(records)
    accum = CFG['gradient_accumulation_steps']
    total = len(keys)//accum * CFG['epochs']
    if not total:
        raise ValueError('Need at least one full accumulation group')
    if args.max_steps:
        total = min(total, args.max_steps)
    out.mkdir(parents=True, exist_ok=False)
    set_seed(CFG['seed'])
    rng = random.Random(CFG['seed'])
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True,
        min_pixels=CFG['min_image_tokens']*1024, max_pixels=CFG['max_image_tokens']*1024)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForImageTextToText.from_pretrained(args.model, local_files_only=True,
        quantization_config=quant, device_map={'': 0}, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base)
    model = get_peft_model(base, LoraConfig(**{k:LORA[k] for k in
        ('task_type','r','lora_alpha','lora_dropout','target_modules','bias')}))
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 10485760:
        raise ValueError('Trainable parameter count differs from archived adapter')
    model.train()
    opt = bnb.optim.AdamW8bit(params, lr=CFG['learning_rate'], weight_decay=CFG['weight_decay'])
    sched = get_linear_schedule_with_warmup(opt, int(total*CFG['warmup_ratio']), total)
    step = 0
    for epoch in range(CFG['epochs']):
        rng.shuffle(keys)
        for start in range(0, len(keys)-accum+1, accum):
            opt.zero_grad(set_to_none=True)
            average = 0.
            for key in keys[start:start+accum]:
                row = records[key]
                path = (args.images / row['visible']).resolve()
                if not path.is_relative_to(args.images.resolve()):
                    raise ValueError('Image outside dataset')
                with Image.open(path) as img:
                    rect, box = crop_plan(row['bbox'], *img.size, rng)
                    batch = encode(proc, img.convert('RGB').crop(rect), row['query'], box)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(**batch).loss / accum
                if not torch.isfinite(loss):
                    raise FloatingPointError(key)
                loss.backward()
                average += loss.detach().item()
                del loss, batch
            torch.nn.utils.clip_grad_norm_(params, CFG['max_grad_norm'], error_if_nonfinite=True)
            lr = opt.param_groups[0]['lr']
            opt.step()
            sched.step()
            step += 1
            summary = dict(step=step, epoch=epoch+1, loss=average, lr=lr, reconstructed=True)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(summary)+'\n')
            if step % CFG['log_every'] == 0:
                print(summary, flush=True)
            if step % CFG['checkpoint_every'] == 0 or step == total:
                dest = out/f'step-{step:06d}'
                model.save_pretrained(dest)
                proc.save_pretrained(dest)
                atomic_json(dest/'training_progress.json', summary)
            if step == total:
                return


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train_records', type=Path)
    p.add_argument('validation_records', type=Path)
    p.add_argument('--fit', action='store_true')
    for field in ('images', 'model', 'output'):
        p.add_argument('--'+field, type=Path)
    p.add_argument('--max-steps', type=int)
    a = p.parse_args()
    train_set, val_set = read_records(a.train_records), read_records(a.validation_records)
    print(json.dumps(audit(train_set, val_set), indent=2))
    if a.fit:
        if not all((a.images, a.model, a.output)) or (a.max_steps is not None and a.max_steps < 1):
            p.error('Set --images, --model, --output and optionally a positive --max-steps')
        train(a, train_set)
