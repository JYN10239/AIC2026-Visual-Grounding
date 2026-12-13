"""Validate local assets and model support before spending GPU time."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "off_fullscene"))
from core import read_records, resolve_image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "input", "data-root", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--expected-count", type=int,
                   help="Optional input count check; omitted means accept the input's actual count")
    a = p.parse_args()
    if a.output_dir.exists():
        raise ValueError("OUT already exists; select a fresh output directory for a clean run")
    out = a.output_dir.resolve()
    for source in (a.model, a.adapter, a.data_root, a.input):
        if out.is_relative_to(source.resolve()) or source.resolve().is_relative_to(out):
            raise ValueError("OUT must be separate from model, adapter and test assets")
    for path in (a.model / "config.json", a.adapter / "adapter_config.json", a.adapter / "adapter_model.safetensors"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not any(a.model.glob("*.safetensors")) and not any(a.model.glob("pytorch_model*.bin")):
        raise ValueError("No base model weights found")
    records = read_records(a.input, unlabelled=True)
    if a.expected_count is not None and len(records) != a.expected_count:
        raise ValueError(f"Expected {a.expected_count} queries, got {len(records)}")
    images = {row["visible"] for row in records.values()}
    for visible in images:
        resolve_image(visible, a.input, a.data_root)
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting BF16 is required")
    cfg = AutoConfig.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    if type(cfg) not in AutoModelForImageTextToText._model_mapping:
        raise RuntimeError("Installed transformers does not support this model architecture; use the model's compatible runtime")
    AutoProcessor.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    print(json.dumps({"queries": len(records), "images": len(images), "model_type": cfg.model_type, "gpu": torch.cuda.get_device_name(0), "assets": "OK"}))


if __name__ == "__main__":
    main()
