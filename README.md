# AIC 2026 · Visual Grounding

[简体中文](README_CN.md) · [Training](training/README.md) · [Experiment notes](experiments/REPORT.md) · [Competition](https://www.aicomp.cn/tracks/3688.html)

**Provincial Second Prize · National Excellence Award**

Algorithm Challenge, Task 1 · Multimodal Visual Understanding and Reasoning with Large Models

Given an RGB image and a referring expression, predict one bounding box around the described object.

## My contributions as team lead

- Helped write referring expressions for the visual grounding dataset.
- Fine-tuned Qwen3.8-27B with LoRA using supervised examples.
- Compared predicted boxes with the corresponding queries and grouped errors by type. I focused on mistakes involving spatial relations and ordinal descriptions, then refined query or prompt wording to address them.

## Team approach

The team combined local refinement for small objects with full-image predictions and candidate verification. The semifinal pipeline compares several predictions from the same model before replacing a box.

## What the archive establishes

| Item | Evidence |
| --- | --- |
| Base model | Qwen3.8-27B model card, Qwen3_5ForConditionalGeneration architecture |
| Data | 3,707 training records and 195 validation records, with disjoint IDs and visible image paths |
| Adaptation | 10,485,760 LoRA parameters across 16 attention layers, rank 16, alpha 32, dropout 0.05 |
| Run | NF4 4-bit base, learning rate 2e-5, accumulation 8, 926 steps over two epochs |
| Checkpoint | Loss 0.34427 at step 900. No final loss or verified competition score is available |

![Target size distribution](experiments/area.svg)

About 67% of training boxes cover less than 2% of the image. V5 revisits some small objects in enlarged crops. V17 checks risky predictions against a second localization. Off adds a full-image prediction with explicit reasoning disabled. Fusion keeps V17 unless a different candidate wins in both presentation orders and an independent pass without candidate boxes supports the change.

The training script is a post-competition reconstruction. The inference scripts derive from the semifinal submission with shared modules and revised checkpoint handling. Start with a fresh output directory. Model weights, original data and private execution states are excluded.

## Quick start

From the repository root, run the CPU checks with Python 3.10+ and Bash.

```bash
python3 -B -m unittest discover -s tests -v
```

For inference use Linux, a BF16-capable CUDA device, a compatible driver and local model assets. Use a Transformers build supporting the supplied architecture. The archived base config reports 5.8.0.dev0. Exact package versions from the original server are unavailable.

```bash
bash setup_env.sh
source .venv/bin/activate
cp paths.semifinal.example.env paths.semifinal.env
```

Edit the trusted shell configuration. Set MODEL to the base model, ADAPTER to the LoRA directory, TEST_JSON to unlabelled queries, TEST_ROOT to the image root and OUT to a new directory outside the inputs. Each query ID maps to an object with visible and query fields.

```bash
bash run_semifinal.sh paths.semifinal.env
```

After a successful run, inspect fusion/summary.json and fusion/submission.zip under OUT. To resume an interrupted run with identical inputs, code and settings, prepend RESUME=1 to the command. V5 relies on the existing predictions and does not check every input identity.

## Local validation

Create unlabelled queries first. Set TEST_JSON to the new file and TEST_ROOT to the corresponding validation images, then run the pipeline with a fresh OUT. Replace the example output path below with your own.

```bash
python3 evaluation/prepare.py /data/validation_records.json /data/queries.json
bash run_semifinal.sh paths.semifinal.env
python3 evaluation/score.py /data/validation_records.json /data/runs/semifinal-001/fusion/submission.zip
```

The evaluator requires exact IDs and unchanged metadata. It reports mean IoU and accuracy at IoU thresholds of 0.5 and 0.75. The competition metric is ACC@0.5. GPU execution has not been verified for this reconstruction.
