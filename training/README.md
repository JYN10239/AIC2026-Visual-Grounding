# 赛后重建 · Training reconstruction

该模块从本地基座开始一次新训练。原始训练代码遗失，归档配置中只有文件名和脱敏路径。脚本读取超参数，忽略历史恢复路径。权重、图像、查询记录和优化器状态由使用者保存在仓库外。

## 仅检查数据 / CPU audit

在项目根目录执行。两份 JSON 为 ID 到记录的映射，至少包含 visible、query 和归一化 bbox。检查标注及跨集合路径重叠，无需加载图片。

```bash
python3 training/rebuild.py /data/train_records.json /data/validation_records.json
```

## 新训练 / New single-GPU run

先按主页安装依赖。模型目录需要完整权重及配套 processor 与模板。以下命令执行一次参数更新，实际长训练时删除最后的步数限制并使用新的输出目录。

```bash
python3 training/rebuild.py /data/train_records.json /data/validation_records.json \
  --fit --model /data/models/base --images /data/train \
  --output /data/runs/smoke-001 --max-steps 1
```

输出目录保存 metrics.jsonl 以及每 100 步和最后一步的适配器与处理器。推理时将 ADAPTER 指向具体 step 目录。重建版不自动验证、不恢复旧优化器，验证请按主页单独运行。

| 从材料读取 | 赛后选择，原实现待确认 |
| --- | --- |
| LoRA 目标层及参数，NF4，梯度累积，学习率与预热比例 | 单卡微批量 1，BF16 计算，双重量化，AdamW8bit，线性预热及衰减 |
| 两轮与种子，裁剪概率、倍率及边长配置 | 每轮丢弃不足 8 个的尾批，得到 463 × 2 步。小目标按面积低于 2% 判定，围绕目标中心裁剪并映射坐标 |
| 原推理提示与 0–1000 坐标格式 | 关闭思考模板，仅监督答案与结束符。训练只用 RGB 图像 |

**English.** This is a new implementation based on archived settings. Use the first command to validate records without a GPU. The second starts a fresh one-update smoke run. Remove the step limit and choose a new output path for a full run. Microbatch size, tail handling, optimizer class, schedule, label masking and crop geometry are reconstruction choices. Historical step 200 is metadata only. No original optimizer state is loaded. New outputs must be evaluated separately.
