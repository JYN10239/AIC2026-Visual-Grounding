# 基于大模型的多模态视觉理解与推理

**2026 年第八届全球校园人工智能算法精英大赛（AIC） · 算法挑战赛道 · 赛题一**

🏆 **省赛二等奖 · 国赛优秀奖**　｜　[官方赛题](https://www.aicomp.cn/tracks/3688.html)

## 个人贡献（队长）

- **查询构建**　协助编写用于描述目标物体的自然语言查询（Queries）。
- **模型微调**　负责使用 LoRA 对 Qwen3.8-27B 进行监督微调（SFT）。
- **错误分析与优化**　对照查询文本和预测框，归纳错误样本，重点分析模型对空间关系与排列顺序的误判，并据此调整查询或提示词的表述。

## 团队方案

团队结合小目标局部细化、全图定位与多路候选框复核，处理不同推理方式产生的定位分歧。

**仓库范围**　团队参加了复赛和半决赛。这里收录半决赛的推理、候选框复核与提交代码。官方数据提供可见光、红外和深度图像，本版推理使用可见光图像和文本。官方指标 ACC@0.5 统计预测框与真实框的 IoU 达到 0.5 的查询比例。

[English](README.md) · [训练重建](training/README.md) · [实验记录与证据](experiments/REPORT.md)

## 训练与数据

基座模型卡标注 Qwen3.8-27B。训练共 2 轮、926 步，基座采用 NF4 四位量化。LoRA 作用于 16 个注意力层的 Q、K、V 与输出投影，共 10,485,760 个参数。秩为 16，缩放参数 α 为 32，dropout 为 0.05。

训练集 3,707 条，验证集 195 条。其中 67.0% 的训练目标框占图像面积不到 2%。局部放大能让小物体占据更多像素，也可能裁掉描述涉及的其他物体，因此团队保留全图预测参与复核。

![训练与验证目标框面积分布](experiments/area.svg)

原训练脚本未留存。仓库保留脱敏配置，另附可独立检查数据的赛后重建脚本。模型配置记录 Transformers 5.8.0.dev0，实际需使用支持 qwen3_5 的环境。赛后合并了重复的推理模块并调整续跑逻辑，旧版运行目录请另行保留。

## 指代表达定位 | Visual Grounding

给定一张 RGB 图像和一句描述，模型需要在图中框出描述所指的目标。例如，画面里有三只杯子，用户要找的是「最左边那只蓝色杯子」。当不同推理方式给出不同位置时，系统如何判断该保留哪个框？

本项目以 V17 的预测为默认结果。只有当模型在两种候选排列下都选中同一个替代框，且独立定位也支持该选择时，系统才会替换原框。

**Semifinal inference pipeline.** Given an RGB image and a referring expression, the system predicts one normalized bounding box. It compares three predictions from the same model and adapter. A replacement must survive a change in candidate order and agree with a separate localization pass that sees no candidate boxes.

[推理流程](#推理流程) · [本地测试](#本地测试) · [复现推理](#复现推理) · [输出与核对](#输出与核对)

## 推理流程

```mermaid
flowchart TD
    A["RGB 图像与文本描述"] --> B["V5 全图定位与局部细化"]
    A --> C["Off 全图直接定位"]
    B --> D["V17 风险筛选与二次确认"]
    B --> E["候选去重与分歧筛选"]
    C --> E
    D --> E
    E -->|分歧较小| F["保留 V17"]
    E -->|分歧达到阈值| G["换序复核与盲定位"]
    G -->|证据不足| F
    G -->|两项均通过| H["采用替代框"]
```

图中箭头表示数据依赖。启动脚本按 V5、V17、Off、Fusion 的顺序执行。

| 阶段 | 处理方式 | 代码入口 |
| --- | --- | --- |
| V5 | 先看全图，对满足条件的小目标裁剪放大，再将局部坐标映射回原图 | [定位与细化](v14/infer_qwen38_27b.py) |
| V17 | 根据目标大小、距图像边界的距离和解析记录挑选复查样本。两次新定位的 IoU 达到 1.00 才通过确认 | [风险筛选](v17/result_repair.py) |
| Off | 关闭显式推理模式，直接从全图生成另一份预测 | [全图推理](off_fullscene/infer.py) |
| Fusion | 以 V17 为基准，结合 V5 和 Off 的候选框，按分歧大小及描述中的顺序、空间关系安排复核 | [决策规则](fusion_compare/policy.py) |

### 什么时候换框？

IoU 是两个框的交集面积与并集面积之比。以下阈值来自 [半决赛启动脚本](run_semifinal.sh)。

1. **去重与筛选**。IoU ≥ 0.90 的候选框合并。若其余候选框与基准框的最大分歧（1 − IoU）达到 0.30，则进入复核队列。
2. **换序复核**。随机排列候选框，再按相反顺序展示。两轮必须指向同一个非基准框。
3. **盲定位**。模型在看不到候选框的情况下重新定位。替代框与盲定位框的 IoU 至少为 0.70，且比基准框与盲定位框的 IoU 高至少 0.05。

例如，两轮都选中框 B，盲定位与 B 的 IoU 为 0.82，与基准框为 0.80。两者仅差 0.02，系统仍保留基准框。这里的数值仅用于说明决策规则。

## 本地测试

在项目根目录运行以下命令。测试使用 Python 标准库、Bash 和合成数据，无需模型或 GPU。

```bash
python3 -B -m unittest discover -s tests -v
```

测试覆盖候选筛选、决策、异常输入、ZIP 导出和阶段续跑。测试结果仅说明这些规则在给定用例中的表现。

## 复现推理

### 1. 准备环境

使用 Linux、Python 3.10 或 3.11、支持 BF16 的 NVIDIA GPU 及兼容 CUDA 12.8 版 PyTorch 的驱动。原项目建议使用 A100 40 GB 或更大显存设备。实际用量随图像和批大小变化。

```bash
bash setup_env.sh
source .venv/bin/activate
cp paths.semifinal.example.env paths.semifinal.env
```

安装脚本使用独立虚拟环境。依赖文件给出版本范围，安装后会将实际环境写入 `environment-installed.txt`。

### 2. 配置本地资源

在 `paths.semifinal.env` 中填写以下路径。配置文件由 Bash 直接加载，请只使用可信内容。

| 变量 | 所需内容 |
| --- | --- |
| `MODEL` | 与适配器匹配的本地视觉语言模型、配置、分词器和处理器 |
| `ADAPTER` | 包含 `adapter_config.json` 和 `adapter_model.safetensors` 的目录 |
| `TEST_ROOT` | 能够解析每条记录中 `visible` 路径的数据根目录 |
| `TEST_JSON` | 无标签查询文件，样本数量由脚本读取 |
| `OUT` | 首次运行时尚不存在的独立目录，与输入目录分开 |

查询格式示例（虚构数据）：

```json
{
  "demo-001": {
    "visible": "Images/visible/demo.jpg",
    "query": "the leftmost blue cup"
  }
}
```

模型、已训练的适配器和比赛数据需自行准备。模型架构以本地配置为准。半决赛流程只读取 RGB 图像，保留原始记录中的其他元数据。训练重建与原推理流程使用独立入口。

### 3. 启动与续跑

```bash
bash run_semifinal.sh paths.semifinal.env
```

四个阶段的批大小可分别调整。显存不足时可从 1 或 2 开始，并更换输出目录重新运行。默认三个投票限制均为 0，表示复核全部符合条件的样本，不限制耗时和生成次数。

确认原进程退出后，保持输入、权重、代码和参数不变，使用同一输出目录续跑。

```bash
RESUME=1 bash run_semifinal.sh paths.semifinal.env
```

V5 复用已有预测，缺少完整的运行身份校验。其余阶段根据各自的状态与清单决定是否恢复。尚未启动的阶段正常启动。若仅有状态文件或仅有清单，脚本会停止，请先检查对应目录。

## 输出与核对

- `$OUT/run.log` 记录各阶段运行日志。
- `$OUT/fusion/summary.json` 记录复核完成情况。先确认启动脚本成功结束，再使用提交包。
- `$OUT/fusion/submission.zip` 包含 `submission.json`。每条记录保留原始字段，增加归一化坐标 `bbox = [x1, y1, x2, y2]`，分别表示左上角和右下角。

本目录对应半决赛新测试集，未引入旧测试集的额外修正与固定指纹校验。当前材料未附可核验的排行榜或带标签评测结果。

## 验证集评估

先剥离标注，再将配置中的 TEST_JSON 指向新文件，TEST_ROOT 指向验证图像根目录，并选用全新 OUT。运行结束后将示例中的提交路径替换为实际路径。

```bash
python3 evaluation/prepare.py /data/validation_records.json /data/queries.json
bash run_semifinal.sh paths.semifinal.env
python3 evaluation/score.py /data/validation_records.json /data/runs/semifinal-001/fusion/submission.zip
```

评分脚本要求样本 ID 与非坐标字段一致，输出 mIoU、ACC@0.5 和 ACC@0.75。当前版本已进行 CPU 测试与标注检查，完整 GPU 训练及推理尚未验证。
