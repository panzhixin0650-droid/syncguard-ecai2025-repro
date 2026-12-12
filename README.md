# SyncGuard (ECAI 2025) — 闭源音频隐形水印全链路复现与方法改进

本项目为北京理工大学计算机学院《语音识别与合成》课程大作业独立完成交付仓库，对闭源论文 **SyncGuard: Robust Audio Watermarking Capable of Countering Desynchronization Attacks**（Gan et al., ECAI 2025, `arXiv:2508.17121`）进行从零 PyTorch 复现、核心方法改进、全量基准验证、实时交互工作台开发以及华为云 ModelArts 云端部署。

- **独立完成人**：蔺钶童（学号 `1120242181`，北京理工大学 计算机学院）
- **指导教师**：毛先领

---

## 一、核心成果总览（LibriSpeech `test-clean`, 2,620 句, 32-bit）

| 评估维度 | 原论文指标 | 本项目复现与改进 (`v4 EMA-196k`) | 说明 |
|---|---:|---:|---|
| 听感保真 **SNR ↑** | 28.27 dB | **28.29 dB** | 优于论文 `+0.02 dB` |
| 听感保真 **WB-PESQ ↑** | 4.020 | **4.170** | 优于论文 `+0.150` |
| **17 项论文攻击均值 ↑** | 99.64% | **99.80%** | 18 项评测全线 `≥ 99.14%` |
| **7 项训练外 OOD 攻击均值 (`*`) ↑** | 99.80% | **99.87%** | 7 项 `*` 攻击全程不入训 |
| **9 项去同步攻击均值 ↑** | — | **99.71%** | 同期对比 FSVC `64.35%` / DeAR `55.54%` |
| **中间变调泛化 (`0.90×–1.10×`, 10 档)** | 仅测 0.9/1.1× | **98.03% – 99.97%** | 原离散方案在 `0.95×/1.05×` 仅 `53.6%/58.6%` |
| **训练外随机抖动 (`jitter_100 *`)** | 100.00% | **99.14%**（整句 `83.05%`） | 较 v3 比特提升 `+12.67` pt、整句提升 `+79.69` pt |
| **高频截止音频 (`7.4 kHz`, 74 条)** | — | **99.24%**（`+29.69` pt） | 零参数 `7.32 kHz` 频域掩码（`+0` 参数/`+0 ms`） |
| **98% 极端裁剪 / 滑窗定位** | Fig. 6–7 | **87.2%–89.7%** / **0.00% 误报** | 10s 留 0.2s 仍可读出；614 句干净语音零误报 |
| **单句推理延迟 (1s @ 22.05 kHz)** | Table 5 | **5.92 ms**（`>168×` 实时） | 编码 `3.61 ms` + 解码 `2.31 ms`（`1.12M` 参数） |

> **评测透明声明**：7 项标注 `*` 的攻击（`jitter_100`、`lowpass_6000`、`crop_0.1/0.2`、`resample_0.8/0.9`、`amplitude_0.85`）全程未参与训练；最终检查点仅依据 `dev-clean` 已见攻击选定（见 `results/PRIMARY_SELECTION.json`）；早期迭代曾借测试集错例定位高频截断与重采样混叠原因。

---

## 二、快速运行指南（3 步跑通）

### 1. 环境准备（Python 3.10+）

```bash
git clone https://github.com/panzhixin0650-droid/syncguard-ecai2025-repro.git
cd syncguard-ecai2025-repro
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **模型权重说明**：冻结终版主权重 `checkpoints/syncguard_v4_primary_32bit_ema196k.pt`（仅 **4.3 MB**，SHA256: `8d5812002dfb09289f4da61b9c1381263be437be05ba9ec9516e545aa1253ef3`）已直接随 GitHub 仓库分发，克隆即可直接推理，无需额外下载外部压缩包。

### 2. 一键命令行验证（无需浏览器，约 3 秒）

```bash
python scripts/quick_demo.py
```

自动完成：加载 v4 权重并严格校验预期 SHA256 → 嵌入 32-bit 暗语 `"SG25"`（SNR `~28.87 dB`）→ 跑完 12 项攻防实测（全绿 `12/12 = 32/32`）→ 跑完 33 窗口实时滑窗定位（`0.00s` 峰值 `100%`）。

### 3. 启动实时交互演示工作台（Web Studio）

```bash
python frontend/server.py --host 127.0.0.1 --port 8032
```

浏览器打开 **http://127.0.0.1:8032/** 即可体验：
- **现场演示**：上传本地音频或录 3 秒人声，自定义 4 字符暗语，实时试听原声 / 水印 / 10× 放大残差 / 破坏后音频，三轨时间线同步对照；
- **方法对比**：一键跑完 12 项常见与去同步攻击（含 FSVC / DeAR 基线参照）；
- **滑窗定位**：3 秒语音嵌入 1 秒水印，实时运行 33 窗口偏移扫描，对齐论文 Fig. 7；
- **论文完整数据 / 方法改进 / 原理解析 / 关于我们**：全部指标直接读取 `results/` 下的冻结实测 JSON。

---

## 三、华为云 ModelArts 部署与实测

本项目模型总参数量仅 **1.12M**（权重 `4.3 MB`），在华为云 ModelArts（华北-北京四）CPU 或 GPU Notebook 均可秒级完成实时推理与交互验证：

```bash
# 在 ModelArts Terminal / Notebook 中进入仓库根目录
pip install -q soundfile librosa soxr imageio-ffmpeg
python huawei_cloud/verify_huawei_cloud.py
```

或直接在 ModelArts JupyterLab 中打开并逐格运行 `huawei_cloud/SyncGuard_Huawei_Demo.ipynb`，即可在线查看云端实时生成的波形对比图、12 项攻防条形图、33 窗口定位曲线与 4 段可点击试听音频，并将结构化审计文件保存至 `huawei_cloud/cloud_outputs/HUAWEI_SYNCGUARD_AUDIT.json`。

---

## 四、训练与全量评测复现命令

> **硬件与数据前提**：日常推理、Web 工作台和 `quick_demo.py` 在普通 **CPU** 上即可直接运行；全量 LibriSpeech 训练与 2,620 句大批量评测需要 **NVIDIA CUDA GPU** 与 `pesq`（安装 `pip install -r requirements-eval.txt`），并先用 `scripts/prepare_librispeech.py` 将原始 `.flac` 转为 22.05 kHz `.npy` 与 `data/<split>.jsonl` 清单。

```bash
# 0. 预处理 LibriSpeech 原始音频（生成 data/test-clean.jsonl 与 data/wav22k/）
python scripts/prepare_librispeech.py --librispeech-dir /path/to/LibriSpeech/test-clean --split test-clean

# 1. 全量 2,620 句评测（Tables 1–3, 18 项基准，需 CUDA + pesq）
python evaluate.py \
  --checkpoint checkpoints/syncguard_v4_primary_32bit_ema196k.pt \
  --split test-clean --precision tf32 \
  --output results/recheck_test2620

# 2. 多时长灵活性（Table 4）与 98% 极端裁剪（Fig. 6）
python scripts/evaluate_flexibility.py \
  --checkpoint checkpoints/syncguard_v4_primary_32bit_ema196k.pt \
  --split test-clean --precision tf32 \
  --output results/recheck_flexibility

# 3. 滑窗定位偏移（Fig. 7）与 614 句干净语音误报复测
python scripts/evaluate_offsets.py \
  --checkpoint checkpoints/syncguard_v4_primary_32bit_ema196k.pt \
  --split test-clean --precision tf32 \
  --output results/recheck_offsets

# 4. 单句耗时与 MACs 测量（Table 5）
python scripts/benchmark_efficiency.py \
  --checkpoint checkpoints/syncguard_v4_primary_32bit_ema196k.pt \
  --output results/recheck_efficiency.json

# 5. 多卡 DDP 训练（启用 v4 终版改进配置：连续 sinc + 纯变速 + 复合噪声 + 7.32 kHz 掩码）
# 完整多阶段演进谱系见 results/PRIMARY_SELECTION.json；终版 Stage-2 平衡微调命令示例：
torchrun --nproc_per_node=8 train.py \
  --run v4_final_balanced --stage 2 \
  --manifest data/train-clean-100.jsonl \
  --encoder-norm batch --decoder-norm instance --energy-norm global \
  --embedding-parameterization sqrt_relative --decoder-max-bin 340 \
  --attack-profile paper_30_30_speed_balanced \
  --lambda-e 1.05 --lr 8e-6 --ema-decay 0.999 --precision tf32
```

---

## 五、仓库目录结构

```text
syncguard-github-delivery/
├── README.md                          # 本说明文档
├── requirements.txt                   # Python 依赖清单
├── train.py / evaluate.py             # 训练与全量评测入口
├── paper_reference.json               # ECAI 2025 原论文对照数据
├── syncguard/                         # 核心算法（编解码器、连续 sinc 攻击、7.32 kHz 掩码、评测器）
├── baselines/                         # 外部基线（MIT FSVC 适配器与独立 DeAR 复现）
├── checkpoints/
│   └── syncguard_v4_primary_32bit_ema196k.pt  # 冻结 v4 主模型权重（4.3 MB）
├── frontend/                          # 实时 PyTorch API (server.py/engine.py) 与暗黑工作室前端
├── results/                           # 冻结全量指标 JSON 与选模披露
├── experiments/                       # Fig. 9 结构消融训练曲线日志
├── figures/                           # 论文 Figs. 4–9 及连续变调泛化高清复现图
├── scripts/                           # quick_demo.py 及各专项评测/绘图脚本
└── huawei_cloud/                      # 华为云 ModelArts 实测脚本、交互 Notebook 与云端实证
```
