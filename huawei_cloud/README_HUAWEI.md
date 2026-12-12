# SyncGuard v4 — 华为云 ModelArts 云端部署与实测记录

本项目已在华为云 **华北-北京四（`cn-north-4`）ModelArts Notebook** 独立创建并完成端到端云端部署与全链路验证。

## 一、云端实例配置

| 配置项 | 实际参数 |
|---|---|
| 实例名称 | `syncguard-huawei-demo` |
| 实例 ID | `2dab7697-510a-4aa9-b38d-7685bb48498b` |
| 地域与资源池 | 华北-北京四（`cn-north-4`）· 公共资源池 |
| 计算规格 | `2 vCPUs \| 8 GiB \| x86 (modelarts.vm.cpu.2u)`（`¥0.807/小时`，无需昂贵 GPU） |
| 运行镜像 | `pytorch_cuda:pytorch_2.1.0-cuda_12.1-py_3.10.6-ubuntu_22.04-x86_64`（EulerOS 2.0 内核） |
| 持久化存储 | `云硬盘 EVS 5 GiB`（挂载至 `/home/ma-user/work`） |
| 远程接入与控费 | 官方 **SSH 远程开发**（RSA 密钥对 `syncguard-ssh-key`）+ **1 小时自动停机**，验证完成后已手动停止实例 |

## 二、云端部署与复现步骤

```bash
# 1. 进入 ModelArts 持久工作目录并直接从 GitHub 拉取完整代码与 4.3 MB 冻结权重
cd /home/ma-user/work
git clone --depth 1 https://github.com/panzhixin0650-droid/syncguard-ecai2025-repro.git syncguard
cd syncguard

# 2. 补齐轻量音频依赖（含修复预装 conda 环境的 cffi 二进制后端）
pip install -q --force-reinstall cffi soundfile librosa soxr matplotlib imageio-ffmpeg

# 3. 一键全链路云端验证（本地 HTTP 服务 + 32-bit 嵌入 + 12 项攻防 + 33 窗口定位 + 产出图与审计 JSON）
python huawei_cloud/verify_huawei_cloud.py

# 4. 或在 JupyterLab 中打开运行完整交互演示 Notebook（含云端音频在线试听）
jupyter nbconvert --to notebook --execute --inplace huawei_cloud/SyncGuard_Huawei_Demo.ipynb
```

## 三、云端实测证据文件（位于 `huawei_cloud/cloud_outputs/`）

- `HUAWEI_SYNCGUARD_AUDIT.json`：华为云容器主机名、环境版本、权重 SHA-256、SNR、12 项攻防全绿 `12/12 (32/32)` 与 33 窗口滑窗定位实测记录（7/7 次 HTTP 200 请求日志同步留档于执行日志及已执行 Notebook）；
- `huawei_demo_comparison.png`：华为云容器内实时生成的四轨波形对比、12 项攻防准确率条形图与 33 窗口定位曲线；
- `huawei_modelarts_console.png` & `huawei_instance_stopped.png`：华为云 ModelArts 控制台运行中与验证后安全停机截图。
