# SyncGuard Clean From-Scratch Full Reproduction — Master Tables

- **Primary Checkpoint**: `checkpoints/syncguard_v4_primary_32bit_ema196k.pt` (step `196000`, SHA256 `8d5812002dfb0928...`)
- **Test Set**: `test-clean` (`2620/2620` complete=True), 32 bps (1.0s), seed `20261017`, backend `librosa1024`

## Table 1: Imperceptibility (2,620 test-clean utterances)
| Method | Provenance | SNR (dB) | WB-PESQ (valid/fail) | NB16k-PESQ | NB8k-PESQ |
|---|---|---:|---:|---:|---:|
| **SyncGuard (Ours, v4 paper-aligned)** | Local trained | **28.2890** | **4.1696** (2601/19) | 4.2242 | 4.2439 |
| SyncGuard (Paper Ref) | Paper Table 1 | 28.27 | 4.02 (mode unspec.) | — | — |
| FSVC (Local) | MIT re-impl | 21.9557 | 4.1214 (2601/19) | 4.1646 | 4.1927 |
| DeAR (Local, 100b/11.34s) | Indep. re-impl | 26.1313 | 2.9901 (2620/0) | 4.0671 | 4.1053 |
| FDLM (Paper Ref) | Cited only | 25.83 | 3.74 | — | — |
| DRAW (Paper Ref) | Cited only | 27.17 | 3.93 | — | — |

## Tables 2 & 3: Robustness (Bit ACC% with 95% Wilson CI, Full-Msg ACC%)
| Attack | Held-out (`*`) | Ours v4 Bit ACC (95% CI) | Ours Full-Msg% | Paper SyncGuard | Local FSVC | Local DeAR |
|---|---|---:|---:|---:|---:|---:|
| `clean` | no | 99.9976% [99.991, 99.999] | 99.96% | — | 99.86% | 100.00% |
| `resample_0.8` | YES (`*`) | 99.9976% [99.991, 99.999] | 99.96% | 99.91% | 99.86% | 100.00% |
| `resample_0.9` | YES (`*`) | 99.9976% [99.991, 99.999] | 99.96% | 100.00% | 99.86% | 100.00% |
| `noise_20` | no | 99.6362% [99.593, 99.675] | 91.11% | 99.64% | 88.01% | 99.99% |
| `noise_30` | no | 99.9964% [99.989, 99.999] | 99.89% | 100.00% | 95.47% | 100.00% |
| `mp3_64` | no | 99.9976% [99.991, 99.999] | 99.92% | 100.00% | 99.67% | 100.00% |
| `amplitude_0.85` | YES (`*`) | 99.9976% [99.991, 99.999] | 99.96% | 100.00% | 99.86% | 100.00% |
| `requant_8` | no | 99.6112% [99.567, 99.651] | 96.41% | 99.82% | 91.44% | 99.68% |
| `lowpass_6000` | YES (`*`) | 99.9976% [99.991, 99.999] | 99.92% | 98.72% | 95.18% | 99.76% |
| `jitter_100` | YES (`*`) | 99.1412% [99.076, 99.201] | 83.05% | 100.00% | 94.68% | 52.63% |
| `tsm_0.8` | no | 99.9583% [99.942, 99.970] | 99.05% | 97.72% | 68.38% | 51.27% |
| `tsm_0.9` | no | 99.8843% [99.859, 99.905] | 97.79% | 100.00% | 66.95% | 52.39% |
| `tsm_1.1` | no | 99.8807% [99.855, 99.902] | 97.52% | 100.00% | 63.92% | 50.72% |
| `tsm_1.2` | no | 99.8700% [99.843, 99.892] | 96.18% | 98.36% | 62.34% | 50.46% |
| `crop_0.1` | YES (`*`) | 99.9988% [99.993, 100.000] | 99.96% | 100.00% | 51.14% | 72.65% |
| `crop_0.2` | YES (`*`) | 99.9881% [99.978, 99.994] | 99.85% | 100.00% | 50.40% | 69.79% |
| `ps_0.9` | no | 99.1615% [99.097, 99.221] | 83.13% | 99.92% | 59.37% | 50.13% |
| `ps_1.1` | no | 99.4668% [99.415, 99.514] | 87.71% | 99.83% | 62.02% | 49.85% |

## Continuous PS Generalization Grid (2620 test-clean, Unseen Intermediate Ratios)
| Attack | Bit ACC% (95% CI) | Full-Msg% |
|---|---:|---:|
| `ps_0.9` | 99.1615% [99.097, 99.221] | 83.13% |
| `ps_0.92` | 98.6737% [98.594, 98.749] | 70.88% |
| `ps_0.95` | 98.1512% [98.058, 98.240] | 72.40% |
| `ps_0.98` | 99.5026% [99.453, 99.548] | 88.63% |
| `ps_0.99` | 99.9750% [99.962, 99.984] | 99.35% |
| `ps_1.01` | 99.7388% [99.702, 99.771] | 94.20% |
| `ps_1.02` | 99.1162% [99.051, 99.177] | 79.96% |
| `ps_1.05` | 98.0344% [97.938, 98.126] | 68.24% |
| `ps_1.08` | 98.4888% [98.404, 98.569] | 68.13% |
| `ps_1.1` | 99.4668% [99.415, 99.514] | 87.71% |

## Table 4: Duration Flexibility (32-bit payload broadcast; 20 & 30 dB Gaussian Noise)
| Duration | Effective bps | Clean ACC% | Noise 20dB ACC% | Noise 30dB ACC% | SNR (dB) | WB-PESQ |
|---|---:|---:|---:|---:|---:|---:|
| 0.5s | 64 | 99.98% | 97.51% | 99.96% | 28.72 | 4.283 |
| 1s | 32 | 100.00% | 99.55% | 99.99% | 28.50 | 4.170 |
| 5s | 6.4 | 100.00% | 100.00% | 100.00% | 28.25 | 4.105 |
| 10s | 3.2 | 100.00% | 100.00% | 100.00% | 28.21 | 4.097 |

## Table 5: Efficiency Analysis (Batch 1, 1.0s @ 22.05 kHz)
Hardware: `NVIDIA L20Z`, precision: `tf32`
| Module | Params (M) | Conv/Linear MACs (G) | 2xMAC FLOPs (G) | Wall ms | CUDA ms | Paper (M / G / ms) |
|---|---:|---:|---:|---:|---:|---|
| Encoder | 0.6968 | 30.18 | 60.35 | 3.635 | 3.614 | 0.70 / 44.42 / 3.34 |
| Decoder | 0.4238 | 18.08 | 36.16 | 2.344 | 2.309 | 0.41 / 24.68 / 1.17 |

## Table 6: Distortion Layer Ablation (2,620 test-clean, 68k Budget, Identity-Passthrough; Note: Default@68k predates multi-kernel update used in w/o TSM & w/o PS)
| Attack / Metric | Default@68k (Ours v3) | w/o TSM@68k (Ours v3) | w/o PS@68k (Ours v3) | Paper (Def / w/o TSM / w/o PS) |
|---|---:|---:|---:|---|
| SNR (dB) | 27.84 | 28.77 | 30.52 | — |
| WB-PESQ | 4.107 | 4.162 | 4.465 | — |
| `clean` | 99.99% | 100.00% | 100.00% | — |
| `jitter_100` | 94.16% | 94.64% | 76.53% | 100.00 / 99.13 / 99.18 |
| `tsm_0.9` | 99.33% | 96.06% | 100.00% | 100.00 / 90.04 / 100.00 |
| `tsm_1.1` | 99.40% | 96.32% | 99.99% | 100.00 / 91.38 / 100.00 |
| `ps_0.9` | 97.12% | 96.00% | 46.57% | 99.92 / 95.32 / 61.32 |
| `ps_1.1` | 97.27% | 95.93% | 45.86% | 99.83 / 94.37 / 59.64 |

## Fig. 8: Capacity Family (2,620 test-clean, Matched v2 BF16 8k+50k From-Scratch Budget)
| Capacity | Clean ACC% | Noise 20dB ACC% | Noise 30dB ACC% | SNR (dB) | WB-PESQ |
|---|---:|---:|---:|---:|---:|
| 32 bps | 100.00% | 98.96% | 99.99% | 29.58 | 4.370 |
| 64 bps | 100.00% | 98.27% | 99.96% | 28.58 | 4.145 |
| 96 bps | 100.00% | 96.07% | 99.71% | 28.05 | 4.224 |
