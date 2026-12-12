"""Aggregate all frozen SyncGuard v3 evaluations into Tables 1-6 with Wilson CIs."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def fmt_acc(atk_dict):
    if not atk_dict:
        return "—"
    lo, hi = wilson_ci(atk_dict["correct_bits"], atk_dict["total_bits"])
    return f"{atk_dict['acc_percent']:.4f}% [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out-md", default="results/MASTER_TABLES.md")
    ap.add_argument("--out-json", default="results/MASTER_METRICS.json")
    args = ap.parse_args()
    rroot = Path(args.results_root)
    paper = load_json(ROOT / "paper_reference.json")
    primary = load_json(rroot / "primary_test2620/summary.json")
    primary_proto = load_json(rroot / "primary_test2620/protocol.json")
    fsvc = load_json(rroot / "baseline_fsvc_test2620/summary.json")
    dear = load_json(rroot / "baseline_dear_test2620/summary.json")
    eff = load_json(rroot / "efficiency.json")
    offsets = load_json(rroot / "offsets/summary.json")
    ps_grid = load_json(rroot / "primary_ps_grid/summary.json")
    if not (primary and primary_proto):
        raise SystemExit(
            f"[guard] Missing raw evaluation outputs under {rroot}/primary_test2620/. "
            "Refusing to overwrite frozen results/MASTER_METRICS.json & MASTER_TABLES.md. "
            "Run evaluate.py first or pass --results-root / --out-json / --out-md."
        )

    lines = ["# SyncGuard Clean From-Scratch Full Reproduction — Master Tables", ""]
    if primary and primary_proto:
        lines += [
            f"- **Primary Checkpoint**: `{primary_proto['checkpoint']}` (step `{primary_proto['training_step']}`, SHA256 `{primary_proto['checkpoint_sha256'][:16]}...`)",
            f"- **Test Set**: `{primary_proto['split']}` (`{primary['utterances']}/{primary['expected_utterances']}` complete={primary['complete']}), 32 bps (1.0s), seed `{primary_proto['seed']}`, backend `{primary_proto['backend']}`",
            "",
            "## Table 1: Imperceptibility (2,620 test-clean utterances)",
            "| Method | Provenance | SNR (dB) | WB-PESQ (valid/fail) | NB16k-PESQ | NB8k-PESQ |",
            "|---|---|---:|---:|---:|---:|",
            f"| **SyncGuard (Ours, v4 paper-aligned)** | Local trained | **{primary['snr_db_mean']:.4f}** | **{primary['pesq_wb16k_mean']:.4f}** ({primary['pesq_valid']}/{primary['pesq_failed']}) | {primary['pesq_nb16k_mean']:.4f} | {primary['pesq_nb8k_mean']:.4f} |",
            f"| SyncGuard (Paper Ref) | Paper Table 1 | 28.27 | 4.02 (mode unspec.) | — | — |",
        ]
        if fsvc:
            lines.append(f"| FSVC (Local) | MIT re-impl | {fsvc['snr_db_mean']:.4f} | {fsvc['pesq_wb16k_mean']:.4f} ({fsvc['pesq_valid']}/{fsvc['pesq_failed']}) | {fsvc['pesq_nb16k_mean']:.4f} | {fsvc['pesq_nb8k_mean']:.4f} |")
        if dear:
            lines.append(f"| DeAR (Local, 100b/11.34s) | Indep. re-impl | {dear['snr_db_mean']:.4f} | {dear['pesq_wb16k_mean']:.4f} ({dear['pesq_valid']}/{dear['pesq_failed']}) | {dear['pesq_nb16k_mean']:.4f} | {dear['pesq_nb8k_mean']:.4f} |")
        lines += [
            "| FDLM (Paper Ref) | Cited only | 25.83 | 3.74 | — | — |",
            "| DRAW (Paper Ref) | Cited only | 27.17 | 3.93 | — | — |",
            "",
            "## Tables 2 & 3: Robustness (Bit ACC% with 95% Wilson CI, Full-Msg ACC%)",
            "| Attack | Held-out (`*`) | Ours v4 Bit ACC (95% CI) | Ours Full-Msg% | Paper SyncGuard | Local FSVC | Local DeAR |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        unseen = set(paper["unseen_training_parameters"])
        for atk in ["clean", "resample_0.8", "resample_0.9", "noise_20", "noise_30", "mp3_64",
                    "amplitude_0.85", "requant_8", "lowpass_6000", "jitter_100",
                    "tsm_0.8", "tsm_0.9", "tsm_1.1", "tsm_1.2", "crop_0.1", "crop_0.2", "ps_0.9", "ps_1.1"]:
            o = primary["attacks"].get(atk)
            p_ref = f"{paper['table2_3_acc_percent'][atk][4]:.2f}%" if atk in paper["table2_3_acc_percent"] else "—"
            f_val = f"{fsvc['attacks'][atk]['acc_percent']:.2f}%" if fsvc and atk in fsvc["attacks"] else "—"
            d_val = f"{dear['attacks'][atk]['acc_percent']:.2f}%" if dear and atk in dear["attacks"] else "—"
            star = "YES (`*`)" if atk in unseen else "no"
            msg_p = f"{o['perfect_messages_percent']:.2f}%" if o else "—"
            lines.append(f"| `{atk}` | {star} | {fmt_acc(o)} | {msg_p} | {p_ref} | {f_val} | {d_val} |")

    if ps_grid:
        lines += ["", f"## Continuous PS Generalization Grid ({ps_grid['utterances']} test-clean, Unseen Intermediate Ratios)",
                  "| Attack | Bit ACC% (95% CI) | Full-Msg% |", "|---|---:|---:|"]
        for atk, val in sorted(ps_grid["attacks"].items()):
            lines.append(f"| `{atk}` | {fmt_acc(val)} | {val['perfect_messages_percent']:.2f}% |")

    # Table 4: Flexibility
    flex_rows = []
    for sec in ["0.5s", "1s", "5s", "10s"]:
        s = load_json(rroot / f"flexibility/length_{sec}/summary.json")
        if s:
            flex_rows.append((sec, s))
    if flex_rows:
        lines += ["", "## Table 4: Duration Flexibility (32-bit payload broadcast; 20 & 30 dB Gaussian Noise)",
                  "| Duration | Effective bps | Clean ACC% | Noise 20dB ACC% | Noise 30dB ACC% | SNR (dB) | WB-PESQ |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for sec, s in flex_rows:
            val_s = float(sec[:-1])
            lines.append(f"| {sec} | {32.0/val_s:g} | {s['attacks']['clean']['acc_percent']:.2f}% | "
                         f"{s['attacks']['noise_20']['acc_percent']:.2f}% | {s['attacks']['noise_30']['acc_percent']:.2f}% | "
                         f"{s['snr_db_mean']:.2f} | {s['pesq_wb16k_mean']:.3f} |")

    # Table 5: Efficiency
    if eff:
        lines += ["", "## Table 5: Efficiency Analysis (Batch 1, 1.0s @ 22.05 kHz)",
                  f"Hardware: `{eff['hardware']}`, precision: `{eff['precision']}`",
                  "| Module | Params (M) | Conv/Linear MACs (G) | 2xMAC FLOPs (G) | Wall ms | CUDA ms | Paper (M / G / ms) |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for mod, pref in [("encoder", "0.70 / 44.42 / 3.34"), ("decoder", "0.41 / 24.68 / 1.17")]:
            lines.append(f"| {mod.title()} | {eff['parameters'][mod]/1e6:.4f} | {eff[mod]['conv_linear_macs_g']:.2f} | "
                         f"{eff[mod]['conv_linear_2mac_gflops']:.2f} | {eff[mod]['wall_ms_mean']:.3f} | "
                         f"{eff[mod]['cuda_ms_mean']:.3f} | {pref} |")

    # Table 6: Distortion Ablation (matched v3 68k budget, paper_30_30_noise, identity passthrough)
    t6_full = load_json(rroot / "tbl6_full_test2620/summary.json")
    t6_notsm = load_json(rroot / "tbl6_no_tsm_test2620/summary.json")
    t6_nops = load_json(rroot / "tbl6_no_ps_test2620/summary.json")
    t6_proto = load_json(rroot / "tbl6_full_test2620/protocol.json")
    t6_step = int(t6_proto.get("training_step", 68000)) if t6_proto else 68000
    t6_tag = f"{t6_step // 1000}k"
    if t6_full and (t6_notsm or t6_nops):
        lines += ["", f"## Table 6: Distortion Layer Ablation (2,620 test-clean, {t6_tag} Budget, Identity-Passthrough; Note: Default@{t6_tag} predates multi-kernel update used in w/o TSM & w/o PS)",
                  f"| Attack / Metric | Default@{t6_tag} (Ours v3) | w/o TSM@{t6_tag} (Ours v3) | w/o PS@{t6_tag} (Ours v3) | Paper (Def / w/o TSM / w/o PS) |",
                  "|---|---:|---:|---:|---|"]
        s_t = f"{t6_notsm['snr_db_mean']:.2f}" if t6_notsm else "—"
        s_p = f"{t6_nops['snr_db_mean']:.2f}" if t6_nops else "—"
        p_t = f"{t6_notsm['pesq_wb16k_mean']:.3f}" if t6_notsm else "—"
        p_p = f"{t6_nops['pesq_wb16k_mean']:.3f}" if t6_nops else "—"
        lines.append(f"| SNR (dB) | {t6_full['snr_db_mean']:.2f} | {s_t} | {s_p} | — |")
        lines.append(f"| WB-PESQ | {t6_full['pesq_wb16k_mean']:.3f} | {p_t} | {p_p} | — |")
        for atk in ["clean", "jitter_100", "tsm_0.9", "tsm_1.1", "ps_0.9", "ps_1.1"]:
            v_f = f"{t6_full['attacks'][atk]['acc_percent']:.2f}%" if atk in t6_full["attacks"] else "—"
            v_t = f"{t6_notsm['attacks'][atk]['acc_percent']:.2f}%" if t6_notsm and atk in t6_notsm["attacks"] else "—"
            v_p = f"{t6_nops['attacks'][atk]['acc_percent']:.2f}%" if t6_nops and atk in t6_nops["attacks"] else "—"
            pr = paper["table6_acc_percent"].get(atk)
            p_str = f"{pr[0]:.2f} / {pr[1]:.2f} / {pr[2]:.2f}" if pr else "—"
            lines.append(f"| `{atk}` | {v_f} | {v_t} | {v_p} | {p_str} |")

    # Fig. 8: Capacity family
    cap_rows = [(b, load_json(rroot / f"cap_{b}_test2620/summary.json")) for b in (32, 64, 96)]
    if any(s for _, s in cap_rows):
        lines += ["", "## Fig. 8: Capacity Family (2,620 test-clean, Matched v2 BF16 8k+50k From-Scratch Budget)",
                  "| Capacity | Clean ACC% | Noise 20dB ACC% | Noise 30dB ACC% | SNR (dB) | WB-PESQ |",
                  "|---|---:|---:|---:|---:|---:|"]
        for b, s in cap_rows:
            if not s:
                continue
            lines.append(f"| {b} bps | {s['attacks']['clean']['acc_percent']:.2f}% | "
                         f"{s['attacks']['noise_20']['acc_percent']:.2f}% | {s['attacks']['noise_30']['acc_percent']:.2f}% | "
                         f"{s['snr_db_mean']:.2f} | {s['pesq_wb16k_mean']:.3f} |")

    Path(args.out_md).write_text("\n".join(lines) + "\n")
    Path(args.out_json).write_text(json.dumps({
        "primary": primary, "primary_protocol": primary_proto, "ps_grid": ps_grid,
        "baselines": {"fsvc": fsvc, "dear": dear},
        "flexibility": {sec: s for sec, s in flex_rows},
        "cropping_10s": load_json(rroot / "flexibility/cropping_10s/summary.json"),
        "cropping_1s": load_json(rroot / "flexibility/cropping_1s/summary.json"),
        "efficiency": eff, "offsets": offsets,
        "tbl6": {"budget_steps": t6_step, "full_58k": t6_full, "no_tsm_58k": t6_notsm, "no_ps_58k": t6_nops,
                 "full": t6_full, "no_tsm": t6_notsm, "no_ps": t6_nops},
        "capacity": {str(b): s for b, s in cap_rows if s},
    }, indent=2) + "\n")
    print("Wrote", args.out_md, "and", args.out_json)


if __name__ == "__main__":
    main()
