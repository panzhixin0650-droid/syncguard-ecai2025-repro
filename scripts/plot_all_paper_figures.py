"""Generate publication-grade SyncGuard Figures 4-9 from measured evaluation JSON/WAV artifacts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np


def plot_fig4_fig5(audio_dir, out_dir):
    import librosa
    import librosa.display
    import soundfile as sf
    orig_files = sorted(Path(audio_dir).glob("*_original.wav"))
    if not orig_files:
        return
    orig_path = orig_files[0]
    wm_path = orig_path.with_name(orig_path.name.replace("_original.wav", "_watermarked.wav"))
    orig, sr = sf.read(orig_path)
    wm, _ = sf.read(wm_path)
    diff = wm - orig
    t = np.arange(len(orig)) / sr

    # Figure 4: Waveform comparison (Original, Watermarked, Diff, Diff x10)
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 6.4), sharex=True, constrained_layout=True)
    ymax = max(np.max(np.abs(orig)), np.max(np.abs(wm))) * 1.1
    specs = [
        (orig, "#1f77b4", "(a) Original audio"),
        (wm, "#1f77b4", "(b) Watermarked audio"),
        (diff, "#d62728", "(c) Difference signal"),
        (diff * 10.0, "#d62728", "(d) Difference signal magnified 10 times"),
    ]
    for ax, (sig, col, title) in zip(axes, specs):
        ax.plot(t, sig, color=col, linewidth=0.6)
        ax.set_ylim(-ymax, ymax)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out_dir / "fig4_waveform.png", dpi=220)
    fig.savefig(out_dir / "fig4_waveform.pdf")
    plt.close(fig)

    # Figure 5: Log-frequency spectrogram (Original, Watermarked, Magnitude Change dB)
    from scipy import signal as sp_signal
    freqs, times, s_orig = sp_signal.stft(orig, fs=sr, window="hann", nperseg=1024, noverlap=768, nfft=1024)
    _, _, s_wm = sp_signal.stft(wm, fs=sr, window="hann", nperseg=1024, noverlap=768, nfft=1024)
    ref = max(float(np.abs(s_orig).max()), 1e-10)
    db_orig = 20.0 * np.log10(np.maximum(np.abs(s_orig) / ref, 1e-5))
    db_wm = 20.0 * np.log10(np.maximum(np.abs(s_wm) / ref, 1e-5))
    db_diff = db_wm - db_orig
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharey=True, constrained_layout=True)
    for ax, db, title in [(axes[0], db_orig, "Original spectrogram"), (axes[1], db_wm, "Watermarked spectrogram")]:
        m = ax.pcolormesh(times, freqs / 1000.0, db, shading="auto", cmap="magma", vmin=-80, vmax=0)
        ax.set(yscale="log", ylim=(0.05, sr / 2000.0), xlabel="Time (s)", title=title)
    axes[0].set_ylabel("Frequency (kHz)")
    fig.colorbar(m, ax=axes[1], format="%+2.0f dB")
    m2 = axes[2].pcolormesh(times, freqs / 1000.0, db_diff, shading="auto", cmap="RdBu_r", vmin=-12, vmax=12)
    axes[2].set(yscale="log", ylim=(0.05, sr / 2000.0), xlabel="Time (s)", title="Magnitude change (WM − Orig)")
    fig.colorbar(m2, ax=axes[2], format="%+2.0f dB")
    fig.savefig(out_dir / "fig5_spectrogram.png", dpi=220)
    fig.savefig(out_dir / "fig5_spectrogram.pdf")
    plt.close(fig)


def plot_fig6_cropping(flex_dir, out_dir):
    styles = [("end", "Cropping behind", "#1f77b4", "-"),
              ("middle", "Cropping middle", "#2ca02c", "--"),
              ("start", "Cropping front", "#d62728", "-.")]
    for tag, fname, use_inset in [("cropping_10s", "fig6_cropping", True), ("cropping_1s", "fig6_cropping_1s", False)]:
        p = Path(flex_dir) / tag / "summary.json"
        if not p.exists():
            continue
        summary = json.loads(p.read_text())
        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        all_curves, min_y = [], 1.0
        for pos, label, col, ls in styles:
            pts = sorted([(100.0 * float(k.split("_")[1]), v["acc_percent"] / 100.0)
                          for k, v in summary["attacks"].items() if k.startswith("crop_") and k.endswith("_" + pos)])
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            if ys:
                min_y = min(min_y, min(ys))
            ax.plot(xs, ys, ls, color=col, linewidth=1.8, marker="o", markersize=3.5, label=label)
            all_curves.append((xs, ys, col, ls))
        ylo = max(0.45, min(0.94, min_y - 0.02))
        ax.set(xlabel="Cropping Ratio (%)", ylabel="ACC", xlim=(8, 100 if use_inset else 88), ylim=(ylo, 1.006))
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left")
        if use_inset:
            axins = ax.inset_axes([0.38, 0.20, 0.44, 0.48])
            hi_ys = [y for xs, ys, _, _ in all_curves for x, y in zip(xs, ys) if x >= 90]
            ylo_in = max(0.45, min(0.94, (min(hi_ys) - 0.015) if hi_ys else 0.94))
            for xs, ys, col, ls in all_curves:
                axins.plot(xs, ys, ls, color=col, linewidth=1.4, marker="o", markersize=2.5)
            axins.set(xlim=(89.5, 98.5), ylim=(ylo_in, 1.003), title="Zoom: 90%–98%")
            axins.title.set_fontsize(9)
            axins.grid(alpha=0.2)
        fig.savefig(out_dir / f"{fname}.png", dpi=220)
        fig.savefig(out_dir / f"{fname}.pdf")
        plt.close(fig)


def plot_fig7_offsets(offset_summary_path, out_dir):
    p = Path(offset_summary_path)
    if not p.exists():
        return
    s = json.loads(p.read_text())
    offs = sorted([(float(k), v) for k, v in s["offsets"].items()])
    xs = [o[0] for o in offs]
    pay = [o[1].get("payload_bit_acc_percent", o[1]["acc_percent"]) / 100.0 for o in offs]
    pat = [o[1].get("pattern_bit_acc_percent", o[1]["acc_percent"]) / 100.0 for o in offs]
    exact = [o[1].get("pattern_exact_match_percent", 0.0) / 100.0 for o in offs]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.plot(xs, pay, "o-", color="#1f77b4", markersize=4, linewidth=1.6, label="Payload bit ACC")
    ax.plot(xs, pat, "--", color="#d62728", linewidth=1.6, label="Pattern bit ACC")
    ax.plot(xs, exact, ":", color="#2ca02c", linewidth=1.4, label="Exact 8-bit pattern match")
    ax.axvline(-0.5, color="gray", linestyle="--", alpha=0.4)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.4)
    ax.set(xlabel="Time Offset (s)", ylabel="ACC", ylim=(0.50, 1.02),
           title=f"Sliding-window Offset (clean MAD={s['clean_mean_abs_dev_from_0.5']:.3f}, FP={s['clean_pattern_fp_percent']:.2f}%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center")
    fig.savefig(out_dir / "fig7_offsets.png", dpi=220)
    fig.savefig(out_dir / "fig7_offsets.pdf")
    plt.close(fig)


def plot_fig8_capacity(cap_dirs, out_dir, noise_attack="noise_20"):
    labels, accs, snrs, pesqs = [], [], [], []
    for bits, folder in sorted(cap_dirs.items()):
        p = Path(folder)
        if not (p / "summary.json").exists():
            raise FileNotFoundError(f"Missing summary.json in {p}")
        rank_files = sorted(p.glob("rank*.jsonl"))
        compact = p / "per_utterance_metrics.json"
        if rank_files:
            rows = [json.loads(line) for f in rank_files for line in f.read_text().splitlines() if line.strip()]
            acc_vals = [r["attacks"][noise_attack]["correct"] / r["attacks"][noise_attack]["total"] for r in rows]
            snr_vals = [r["quality"]["snr_db"] for r in rows]
            pesq_vals = [r["quality"]["pesq_wb16k"] for r in rows if r["quality"]["pesq_wb16k"] is not None]
        elif compact.exists():
            data = json.loads(compact.read_text())
            acc_vals = data["attacks"][noise_attack]
            snr_vals = data["snr_db"]
            pesq_vals = [v for v in data["pesq_wb16k"] if v is not None]
        else:
            raise FileNotFoundError(
                f"No per-utterance records (rank*.jsonl or per_utterance_metrics.json) in {p}; refusing to overwrite Fig. 8"
            )
        if not acc_vals or not snr_vals or not pesq_vals:
            raise ValueError(f"Empty Fig. 8 boxplot input for {bits} bps in {p}; refusing to overwrite Fig. 8")
        labels.append(f"{bits}bps")
        accs.append(acc_vals)
        snrs.append(snr_vals)
        pesqs.append(pesq_vals)
    if not labels:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), constrained_layout=True)
    for ax, data, title, ylabel in zip(axes, [accs, snrs, pesqs],
                                       [f"ACC ({noise_attack})", "SNR (dB)", "PESQ (WB16k)"],
                                       ["Bit Accuracy", "SNR (dB)", "PESQ"]):
        ax.boxplot(data, tick_labels=labels, showmeans=True)
        ax.set(title=title, xlabel="Watermark Bits", ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / f"fig8_capacity_{noise_attack}.png", dpi=220)
    fig.savefig(out_dir / f"fig8_capacity_{noise_attack}.pdf")
    plt.close(fig)


def plot_fig9_structure(struct_dirs, out_dir):
    if not struct_dirs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    styles = [("Default", "#d62728", "o"), ("w/o DG", "#1f77b4", "*"),
              ("w/o DR", "#2ca02c", "^"), ("w/o DG-DR", "#ff7f0e", "s")]
    for label, col, mk in styles:
        folder = struct_dirs.get(label)
        if not folder or not (Path(folder) / "train.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (Path(folder) / "train.jsonl").read_text().splitlines() if line]
        rows = [r for r in rows if r["stage"] == 1 and r["epoch"] <= 10.05]
        # Aggregate per integer epoch 1..10 cleanly (matching Fig. 9 x-axis 1..10)
        ep_x, ep_msg, ep_acc = [], [], []
        for ep in range(1, 11):
            sub = [r for r in rows if ep - 1.0 < r["epoch"] <= ep + 0.05]
            if sub:
                ep_x.append(ep)
                ep_msg.append(float(np.mean([r["message_mse"] for r in sub])))
                ep_acc.append(float(np.mean([r["acc"] * 100.0 for r in sub])))
        axes[0].plot(ep_x, ep_msg, marker=mk, color=col, linewidth=1.6, label=f"Msg MSE ({label})")
        axes[1].plot(ep_x, ep_acc, marker=mk, color=col, linewidth=1.6, label=f"ACC ({label})")
    axes[0].set(xlabel="Epoch", ylabel="Message MSE Loss", title="Fig. 9: Stage-1 Message Loss vs Epoch")
    axes[1].set(xlabel="Epoch", ylabel="Training Bit Accuracy (%)", title="Stage-1 Bit Accuracy vs Epoch", ylim=(45, 102))
    for ax in axes:
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(out_dir / "fig9_structure.png", dpi=220)
    fig.savefig(out_dir / "fig9_structure.pdf")
    plt.close(fig)


def plot_ps_generalization(ps_grid_summary, out_dir):
    p = Path(ps_grid_summary)
    if not p.exists():
        return
    s = json.loads(p.read_text())
    pts = sorted([(float(k.split("_")[1]), v["acc_percent"]) for k, v in s["attacks"].items() if k.startswith("ps_")])
    if not pts:
        return
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(xs, ys, "o-", color="#1f77b4", linewidth=2.0, markersize=5, label="SyncGuard v3 (Continuous PS, Paper-Aligned)")
    ax.axhline(95.0, color="gray", linestyle=":", alpha=0.5)
    for x, y in zip(xs, ys):
        dy = -14 if abs(x - 0.99) < 1e-4 or abs(x - 1.01) < 1e-4 else 7
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8)
    ax.set(xlabel="Pitch-Shift Ratio", ylabel="Bit Accuracy (%)", ylim=(50, 103),
           title="Continuous Pitch-Shift Generalization Across Intermediate Ratios (test-clean)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center")
    fig.savefig(out_dir / "fig_ps_generalization.png", dpi=220)
    fig.savefig(out_dir / "fig_ps_generalization.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary-audio")
    ap.add_argument("--flex-dir")
    ap.add_argument("--offset-summary")
    ap.add_argument("--ps-grid")
    ap.add_argument("--cap-32")
    ap.add_argument("--cap-64")
    ap.add_argument("--cap-96")
    ap.add_argument("--struct-default")
    ap.add_argument("--struct-no-dg")
    ap.add_argument("--struct-no-dr")
    ap.add_argument("--struct-no-dr-dg")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.primary_audio:
        plot_fig4_fig5(args.primary_audio, out)
    if args.flex_dir:
        plot_fig6_cropping(args.flex_dir, out)
    if args.offset_summary:
        plot_fig7_offsets(args.offset_summary, out)
    if args.ps_grid:
        plot_ps_generalization(args.ps_grid, out)
    caps = {k: v for k, v in [(32, args.cap_32), (64, args.cap_64), (96, args.cap_96)] if v}
    if caps:
        plot_fig8_capacity(caps, out, "noise_20")
        plot_fig8_capacity(caps, out, "noise_30")
        plot_fig8_capacity(caps, out, "clean")
    structs = {k: v for k, v in [
        ("Default", args.struct_default), ("w/o DG", args.struct_no_dg),
        ("w/o DR", args.struct_no_dr), ("w/o DG-DR", args.struct_no_dr_dg),
    ] if v}
    if structs:
        plot_fig9_structure(structs, out)
    print("Generated figures in", out, flush=True)


if __name__ == "__main__":
    main()
