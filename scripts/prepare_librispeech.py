"""Prepare LibriSpeech split (.flac/.wav) into 22.05 kHz float32 .npy + JSONL manifest."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
TARGET_SR = 22050


def main():
    ap = argparse.ArgumentParser(description="Convert LibriSpeech split to 22.05 kHz .npy + JSONL manifest")
    ap.add_argument("--librispeech-dir", required=True, help="Path to split dir, e.g. /data/LibriSpeech/test-clean")
    ap.add_argument("--split", required=True, choices=["train-clean-100", "dev-clean", "test-clean"])
    args = ap.parse_args()

    src_dir = Path(args.librispeech_dir).resolve()
    out_audio_dir = ROOT / "data" / "wav22k" / args.split
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / f"{args.split}.jsonl"

    files = sorted(list(src_dir.rglob("*.flac")) + list(src_dir.rglob("*.wav")))
    if not files:
        raise SystemExit(f"No .flac/.wav files found under {src_dir}")

    rows = []
    for p in files:
        wave, sr = sf.read(p, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=-1)
        if sr != TARGET_SR:
            g = np.gcd(sr, TARGET_SR)
            wave = signal.resample_poly(wave, TARGET_SR // g, sr // g).astype(np.float32)
        utt_id = p.stem
        rel_npy = Path("data") / "wav22k" / args.split / f"{utt_id}.npy"
        np.save(ROOT / rel_npy, wave.astype(np.float32))
        rows.append({"id": utt_id, "path": rel_npy.as_posix(), "samples": int(len(wave)), "sr": TARGET_SR})

    manifest_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"[prepare] wrote {len(rows)} utterances -> {manifest_path}")


if __name__ == "__main__":
    main()
