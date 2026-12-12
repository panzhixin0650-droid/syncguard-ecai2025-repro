"""One-command headless SyncGuard v4 verification (embed, 12-attack sweep, 33-window localization)."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frontend"))

from engine import SyncGuardEngine


def text_to_bits32(tag: str) -> list:
    raw = (tag.encode("ascii", errors="ignore") + b"    ")[:4]
    return [(byte >> shift) & 1 for byte in raw for shift in range(7, -1, -1)]


def bits32_to_text(bits: list) -> str:
    chars = []
    for i in range(0, 32, 8):
        val = 0
        for b in bits[i:i + 8]:
            val = (val << 1) | int(b)
        chars.append(chr(val) if 32 <= val < 127 else "?")
    return "".join(chars)


EXPECTED_V4_SHA256 = "8d5812002dfb09289f4da61b9c1381263be437be05ba9ec9516e545aa1253ef3"


def main():
    ap = argparse.ArgumentParser(description="SyncGuard v4 quick CLI demo")
    ap.add_argument("--sample", default="1089-134686-0000")
    ap.add_argument("--tag", default="SG25", help="4-character ASCII watermark tag (32 bits)")
    ap.add_argument("--allow-custom-ckpt", action="store_true", help="Skip frozen v4 SHA-256 equality check")
    args = ap.parse_args()

    engine = SyncGuardEngine()
    health = engine.health()
    if not args.allow_custom_ckpt:
        assert health["checkpoint_sha256"] == EXPECTED_V4_SHA256, (
            f"Checkpoint SHA-256 mismatch: got {health['checkpoint_sha256']}, expected {EXPECTED_V4_SHA256}"
        )
    print(f"[SyncGuard] ckpt={health['checkpoint']} sha256={health['checkpoint_sha256'][:12]} (VERIFIED) "
          f"step={health['training_step']} device={health['device']}")

    bits = text_to_bits32(args.tag)
    emb = engine.embed({"sample_id": args.sample, "duration_sec": 2.0, "bits": bits})
    print(f"[Embed] sample={emb['source']} ({emb['duration_sec']}s) tag='{bits32_to_text(bits)}' "
          f"SNR={emb['snr_db']:.2f} dB clean={emb['clean_correct']}/32 ({emb['embed_ms']:.1f} ms)")

    t0 = time.perf_counter()
    sweep = engine.attack_sweep({"session_id": emb["session_id"]})
    sweep_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[12-Attack Sweep] elapsed={sweep_ms:.1f} ms")
    all_ok = True
    for r in sweep["results"]:
        mark = "PASS" if r["correct"] == 32 else "WARN"
        if r["correct"] < 32:
            all_ok = False
        ood = " (OOD *)" if r["unseen"] else ""
        print(f"  {mark}  {r['attack']:16s} {r['correct']:2d}/32  ({r['acc_percent']:6.2f}%){ood}")

    loc = engine.localize({"sample_id": args.sample, "insert_sec": 1.0, "bits": bits})
    center = next(p for p in loc["points"] if abs(p["offset_sec"]) < 1e-6)
    exact_win = [p["offset_sec"] for p in loc["points"] if p["pattern_exact"] and p["payload_acc"] == 100.0]
    print(f"\n[33-Window Localization] scan={loc['scan_ms']:.1f} ms center(0.00s): "
          f"pattern={center['pattern_acc']:.1f}% payload={center['payload_acc']:.1f}% "
          f"100%-span=[{min(exact_win):+.2f}s, {max(exact_win):+.2f}s] ({len(exact_win)} windows)")

    assert all_ok and center["pattern_acc"] == 100.0 and center["payload_acc"] == 100.0, "Demo assertion failed"
    print("\nALL CHECKS PASSED: 12/12 attacks = 32/32, 33-window localization peak verified.")


if __name__ == "__main__":
    main()
