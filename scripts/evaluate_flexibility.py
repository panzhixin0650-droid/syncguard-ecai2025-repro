"""Clean Table 4 (0.5/1/5/10s) and Fig. 6 (10%-98% front/middle/behind cropping) evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_eval(ckpt, out_dir, split, limit, seconds, attacks, nproc=8, precision=None, port=29580):
    summary = out_dir / "summary.json"
    proto_path = out_dir / "protocol.json"
    if summary.exists() and proto_path.exists():
        s_obj = json.loads(summary.read_text())
        p_obj = json.loads(proto_path.read_text())
        prec_ok = (precision is None) or (p_obj.get("inference_precision") == precision)
        lim_ok = (not limit) or (p_obj.get("utterances") == limit)
        if (s_obj.get("complete")
                and p_obj.get("checkpoint_sha256") == _sha256(ckpt)
                and p_obj.get("split") == split
                and float(p_obj.get("segment_seconds", -1)) == float(seconds)
                and float(p_obj.get("minimum_original_seconds", -1)) == 10.0
                and p_obj.get("attacks") == list(attacks)
                and p_obj.get("eval_code_sha256") == _sha256(ROOT / "evaluate.py")
                and prec_ok and lim_ok):
            print(f"SKIP complete verified {out_dir}", flush=True)
            return
        raise ValueError(f"Existing output {out_dir} does not match requested checkpoint/protocol; remove or use a new output dir")
    bs = 8 if seconds <= 1.0 else 2
    cmd = [
        "torchrun", "--standalone", f"--nproc_per_node={nproc}", f"--master_port={port}", "--",
        str(ROOT / "evaluate.py"),
        "--checkpoint", str(ckpt), "--output", str(out_dir),
        "--split", split,
        "--seconds", str(seconds), "--min-original-seconds", "10",
        "--batch-size", str(bs), "--save-audio", "2",
        "--attacks", *attacks,
    ]
    if limit and limit > 0:
        cmd += ["--limit", str(limit)]
    if precision:
        cmd += ["--precision", precision]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=["dev-clean", "test-clean"], default="test-clean")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--precision", choices=["float32", "tf32", "bfloat16"])
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "checkpoint": str(args.checkpoint), "split": args.split, "limit": args.limit,
        "lengths": [0.5, 1.0, 5.0, 10.0], "noise_snrs": [20, 30],
        "crop_10s_ratios": [0.1, 0.2, 0.4, 0.6, 0.75, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98],
        "crop_1s_ratios": [0.1, 0.2, 0.4, 0.6, 0.75, 0.85],
        "created_at": time.time(),
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for sec in plan["lengths"]:
        run_eval(args.checkpoint, out / f"length_{sec:g}s", args.split, args.limit, sec,
                 ["clean", "noise_20", "noise_30"], nproc=args.nproc, precision=args.precision)
    crop10 = [f"crop_{r}_{pos}" for pos in ("start", "middle", "end") for r in plan["crop_10s_ratios"]]
    run_eval(args.checkpoint, out / "cropping_10s", args.split, args.limit, 10.0,
             ["clean", *crop10], nproc=args.nproc, precision=args.precision)
    crop1 = [f"crop_{r}_{pos}" for pos in ("start", "middle", "end") for r in plan["crop_1s_ratios"]]
    run_eval(args.checkpoint, out / "cropping_1s", args.split, args.limit, 1.0,
             ["clean", *crop1], nproc=args.nproc, precision=args.precision)
    print("Flexibility & cropping evaluation complete:", out, flush=True)


if __name__ == "__main__":
    main()
