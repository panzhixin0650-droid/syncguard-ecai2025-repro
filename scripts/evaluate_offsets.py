"""Clean Fig. 7 sliding-window offset & clean-carrier false-positive evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from syncguard.data import SpeechDataset, fixed_message, file_sha256
from syncguard.model import SyncGuard, checkpoint_model_config
from syncguard.runtime import resolve_precision, configure_precision, autocast_for_precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--precision", choices=["float32", "tf32", "bfloat16"])
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=["dev-clean", "test-clean"], default="test-clean")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--placement", choices=["random", "center"], default="random")
    ap.add_argument("--max-offset", type=float, default=0.80)
    ap.add_argument("--pattern", default="10101100")
    args = ap.parse_args()
    offset_steps = round(args.max_offset / 0.05)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    if world > 1:
        dist.init_process_group("nccl")
    ckpt_path = Path(args.checkpoint)
    digest = file_sha256(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    precision = resolve_precision(state, args.precision)
    configure_precision(precision)
    model = SyncGuard(**checkpoint_model_config(state)).to(device).eval()
    model.load_state_dict(state["model"])
    dataset = SpeechDataset(ROOT / f"data/{args.split}.jsonl", seconds=3.0, limit=(args.limit or None),
                            seed=args.seed, min_original_seconds=10.0)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    offsets = list(range(-offset_steps, offset_steps + 1))
    ins_min = round(args.max_offset * 22050)
    ins_max = 2 * 22050 - ins_min
    indices = [i for i in range(len(dataset)) if i % world == rank]
    loader = DataLoader(Subset(dataset, indices), batch_size=8, num_workers=2)
    pat_len = len(args.pattern)
    pat_t = torch.tensor([int(b) for b in args.pattern], device=device) if pat_len else None

    with (out / f"rank{rank}.jsonl").open("w") as stream, torch.inference_mode():
        for batch in loader:
            wave = batch["wave"].to(device)
            gains = batch["gain"].to(device, dtype=torch.float32)
            msgs = torch.stack([fixed_message(i, model.config["bits"], args.seed) for i in batch["id"]]).to(device)
            if pat_len:
                msgs[:, :pat_len] = pat_t
            starts = []
            for i in batch["id"]:
                if args.placement == "center":
                    starts.append(22050)
                else:
                    d = hashlib.sha256(f"{args.seed}:{i}:insertion".encode()).digest()
                    r = np.random.default_rng(int.from_bytes(d[:8], "little"))
                    starts.append(int(r.integers(ins_min, ins_max + 1)))
            st_t = torch.tensor(starts, device=device)[:, None]
            reg_idx = st_t + torch.arange(22050, device=device)[None]
            composite = (wave / gains[:, None]).clone()
            with autocast_for_precision(precision):
                sub = wave.gather(1, reg_idx)
                sub_gain = 0.95 / sub.abs().amax(-1).clamp_min(1e-5)
                marked_nat = model.encoder(sub * sub_gain[:, None], msgs) / (gains * sub_gain)[:, None]
                composite.scatter_(1, reg_idx, marked_nat)
                # Clean-carrier diagnostic on unwatermarked center 1s
                clean_dec = model.decoder((wave / gains[:, None])[:, 22050:44100])
            clean_abs_dev = (clean_dec - 0.5).abs().mean(-1).cpu().tolist()
            clean_pat_fp = (((clean_dec[:, :pat_len] >= 0.5) == pat_t.bool()).all(-1).cpu().tolist()
                            if pat_len else [False] * len(starts))
            recs = [{"id": i, "embedded_start": int(s), "clean_abs_dev": float(dv),
                     "clean_pat_fp": bool(fp), "offsets": {}}
                    for i, s, dv, fp in zip(batch["id"], starts, clean_abs_dev, clean_pat_fp)]
            for off in offsets:
                ext_idx = reg_idx + round(off * 0.05 * 22050)
                with autocast_for_precision(precision):
                    dec = model.decoder(composite.gather(1, ext_idx))
                matches = ((dec >= 0.5) == msgs.bool()).cpu()
                for rec, mrow in zip(recs, matches):
                    entry = {"correct": int(mrow.sum()), "total": model.config["bits"]}
                    if pat_len:
                        entry.update(
                            pat_correct=int(mrow[:pat_len].sum()), pat_total=pat_len,
                            pat_exact=bool(mrow[:pat_len].all()),
                            pay_correct=int(mrow[pat_len:].sum()), pay_total=model.config["bits"] - pat_len,
                        )
                    rec["offsets"][f"{off * 0.05:.2f}"] = entry
            for rec in recs:
                stream.write(json.dumps(rec) + "\n")
    if world > 1:
        dist.barrier()
    if rank == 0:
        rows = [json.loads(line) for p in sorted(out.glob("rank*.jsonl")) for line in p.read_text().splitlines() if line]
        measures = {}
        for off in offsets:
            k = f"{off * 0.05:.2f}"
            c = sum(r["offsets"][k]["correct"] for r in rows)
            t = sum(r["offsets"][k]["total"] for r in rows)
            m = {"acc_percent": 100.0 * c / t}
            if pat_len:
                pc = sum(r["offsets"][k]["pat_correct"] for r in rows)
                pt = sum(r["offsets"][k]["pat_total"] for r in rows)
                yc = sum(r["offsets"][k]["pay_correct"] for r in rows)
                yt = sum(r["offsets"][k]["pay_total"] for r in rows)
                m["pattern_bit_acc_percent"] = 100.0 * pc / pt
                m["payload_bit_acc_percent"] = 100.0 * yc / yt
                m["pattern_exact_match_percent"] = 100.0 * sum(r["offsets"][k]["pat_exact"] for r in rows) / len(rows)
            measures[k] = m
        summary = {
            "checkpoint": str(ckpt_path), "checkpoint_sha256": digest, "split": args.split,
            "manifest_sha256": dataset.manifest_sha256, "eval_code_sha256": file_sha256(Path(__file__)),
            "utterances": len(rows), "pattern": args.pattern, "placement": args.placement,
            "clean_mean_abs_dev_from_0.5": float(np.mean([r["clean_abs_dev"] for r in rows])),
            "clean_pattern_fp_percent": 100.0 * sum(r["clean_pat_fp"] for r in rows) / len(rows),
            "offsets": measures, "created_at": time.time(),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
