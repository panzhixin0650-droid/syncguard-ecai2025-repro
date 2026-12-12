"""Deterministic sharded evaluation with manifest hashing and per-attack ID verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
numba_cache = ROOT / ".cache" / "numba" / f"rank{os.environ.get('LOCAL_RANK', '0')}_pid{os.getpid()}"
numba_cache.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(numba_cache)
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from syncguard.data import SpeechDataset, fixed_message, file_sha256
from syncguard.evaluation import ATTACKS, attack_numpy, quality_numpy
from syncguard.model import SyncGuard, checkpoint_model_config
from syncguard.runtime import resolve_precision, configure_precision, autocast_for_precision


def aggregate(output, expected_ids, attacks):
    rows = []
    for path in sorted(output.glob("rank*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate utterance IDs in evaluation results")
    expected_set = set(expected_ids)
    actual_set = set(by_id)
    if not actual_set.issubset(expected_set):
        raise ValueError("Unexpected utterance IDs outside manifest")
    rows = list(by_id.values())
    metrics = {}
    all_attacks_complete = True
    for attack in attacks:
        records = [row["attacks"][attack] for row in rows if attack in row["attacks"]]
        if len(records) != len(expected_ids):
            all_attacks_complete = False
        total = sum(r["total"] for r in records)
        correct = sum(r["correct"] for r in records)
        metrics[attack] = {
            "acc_percent": 100.0 * correct / total if total else None,
            "correct_bits": correct, "total_bits": total, "utterances": len(records),
            "perfect_messages_percent": 100.0 * sum(r["correct"] == r["total"] for r in records) / len(records) if records else None,
        }
    snrs = [row["quality"]["snr_db"] for row in rows]
    pesqs = [row["quality"]["pesq_wb16k"] for row in rows if row["quality"]["pesq_wb16k"] is not None]
    summary = {
        "utterances": len(rows), "expected_utterances": len(expected_ids),
        "complete": (actual_set == expected_set) and all_attacks_complete,
        "snr_db_mean": float(np.mean(snrs)) if snrs else None,
        "snr_db_std": float(np.std(snrs)) if snrs else None,
        "pesq_wb16k_mean": float(np.mean(pesqs)) if pesqs else None,
        "pesq_valid": len(pesqs), "pesq_failed": len(rows) - len(pesqs),
        "attacks": metrics, "created_at": time.time(),
    }
    for mode in ["nb16k", "nb8k"]:
        values = [r["quality"].get("pesq_" + mode) for r in rows]
        valid = [v for v in values if v is not None]
        summary["pesq_" + mode + "_mean"] = float(np.mean(valid)) if valid else None
        summary["pesq_" + mode + "_valid"] = len(valid)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["syncguard", "fsvc", "dear"], default="syncguard")
    ap.add_argument("--checkpoint")
    ap.add_argument("--precision", choices=["float32", "tf32", "bfloat16"])
    ap.add_argument("--fsvc-alpha", type=float, default=3.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", default="test-clean", choices=["dev-clean", "test-clean"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--min-original-seconds", type=float, default=0.0)
    ap.add_argument("--max-seconds", type=int, default=7200)
    ap.add_argument("--attacks", nargs="+", default=["all"])
    ap.add_argument("--backend", default="librosa1024", choices=["librosa", "librosa1024", "ffmpeg"])
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--message-policy", choices=["per_utterance", "fixed"], default="per_utterance")
    ap.add_argument("--save-audio", type=int, default=8)
    args = ap.parse_args()
    began = time.time()
    deadline = began + args.max_seconds
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda", local_rank)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    attacks = ATTACKS if args.attacks == ["all"] else args.attacks
    provenance, parameter_averaging = None, None
    if args.method == "syncguard":
        if not args.checkpoint:
            raise ValueError("SyncGuard evaluation requires --checkpoint")
        checkpoint = Path(args.checkpoint)
        digest = file_sha256(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        precision = resolve_precision(state, args.precision)
        model = SyncGuard(**checkpoint_model_config(state)).to(device).eval()
        model.load_state_dict(state["model"])
        training_step = state["step"]
        parameter_averaging = state.get("parameter_averaging")
    elif args.method == "dear":
        from baselines.dear import DearModel
        checkpoint = Path(args.checkpoint)
        digest = file_sha256(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        precision = resolve_precision(state, args.precision)
        model = DearModel(**state["model_config"]).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        training_step = state["step"]
        provenance = state.get("baseline_provenance")
    else:
        from baselines.fsvc import FsvcAdapter
        precision = "float32"
        model = FsvcAdapter(bits=32, alpha=args.fsvc_alpha)
        checkpoint = "third_party/fsvc/fsvc_watermarking.py"
        digest, provenance, training_step = model.digest, model.provenance, None
    configure_precision(precision)
    use_norm = model.config.get("input_normalize", True) if args.method == "syncguard" else True
    dataset = SpeechDataset(
        ROOT / f"data/{args.split}.jsonl", seconds=args.seconds, training=False,
        limit=args.limit, seed=args.seed, normalize=use_norm,
        min_original_seconds=args.min_original_seconds,
    )
    expected_ids = [row["id"] for row in dataset.rows]
    metadata = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "training_step": training_step,
        "method": args.method, "baseline_provenance": provenance,
        "inference_precision": precision if args.method in ("syncguard", "dear") else "baseline_native",
        "parameter_averaging": parameter_averaging, "model_config": model.config,
        "split": args.split, "manifest_sha256": dataset.manifest_sha256,
        "eval_code_sha256": file_sha256(Path(__file__)),
        "segment_seconds": args.seconds, "minimum_original_seconds": args.min_original_seconds,
        "bits_per_segment": model.config["bits"], "message_policy": args.message_policy,
        "payload_bps": model.config["bits"] / args.seconds if args.seconds else None,
        "seed": args.seed, "attacks": attacks, "backend": args.backend,
        "utterances": len(dataset), "created_at": began,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        for key in [
            "method", "checkpoint_sha256", "manifest_sha256", "eval_code_sha256",
            "inference_precision", "message_policy", "bits_per_segment",
            "split", "segment_seconds", "minimum_original_seconds",
            "seed", "attacks", "backend", "utterances",
        ]:
            if old.get(key) != metadata.get(key):
                raise ValueError(f"Protocol mismatch on {key}: existing={old.get(key)!r} vs requested={metadata.get(key)!r}")
    elif rank == 0:
        protocol_path.write_text(json.dumps(metadata, indent=2) + "\n")
    if world > 1:
        dist.barrier()
    completed = set()
    for path in output.glob("rank*.jsonl"):
        completed.update(json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip())
    indices = [i for i, row in enumerate(dataset.rows) if i % world == rank and row["id"] not in completed]
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=2, pin_memory=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    if args.backend.startswith("librosa") and any(a.startswith(("tsm", "ps")) for a in attacks):
        attack_numpy(np.sin(np.arange(22050, dtype=np.float32) * 0.1) * 0.1, "tsm_0.9", backend=args.backend)
    processed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (output / f"rank{rank}.jsonl").open("a") as stream:
        for batch in loader:
            ids = batch["id"]
            wave = batch["wave"].to(device, non_blocking=True)
            msgs = torch.stack([fixed_message(
                "paper-fixed-message" if args.message_policy == "fixed" else i,
                model.config["bits"], args.seed
            ) for i in ids]).to(device)
            with torch.inference_mode(), autocast_for_precision(precision):
                marked = model.encoder(wave, msgs)
            gains = batch["gain"].numpy().astype(np.float32)
            originals = wave.cpu().numpy() / gains[:, None]
            encoded = marked.cpu().numpy() / gains[:, None]
            qualities = list(pool.map(lambda p: quality_numpy(*p), zip(originals, encoded)))
            records = [{"id": i, "start_sample": int(st), "samples": len(orig),
                        "message": m.int().tolist(), "quality": q, "attacks": {}}
                       for i, st, orig, m, q in zip(ids, batch["start"], originals, msgs.cpu(), qualities)]
            for attack in attacks:
                distorted = list(pool.map(lambda it: attack_numpy(it[0], attack, it[1], args.seed, args.backend),
                                          zip(encoded, ids)))
                lengths = [len(x) for x in distorted]
                with torch.inference_mode(), autocast_for_precision(precision):
                    if len(set(lengths)) == 1:
                        decoded = model.decoder(torch.from_numpy(np.stack(distorted)).to(device))
                    else:
                        decoded = torch.cat([model.decoder(torch.from_numpy(x)[None].to(device)) for x in distorted])
                preds = decoded >= 0.5
                correct = (preds == msgs.bool()).sum(-1).cpu().tolist()
                for rec, cnt, pred, ln in zip(records, correct, preds.cpu(), lengths):
                    rec["attacks"][attack] = {"correct": cnt, "total": model.config["bits"],
                                              "decoded": pred.int().tolist(), "samples": ln}
            for rec, orig, enc in zip(records, originals, encoded):
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
                if processed < args.save_audio and rank == 0:
                    import soundfile as sf
                    sf.write(audio_dir / f"{rec['id']}_original.wav", orig, 22050, subtype="FLOAT")
                    sf.write(audio_dir / f"{rec['id']}_watermarked.wav", enc, 22050, subtype="FLOAT")
                processed += 1
            stream.flush()
            if time.time() >= deadline:
                break
    if world > 1:
        dist.barrier()
    if rank == 0:
        aggregate(output, expected_ids, attacks)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
