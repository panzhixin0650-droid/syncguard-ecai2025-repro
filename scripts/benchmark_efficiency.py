"""Clean Table 5 efficiency benchmark (params, Conv/Linear MACs & FLOPs, GPU latency)."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]
import torch
from torch import nn

from syncguard.data import SpeechDataset, fixed_message, file_sha256
from syncguard.model import SyncGuard, checkpoint_model_config
from syncguard.runtime import resolve_precision, configure_precision, autocast_for_precision


def count_macs(module, op):
    rows, hooks = [], []
    def hook(name):
        def rec(layer, inputs, output):
            if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
                k = 1
                for s in layer.kernel_size:
                    k *= s
                macs = output.numel() * layer.in_channels // layer.groups * k
            else:
                macs = output.numel() * layer.in_features
            rows.append({"layer": name, "macs": macs})
        return rec
    for name, layer in module.named_modules():
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(hook(name)))
    try:
        op()
    finally:
        for h in hooks:
            h.remove()
    total = sum(r["macs"] for r in rows)
    return {"conv_linear_macs_g": total / 1e9, "conv_linear_2mac_gflops": 2 * total / 1e9}


def time_op(op, warmup=20, reps=100):
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    wall, cuda_ms = [], []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        op()
        e1.record()
        e1.synchronize()
        wall.append((time.perf_counter() - t0) * 1000.0)
        cuda_ms.append(e0.elapsed_time(e1))
    return {"wall_ms_mean": statistics.mean(wall), "wall_ms_median": statistics.median(wall),
            "cuda_ms_mean": statistics.mean(cuda_ms), "cuda_ms_median": statistics.median(cuda_ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--precision", choices=["float32", "tf32", "bfloat16"])
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    precision = resolve_precision(state, args.precision)
    configure_precision(precision)
    torch.cuda.set_device(0)
    model = SyncGuard(**checkpoint_model_config(state)).cuda().eval()
    model.load_state_dict(state["model"])
    sample = SpeechDataset(ROOT / "data/dev-clean.jsonl", seconds=1.0, limit=1)[0]
    wave = sample["wave"].cuda()[None]
    msg = fixed_message(sample["id"], model.config["bits"]).cuda()[None]
    res = {"checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt),
           "precision": precision, "hardware": torch.cuda.get_device_name(0),
           "parameters": model.parameter_counts()}
    with torch.inference_mode(), autocast_for_precision(precision):
        marked = model.encoder(wave, msg)
        for name, mod, op in [
            ("encoder", model.encoder, lambda: model.encoder(wave, msg)),
            ("decoder", model.decoder, lambda: model.decoder(marked)),
        ]:
            res[name] = {**count_macs(mod, op), **time_op(op)}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
