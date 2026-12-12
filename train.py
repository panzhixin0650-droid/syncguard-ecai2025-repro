"""Clean from-scratch two-stage distributed SyncGuard training with exact accumulation."""
import argparse
import copy
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from syncguard.attacks import TrainingDistortion, TimePitch, gaussian_noise
from syncguard.data import SpeechDataset, fixed_message
from syncguard.model import SyncGuard, make_discriminator, checkpoint_model_config
from syncguard.runtime import resolve_precision, configure_precision, autocast_for_precision


def log_json(path, record):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def validate(model, device, limit=128, stage=1, seed=20261017, precision="float32",
             extra_lengths=()):
    """Seen-attack dev validation only (held-out * attacks strictly excluded)."""
    was_training = model.training
    model.eval()
    use_norm = model.config.get("input_normalize", True)
    dataset = SpeechDataset(ROOT / "data/dev-clean.jsonl", seconds=1.0, training=False,
                            limit=limit, seed=seed, normalize=use_norm)
    loader = DataLoader(dataset, batch_size=8, num_workers=2, pin_memory=True)
    transform = TimePitch(phase_gradient="float64_backward").to(device)
    noise_gen = torch.Generator(device=device).manual_seed(seed + 1009)
    accum = {"n": 0, "clean_correct": 0, "noise20_correct": 0, "snr_sum": 0.0, "message_mse_sum": 0.0}
    if stage == 2:
        accum.update(tsm08_correct=0, ps09_correct=0, ps095_correct=0,
                     ps101_correct=0, ps105_correct=0, ps11_correct=0)
    pesq_values = []
    for batch in loader:
        x = batch["wave"].to(device)
        gains = batch["gain"].to(device, dtype=torch.float32)
        w = torch.stack([fixed_message(i, model.config["bits"], seed) for i in batch["id"]]).to(device)
        with autocast_for_precision(precision):
            marked = model.encoder(x, w)
            natural = marked / gains[:, None]
            decoded = model.decoder(natural)
            noise_dec = model.decoder(gaussian_noise(natural, 20.0, noise_gen))
            if stage == 2:
                tsm_dec = model.decoder(transform.time_stretch(natural, 0.8))
                ps09_dec = model.decoder(transform.pitch_shift(natural, 0.9))
                ps095_dec = model.decoder(transform.pitch_shift(natural, 0.95))
                ps101_dec = model.decoder(transform.pitch_shift(natural, 1.01))
                ps105_dec = model.decoder(transform.pitch_shift(natural, 1.05))
                ps11_dec = model.decoder(transform.pitch_shift(natural, 1.1))
        n = x.shape[0]
        snr = 10 * torch.log10(x.square().sum(-1).clamp_min(1e-12) / (x - marked).square().sum(-1).clamp_min(1e-12))
        accum["n"] += n
        accum["snr_sum"] += snr.sum().item()
        accum["message_mse_sum"] += F.mse_loss(decoded.float(), w, reduction="none").mean(-1).sum().item()
        accum["clean_correct"] += ((decoded >= 0.5) == w.bool()).sum().item()
        accum["noise20_correct"] += ((noise_dec >= 0.5) == w.bool()).sum().item()
        if stage == 2:
            accum["tsm08_correct"] += ((tsm_dec >= 0.5) == w.bool()).sum().item()
            accum["ps09_correct"] += ((ps09_dec >= 0.5) == w.bool()).sum().item()
            accum["ps095_correct"] += ((ps095_dec >= 0.5) == w.bool()).sum().item()
            accum["ps101_correct"] += ((ps101_dec >= 0.5) == w.bool()).sum().item()
            accum["ps105_correct"] += ((ps105_dec >= 0.5) == w.bool()).sum().item()
            accum["ps11_correct"] += ((ps11_dec >= 0.5) == w.bool()).sum().item()
        if len(pesq_values) < 32:
            from pesq import pesq
            from scipy.signal import resample_poly
            clean_np = (x / gains[:, None]).cpu().numpy()
            marked_np = natural.cpu().numpy()
            for original, encoded in zip(clean_np, marked_np):
                if len(pesq_values) == 32:
                    break
                try:
                    pesq_values.append(float(pesq(
                        16000, resample_poly(original, 320, 441), resample_poly(encoded, 320, 441), "wb"
                    )))
                except Exception:
                    pass
    count = accum.pop("n")
    output = {
        "split": "dev-clean", "utterances": count,
        "snr_db": accum.pop("snr_sum") / count,
        "message_mse": accum.pop("message_mse_sum") / count,
        "pesq_wb16k": float(np.mean(pesq_values)) if pesq_values else None,
        "pesq_n": len(pesq_values), "precision": precision,
    }
    for name, value in accum.items():
        output[name.replace("_correct", "_acc")] = value / (count * model.config["bits"]) * 100.0
    if extra_lengths:
        length_stats = {}
        for sec in extra_lengths:
            ds_l = SpeechDataset(ROOT / "data/dev-clean.jsonl", seconds=sec, training=False,
                                 limit=16, seed=seed, normalize=use_norm,
                                 min_original_seconds=max(5.0, sec))
            snrs_l, corr_l, tot_l = [], 0, 0
            ng_l = torch.Generator(device=device).manual_seed(seed + int(sec * 100))
            for item in ds_l:
                xl = item["wave"][None].to(device)
                wl = fixed_message(item["id"], model.config["bits"], seed)[None].to(device)
                with autocast_for_precision(precision):
                    mkl = model.encoder(xl, wl)
                    nl = mkl / float(item["gain"])
                    dl = model.decoder(gaussian_noise(nl, 20.0, ng_l))
                snrs_l.append(float(10 * torch.log10(xl.square().sum().clamp_min(1e-12) / (xl - mkl).square().sum().clamp_min(1e-12))))
                corr_l += int(((dl >= 0.5) == wl.bool()).sum().item())
                tot_l += model.config["bits"]
            length_stats[f"{sec:g}s"] = {"snr_db": float(np.mean(snrs_l)), "noise20_acc": 100.0 * corr_l / tot_l}
        output["lengths"] = length_stats
    model.train(was_training)
    return output


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--until-step", type=int, default=100000)
    ap.add_argument("--until-epoch", type=float, default=0.0, help="Optional epoch stop (e.g. 10 for Fig. 9)")
    ap.add_argument("--max-seconds", type=int, default=86400)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--max-micro-batch", type=int, default=8, help="Per-GPU microbatch at <=1s; scaled down for >1s")
    ap.add_argument("--train-lengths", type=float, nargs="+", default=[0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0])
    ap.add_argument("--channels", type=int, default=56)
    ap.add_argument("--block-style", choices=["default", "timbre"], default="default")
    ap.add_argument("--encoder-norm", choices=["frame_gn", "batch", "instance", "instance_noaffine", "none"], default="frame_gn")
    ap.add_argument("--decoder-norm", choices=["frame_gn", "batch", "instance", "instance_noaffine", "none"], default="frame_gn")
    ap.add_argument("--energy-norm", choices=["none", "local", "global"], default="local")
    ap.add_argument("--embedding-parameterization", choices=["sqrt_relative", "relative", "additive"], default="additive")
    ap.add_argument("--no-input-normalize", dest="input_normalize", action="store_false", default=True,
                    help="Feed raw natural waveform scale consistently to encoder, decoder, D, and MSE")
    ap.add_argument("--decoder-max-bin", type=int, default=None,
                    help="Optional STFT receiver anti-aliasing cutoff bin (e.g. 418 = 9.0 kHz)")
    ap.add_argument("--precision", choices=["float32", "tf32", "bfloat16"], default="tf32")
    ap.add_argument("--discriminator", choices=["linear_spectral", "linear_spectral_scaled", "spectral", "waveform", "multiresolution"], default="linear_spectral")
    ap.add_argument("--reset-discriminator", action="store_true")
    ap.add_argument("--bits", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--adam-beta2", type=float, default=0.999)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--lambda-e", type=float, default=1.0)
    ap.add_argument("--lambda-w", type=float, default=0.01)
    ap.add_argument("--lambda-adv", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--validate-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--validation-limit", type=int, default=128)
    ap.add_argument("--ablation", choices=["no_dr", "no_dg", "no_dr_dg"])
    ap.add_argument("--exclude-attack", choices=["tsm", "ps"])
    ap.add_argument("--attack-profile", choices=["paper_30_30", "paper_30_30_noise", "paper_30_30_speed_noise", "paper_30_30_speed_balanced", "noise_priority", "ps_noise_focus", "balanced"], default="paper_30_30")
    ap.add_argument("--ps-continuous-prob", type=float, default=0.60)
    ap.add_argument("--discrete-tsm-ps", action="store_true", help="Disable continuous PS/TSM mixture")
    ap.add_argument("--manifest", default="data/train-clean-100.jsonl")
    return ap


def main():
    args = build_arg_parser().parse_args()
    started = time.time()
    deadline = started + args.max_seconds
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if args.global_batch % world_size != 0:
        raise ValueError(f"global_batch={args.global_batch} must be divisible by world_size={world_size}")
    per_gpu_batch = args.global_batch // world_size
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.set_num_threads(2)
    # Disable cuDNN autotuning because variable durations + continuous TSM produce dynamic T shapes.
    torch.backends.cudnn.benchmark = False
    configure_precision(args.precision)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    directory = Path(args.run)
    directory.mkdir(parents=True, exist_ok=True)
    resume = directory / "last.pt" if args.resume == "auto" else (Path(args.resume) if args.resume != "none" else None)
    resume_state = torch.load(resume, map_location="cpu", weights_only=False) if resume is not None and resume.exists() else {}

    model = SyncGuard(
        bits=args.bits, channels=args.channels, ablation=args.ablation,
        encoder_norm=args.encoder_norm, decoder_norm=args.decoder_norm,
        energy_norm=args.energy_norm,
        embedding_parameterization=args.embedding_parameterization,
        block_style=args.block_style,
        input_normalize=args.input_normalize,
        decoder_max_bin=args.decoder_max_bin,
    ).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False) if args.ema_decay > 0 else None
    if world_size > 1 and ("batch" in (args.encoder_norm, args.decoder_norm)):
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    discriminator = make_discriminator(args.discriminator).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.adam_beta2))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.9, args.adam_beta2))
    step, best = 0, -float("inf")
    if resume_state:
        saved_cfg = checkpoint_model_config(resume_state)
        if saved_cfg != model.config:
            raise ValueError(f"Model config mismatch: {saved_cfg} vs {model.config}")
        model.load_state_dict(resume_state["model"])
        optimizer.load_state_dict(resume_state["optimizer"])
        if not args.reset_discriminator:
            discriminator.load_state_dict(resume_state["discriminator"])
            d_optimizer.load_state_dict(resume_state["d_optimizer"])
        step = int(resume_state["step"])
        if resume_state.get("stage") == args.stage and not args.reset_discriminator:
            best = float(resume_state.get("best_score", best))
        for g in optimizer.param_groups + d_optimizer.param_groups:
            g["lr"] = args.lr
            g["betas"] = (0.9, args.adam_beta2)
        if rank == 0:
            print(f"RESUME {resume} step={step} prev_stage={resume_state.get('stage')} stage={args.stage}", flush=True)

    ema_updates, ema_start_step = 0, step
    if ema_model is not None:
        if resume_state.get("ema_model") is not None and resume_state.get("stage") == args.stage:
            ema_model.load_state_dict(resume_state["ema_model"])
            ema_updates = int(resume_state.get("ema_updates", 0))
            ema_start_step = int(resume_state.get("ema_start_step", step))
        elif resume_state:
            ema_model.load_state_dict(model.state_dict())

    distortion = TrainingDistortion(
        seed=args.seed, exclude=args.exclude_attack, profile=args.attack_profile,
        continuous_tsm_ps=not args.discrete_tsm_ps,
        ps_continuous_prob=args.ps_continuous_prob,
        phase_gradient="float64_backward",
    ).to(device)
    net = DDP(model, device_ids=[local_rank], broadcast_buffers=True) if world_size > 1 else model
    d_net = DDP(discriminator, device_ids=[local_rank], broadcast_buffers=True) if world_size > 1 else discriminator
    max_len = max(args.train_lengths)
    dataset = SpeechDataset(ROOT / args.manifest, seconds=max_len, training=True,
                            seed=args.seed, normalize=args.input_normalize)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=per_gpu_batch, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    batches_per_epoch = len(loader)
    epoch, skip_batches = divmod(step, batches_per_epoch)
    if rank == 0:
        src_files = [Path(__file__), *sorted((ROOT / "syncguard").glob("*.py"))]
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src_files}
        meta = {"event": "start", "time": time.time(), "args": vars(args), "world_size": world_size,
                "per_gpu_batch": per_gpu_batch, "parameters": model.parameter_counts(),
                "train_files": len(dataset), "manifest_sha256": dataset.manifest_sha256,
                "source_sha256": hashes, "step": step, "torch_version": torch.__version__}
        log_json(directory / "events.jsonl", meta)
        (directory / "config.json").write_text(json.dumps(meta, indent=2) + "\n")


    running = torch.zeros(7, device=device)
    interval_count, last_time = 0, time.time()
    best_ema = -float("inf")

    def save(name="last.pt"):
        if rank != 0:
            return
        state = {
            "model": model.state_dict(), "discriminator": discriminator.state_dict(),
            "optimizer": optimizer.state_dict(), "d_optimizer": d_optimizer.state_dict(),
            "step": step, "stage": args.stage, "model_config": model.config,
            "precision": args.precision, "discriminator_config": {"kind": args.discriminator},
            "args": vars(args), "best_score": best, "best_ema_score": best_ema, "time": time.time(),
        }
        if ema_model is not None:
            state.update(ema_model=ema_model.state_dict(), ema_decay=args.ema_decay,
                         ema_updates=ema_updates, ema_start_step=ema_start_step)
        atomic_save(state, directory / name)

    def save_ema(name=None):
        if rank != 0 or ema_model is None:
            return
        target = name or f"ema_stage{args.stage}_step{step:07d}.pt"
        meta_ema = {"method": "ema", "decay": args.ema_decay, "updates": ema_updates,
                    "start_step": ema_start_step, "raw_checkpoint": f"stage{args.stage}_step{step:07d}.pt"}
        atomic_save({"model": ema_model.state_dict(), "model_config": model.config, "step": step,
                     "stage": args.stage, "precision": args.precision, "inference_only": True,
                     "parameter_averaging": meta_ema}, directory / target)

    stopped = False
    while step < args.until_step and not stopped:
        if args.until_epoch > 0 and (step / batches_per_epoch) >= args.until_epoch:
            break
        sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(loader):
            if batch_index < skip_batches:
                continue
            step_rng = random.Random(args.seed + step)
            input_seconds = step_rng.choice(args.train_lengths)
            samples = round(input_seconds * 22050)
            micro_batch = max(1, min(args.max_micro_batch, int(args.max_micro_batch / max(1.0, input_seconds))))
            while per_gpu_batch % micro_batch != 0 and micro_batch > 1:
                micro_batch -= 1
            accum_steps = per_gpu_batch // micro_batch

            x_full = batch["wave"].to(device, non_blocking=True)
            g_full = batch["gain"].to(device, dtype=torch.float32)
            g_gen = torch.Generator(device=device).manual_seed((args.seed + rank * 100003 + step * 31) % (2**31 - 1))
            if x_full.shape[-1] > samples:
                begin = int(torch.randint(x_full.shape[-1] - samples + 1, (1,), device=device, generator=g_gen).item())
                x_full = x_full[:, begin:begin + samples]
                if args.input_normalize:
                    extra_gain = 0.95 / x_full.abs().amax(-1).clamp_min(1e-5)
                    x_full = x_full * extra_gain[:, None]
                    g_full = g_full * extra_gain
            w_full = torch.randint(0, 2, (per_gpu_batch, args.bits), device=device, generator=g_gen).float()

            for p in discriminator.parameters():
                p.requires_grad_(False)
            optimizer.zero_grad(set_to_none=True)
            marked_chunks = []
            step_stats = torch.zeros(7, device=device)
            for m_idx in range(accum_steps):
                s0, s1 = m_idx * micro_batch, (m_idx + 1) * micro_batch
                xm, gm, wm = x_full[s0:s1], g_full[s0:s1], w_full[s0:s1]
                sync_ctx = net.no_sync() if (world_size > 1 and m_idx < accum_steps - 1) else nullcontext()
                atk_fn = (lambda wav, k=f"{step}:{m_idx}:{rank}": distortion(wav, step_key=k)) if args.stage == 2 else None
                with sync_ctx:
                    with autocast_for_precision(args.precision):
                        marked, decoded = net(xm, wm, atk_fn, gm)
                        adv = F.logsigmoid(-discriminator(marked)).mean()
                        emb = F.mse_loss(marked.float(), xm.float())
                        msg = F.mse_loss(decoded.float(), wm)
                        loss = args.lambda_e * emb + args.lambda_w * msg + args.lambda_adv * adv
                    (loss / accum_steps).backward()
                marked_chunks.append(marked.detach())
                with torch.no_grad():
                    acc = ((decoded >= 0.5) == wm.bool()).float().mean()
                    snr = (10 * torch.log10(xm.square().sum(-1).clamp_min(1e-12) / (xm - marked).square().sum(-1).clamp_min(1e-12))).mean()
                    step_stats[:4] += torch.stack([loss.detach(), emb.detach(), msg.detach(), adv.detach()]) / accum_steps
                    step_stats[5] += acc / accum_steps
                    step_stats[6] += snr / accum_steps
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if ema_model is not None:
                with torch.no_grad():
                    cur = model.state_dict()
                    for name, val in ema_model.state_dict().items():
                        if val.is_floating_point():
                            val.lerp_(cur[name], 1.0 - args.ema_decay)
                        else:
                            val.copy_(cur[name])
                    ema_updates += 1

            for p in discriminator.parameters():
                p.requires_grad_(True)
            d_optimizer.zero_grad(set_to_none=True)
            for m_idx in range(accum_steps):
                s0, s1 = m_idx * micro_batch, (m_idx + 1) * micro_batch
                xm, mk = x_full[s0:s1], marked_chunks[m_idx]
                sync_ctx = d_net.no_sync() if (world_size > 1 and m_idx < accum_steps - 1) else nullcontext()
                with sync_ctx:
                    with autocast_for_precision(args.precision):
                        logits = d_net(torch.cat([xm, mk], dim=0))
                        targets = torch.cat([torch.ones(xm.shape[0], device=device), torch.zeros(xm.shape[0], device=device)])
                        d_loss = F.binary_cross_entropy_with_logits(logits, targets)
                    (d_loss / accum_steps).backward()
                step_stats[4] += d_loss.detach() / accum_steps
            nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            d_optimizer.step()

            step += 1
            running += step_stats
            interval_count += 1
            if step % args.log_every == 0:
                if world_size > 1:
                    dist.all_reduce(running)
                vals = (running / (interval_count * world_size)).tolist()
                if rank == 0:
                    rec = dict(zip(["loss", "embedding_mse", "message_mse", "adv_loss", "d_loss", "acc", "snr_db"], vals))
                    rec.update(event="train", step=step, stage=args.stage,
                               epoch=step / batches_per_epoch, time=time.time(),
                               sec_per_step=(time.time() - last_time) / interval_count,
                               local_attack=distortion.last if args.stage == 2 else "clean",
                               grad_norm=float(grad_norm), input_seconds=input_seconds)
                    log_json(directory / "train.jsonl", rec)
                running.zero_()
                interval_count, last_time = 0, time.time()
            if step % args.save_every == 0:
                save()
            if step % args.validate_every == 0:
                if rank == 0:
                    extra = (0.5, 5.0)
                    res = validate(model, device, args.validation_limit, args.stage, args.seed, args.precision, extra)
                    res.update(event="validation", step=step, stage=args.stage, epoch=step / batches_per_epoch, time=time.time())
                    log_json(directory / "validation.jsonl", res)
                    sc = (res["clean_acc"] if args.stage == 1 else
                          min(res["clean_acc"], res["noise20_acc"], res["tsm08_acc"],
                              res["ps09_acc"], res["ps095_acc"], res["ps101_acc"], res["ps105_acc"], res["ps11_acc"]))
                    sc += 0.005 * min(res["snr_db"], 35.0)
                    if sc > best:
                        best = sc
                        save("best.pt")
                    save(f"stage{args.stage}_step{step:07d}.pt")
                    if ema_model is not None:
                        eres = validate(ema_model, device, args.validation_limit, args.stage, args.seed, args.precision, extra)
                        eres.update(event="validation_ema", step=step, stage=args.stage, epoch=step / batches_per_epoch,
                                    ema_decay=args.ema_decay, ema_updates=ema_updates, time=time.time())
                        log_json(directory / "validation_ema.jsonl", eres)
                        esc = (eres["clean_acc"] if args.stage == 1 else
                               min(eres["clean_acc"], eres["noise20_acc"], eres["tsm08_acc"],
                                   eres["ps09_acc"], eres["ps095_acc"], eres["ps101_acc"], eres["ps105_acc"], eres["ps11_acc"]))
                        esc += 0.005 * min(eres["snr_db"], 35.0)
                        if esc > best_ema:
                            best_ema = esc
                            save_ema("ema_best.pt")
                        save_ema()
                    save()
                if world_size > 1:
                    dist.barrier()
                last_time = time.time()
            stop_now = (time.time() >= deadline or step >= args.until_step
                        or (args.until_epoch > 0 and (step / batches_per_epoch) >= args.until_epoch))
            stop_t = torch.tensor(int(stop_now), device=device)
            if world_size > 1:
                dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
            if stop_t.item():
                stopped = True
                break
        epoch, skip_batches = epoch + 1, 0

    save()
    if rank == 0:
        save(f"stage{args.stage}_step{step:07d}.pt")
        save_ema()
        log_json(directory / "events.jsonl", {"event": "done", "step": step, "stage": args.stage,
                                              "epoch": step / batches_per_epoch, "elapsed": time.time() - started})
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
