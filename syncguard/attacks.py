"""Differentiable continuous training distortions with strict holdout and keyed RNG."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile


def ffmpeg_executable():
    """Return system ffmpeg if installed, otherwise fall back to imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import SpectralTransform

_MP3_POOL = ThreadPoolExecutor(max_workers=8)


class _StableAngle(torch.autograd.Function):
    """Native angle forward with overflow-protected float64 backward."""
    @staticmethod
    def forward(ctx, spectrum):
        ctx.save_for_backward(spectrum)
        return spectrum.angle()

    @staticmethod
    def backward(ctx, upstream):
        spectrum, = ctx.saved_tensors
        real, imag = spectrum.real.double(), spectrum.imag.double()
        sq = real.square() + imag.square()
        valid = sq > 1e-24
        denom = torch.where(valid, sq, torch.ones_like(sq))
        grad = torch.where(valid, upstream.double(), torch.zeros_like(sq))
        dr = (-imag * grad / denom).clamp(-1e18, 1e18)
        di = (real * grad / denom).clamp(-1e18, 1e18)
        return torch.complex(dr, di).to(spectrum.dtype)


def stable_angle(spectrum):
    return _StableAngle.apply(spectrum)


def sinc_resample_continuous(wave, speed, out_len, half_width=32, rolloff=0.945, chunk=16384):
    """Differentiable finite-support windowed-sinc resampler with O(1) cache memory.

    Output sample n maps to input position t_n = n * speed.
    """
    with torch.autocast(device_type=wave.device.type, enabled=False):
        x = wave.float()
        b, in_len = x.shape
        device = x.device
        cutoff = rolloff * min(1.0, 1.0 / speed)
        offsets = torch.arange(-half_width, half_width + 1, device=device, dtype=torch.float32)
        offsets_i = offsets.long()
        pad_l = half_width + 2
        pad_r = half_width + 2 + max(0, int(math.ceil((out_len - 1) * speed)) - in_len + 2)
        x_pad = F.pad(x, (pad_l, pad_r), mode="constant", value=0.0)
        pieces = []
        for start in range(0, out_len, chunk):
            end = min(out_len, start + chunk)
            pos = torch.arange(start, end, device=device, dtype=torch.float32) * float(speed)
            center = torch.round(pos)
            frac = pos - center
            d = frac[:, None] - offsets[None, :]
            win = 0.5 * (1.0 + torch.cos(math.pi * d / (half_width + 1.0)))
            win = win * (d.abs() <= (half_width + 1.0)).float()
            w = cutoff * torch.sinc(cutoff * d) * win
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            idx = center.long()[:, None] + offsets_i[None, :] + pad_l
            idx = idx.clamp(0, x_pad.shape[-1] - 1)
            gathered = x_pad[:, idx]
            pieces.append((gathered * w[None, :, :]).sum(dim=-1))
        return torch.cat(pieces, dim=-1)


class TimePitch(nn.Module):
    def __init__(self, normalize_input=True, phase_gradient="float64_backward"):
        super().__init__()
        self.spectral = SpectralTransform()
        self.normalize_input = normalize_input
        self.phase_gradient = phase_gradient

    def angle(self, spectrum):
        return stable_angle(spectrum) if self.phase_gradient == "float64_backward" else spectrum.angle()

    def time_stretch(self, wave, rate):
        if abs(rate - 1.0) < 1e-8:
            return wave
        with torch.autocast(device_type=wave.device.type, enabled=False):
            x = wave.float()
            scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-20).detach() if self.normalize_input else torch.ones_like(x[:, :1])
            spectrum = self.spectral.stft(x / scale)
            real_dtype = spectrum.real.dtype
            time_steps = torch.arange(0, spectrum.shape[-1], rate, device=x.device, dtype=real_dtype)
            phase_advance = (2 * math.pi * self.spectral.hop / self.spectral.n_fft) * torch.arange(
                spectrum.shape[-2], device=x.device, dtype=real_dtype).unsqueeze(-1)
            phase_initial = self.angle(spectrum[..., :1])
            padded = F.pad(spectrum, (0, 2))
            indices = time_steps.long()
            left, right = padded[..., indices], padded[..., indices + 1]
            alpha = time_steps.remainder(1)
            magnitude = left.abs() * (1 - alpha) + right.abs() * alpha
            dphase = self.angle(right) - self.angle(left) - phase_advance
            dphase = dphase - 2 * math.pi * torch.round(dphase / (2 * math.pi))
            increment = dphase + phase_advance
            phase = torch.cat([phase_initial, increment[..., :-1]], dim=-1).cumsum(dim=-1)
            stretched = torch.polar(magnitude, phase)
            return self.spectral.istft(stretched, round(x.shape[-1] / rate)) * scale

    def resample_ratio(self, wave, ratio, half_width=32, rolloff=0.945):
        """Downsample by ratio (<1) then upsample back to original length."""
        n = wave.shape[-1]
        reduced_len = max(16, int(round(n * ratio)))
        reduced = sinc_resample_continuous(wave, speed=1.0 / ratio, out_len=reduced_len,
                                           half_width=half_width, rolloff=rolloff)
        return sinc_resample_continuous(reduced, speed=ratio, out_len=n,
                                        half_width=half_width, rolloff=rolloff)

    def pitch_shift(self, wave, factor, half_width=32, rolloff=0.945):
        if abs(factor - 1.0) < 1e-8:
            return wave
        stretched = self.time_stretch(wave, 1.0 / factor)
        return sinc_resample_continuous(stretched, speed=factor, out_len=wave.shape[-1],
                                        half_width=half_width, rolloff=rolloff)

    def speed_resample(self, wave, factor, half_width=32, rolloff=0.945):
        """Pure continuous speed/rate scaling without phase vocoder (scales both pitch and duration)."""
        if abs(factor - 1.0) < 1e-8:
            return wave
        out_len = max(16, int(round(wave.shape[-1] / factor)))
        return sinc_resample_continuous(wave, speed=factor, out_len=out_len,
                                        half_width=half_width, rolloff=rolloff)


def gaussian_noise(wave, snr_db, generator=None, high_emphasis=0.0):
    noise = torch.randn(wave.shape, device=wave.device, dtype=wave.dtype, generator=generator)
    if high_emphasis > 0.0 and wave.shape[-1] > 1:
        noise = torch.cat([noise[..., :1], noise[..., 1:] - high_emphasis * noise[..., :-1]], dim=-1)
    signal_power = wave.square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noise_power = noise.square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return wave + noise * (signal_power / noise_power / (10 ** (snr_db / 10))).sqrt()


def crop(wave, fraction, rng=None, position=None):
    rng = rng or random
    removed = round(wave.shape[-1] * fraction)
    if position == "start":
        start = 0
    elif position == "end":
        start = wave.shape[-1] - removed
    elif position == "middle":
        start = (wave.shape[-1] - removed) // 2
    else:
        start = rng.randrange(wave.shape[-1] - removed + 1)
    return torch.cat([wave[..., :start], wave[..., start + removed:]], dim=-1)


def quantize(wave, bits=8, straight_through=False):
    scale = float(2 ** (bits - 1))
    result = torch.round(wave.clamp(-1, 1 - 1 / scale) * scale) / scale
    return wave + (result - wave).detach() if straight_through else result


def mp3_numpy(wave, bitrate="64k", sr=22050):
    """Independent per-utterance LAME MP3 encode/decode with Xing delay trimming."""
    flat = np.asarray(wave, dtype=np.float32).reshape(-1)
    with tempfile.TemporaryDirectory(prefix="sg-mp3-", ignore_cleanup_errors=True) as temporary:
        path = Path(temporary) / "audio.mp3"
        ff = ffmpeg_executable()
        subprocess.run(
            [ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
             "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
             "-c:a", "libmp3lame", "-b:a", bitrate, "-write_xing", "1", "-y", str(path)],
            input=flat.tobytes(), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        result = subprocess.run(
            [ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
             "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    decoded = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if len(decoded) < len(flat):
        decoded = np.pad(decoded, (0, len(flat) - len(decoded)))
    return decoded[:len(flat)].reshape(wave.shape)


def mp3_batch_straight_through(wave):
    """Apply independent per-utterance MP3 in parallel across batch items."""
    arr = wave.detach().float().cpu().numpy()
    if arr.ndim == 1:
        decoded = mp3_numpy(arr)
    else:
        decoded = np.stack(list(_MP3_POOL.map(mp3_numpy, [arr[i] for i in range(arr.shape[0])])), axis=0)
    result = torch.from_numpy(decoded).to(wave.device, dtype=wave.dtype)
    return wave + (result - wave).detach()


def _keyed_int(seed, tag):
    digest = hashlib.sha256(f"{seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class TrainingDistortion(nn.Module):
    """Continuous differentiable training distortion layer with strict holdout.

    Held-out attacks (jitter_100, lowpass_6000) and held-out test parameters
    (crop 10/20%, resample 0.8/0.9, amplitude 0.85) are never applied here.
    Excluding 'tsm' or 'ps' replaces that slot with identity (no probability inflation).
    """
    probabilities = [
        ("tsm", 0.30), ("ps", 0.30), ("noise", 0.10),
        ("mp3", 0.10), ("requant", 0.05), ("crop", 0.05),
        ("resample", 0.05), ("amplitude", 0.05),
    ]

    def __init__(self, seed=20261017, exclude=None, profile="noise_priority",
                 continuous_tsm_ps=True, ps_continuous_prob=0.5, phase_gradient="float64_backward"):
        super().__init__()
        self.time_pitch = TimePitch(phase_gradient=phase_gradient)
        self.base_seed = int(seed)
        self.exclude = exclude
        self.continuous_tsm_ps = continuous_tsm_ps
        self.ps_continuous_prob = float(ps_continuous_prob)
        self.profile = profile
        self.probabilities = list(type(self).probabilities)
        if profile == "noise_priority":
            self.probabilities = [
                (name, 0.20 if name == "noise" else 0.20 if name == "tsm" else prob)
                for name, prob in self.probabilities
            ]
        elif profile == "ps_noise_focus":
            self.probabilities = [
                ("tsm", 0.10), ("ps", 0.35), ("noise", 0.25), ("mp3", 0.10),
                ("requant", 0.05), ("crop", 0.05), ("resample", 0.05), ("amplitude", 0.05),
            ]
        elif profile == "paper_30_30_noise":
            # Exact paper Sec. 3.4.2 three-level scheme (0.3/0.1/0.05) with PS & Noise in 0.30 tier.
            self.probabilities = [
                ("tsm", 0.10), ("ps", 0.30), ("noise", 0.30), ("mp3", 0.10),
                ("requant", 0.05), ("crop", 0.05), ("resample", 0.05), ("amplitude", 0.05),
            ]
        elif profile == "paper_30_30_speed_noise":
            # Joint PS + pure speed_resample + compound broadband/high-emphasis noise (zero held-out * leakage).
            self.probabilities = [
                ("tsm", 0.10), ("ps", 0.35), ("noise", 0.25), ("mp3", 0.10),
                ("requant", 0.05), ("crop", 0.05), ("resample", 0.05), ("amplitude", 0.05),
            ]
        elif profile == "paper_30_30_speed_balanced":
            # Balanced PS (70% pitch_shift + 30% speed_resample w/ [20,30]dB noise) + paper [20,30]dB noise.
            self.probabilities = [
                ("tsm", 0.10), ("ps", 0.35), ("noise", 0.25), ("mp3", 0.10),
                ("requant", 0.05), ("crop", 0.05), ("resample", 0.05), ("amplitude", 0.05),
            ]
        elif profile == "paper_30_30":
            pass
        elif profile != "balanced":
            raise ValueError(f"Unknown attack profile: {profile}")
        self._call_index = 0
        self.last = "clean"

    def forward(self, wave, step_key=None):
        key = self._call_index if step_key is None else step_key
        self._call_index += 1
        slot_rng = random.Random(_keyed_int(self.base_seed, f"slot:{key}"))
        param_rng = random.Random(_keyed_int(self.base_seed, f"param:{key}"))
        names, weights = zip(*self.probabilities)
        attack = slot_rng.choices(names, weights=weights, k=1)[0]
        if self.exclude is not None and attack == self.exclude:
            self.last = f"excluded_{attack}:identity"
            return wave
        if attack == "tsm":
            if self.continuous_tsm_ps and param_rng.random() < 0.5:
                parameter = param_rng.uniform(0.8, 1.2)
            else:
                parameter = param_rng.choice([0.8, 0.9, 1.1, 1.2])
            result = self.time_pitch.time_stretch(wave, parameter)
        elif attack == "ps":
            is_speed_profile = self.profile in ("paper_30_30_speed_noise", "paper_30_30_speed_balanced")
            speed_prob = 0.45 if self.profile == "paper_30_30_speed_noise" else 0.30
            if is_speed_profile and param_rng.random() < speed_prob:
                # Pure continuous speed/rate scaling (no phase vocoder) + optional compound channel noise
                fine_prob = 0.55 if self.profile == "paper_30_30_speed_noise" else 0.75
                if param_rng.random() < fine_prob:
                    semitones = param_rng.uniform(-0.35, 0.35)
                else:
                    semitones = param_rng.uniform(-2.0, 2.0)
                parameter = 2.0 ** (semitones / 12.0)
                hw, ro = param_rng.choice([(4, 0.94), (8, 0.945), (16, 0.95), (32, 0.95), (64, 0.95)])
                result = self.time_pitch.speed_resample(wave, parameter, half_width=hw, rolloff=ro)
                attack = "speed"
                if self.profile == "paper_30_30_speed_balanced" and param_rng.random() < 0.55:
                    snr_c = param_rng.uniform(19.0, 30.0)
                    he = 0.85 if param_rng.random() < 0.50 else 0.0
                    gen = torch.Generator(device=wave.device).manual_seed(_keyed_int(self.base_seed, f"cnoise:{key}") % (2**31 - 1))
                    result = gaussian_noise(result, snr_c, generator=gen, high_emphasis=he)
            else:
                u = param_rng.random()
                p_cont = self.ps_continuous_prob if self.continuous_tsm_ps else 0.0
                if u < p_cont * 0.60:
                    semitones = param_rng.uniform(-2.0, 2.0)
                    parameter = 2.0 ** (semitones / 12.0)
                elif u < p_cont:
                    semitones = param_rng.uniform(-0.35, 0.35)
                    parameter = 2.0 ** (semitones / 12.0)
                elif u < p_cont + 0.5 * (1.0 - p_cont):
                    parameter = 0.9
                else:
                    parameter = 1.1
                hw, ro = param_rng.choice([(8, 0.945), (16, 0.95), (32, 0.95), (64, 0.95)])
                result = self.time_pitch.pitch_shift(wave, parameter, half_width=hw, rolloff=ro)
            if self.profile == "paper_30_30_speed_noise" and param_rng.random() < 0.55:
                snr_c = param_rng.uniform(15.0, 30.0)
                he = 0.85 if param_rng.random() < 0.50 else 0.0
                gen = torch.Generator(device=wave.device).manual_seed(_keyed_int(self.base_seed, f"cnoise:{key}") % (2**31 - 1))
                result = gaussian_noise(result, snr_c, generator=gen, high_emphasis=he)
        elif attack == "noise":
            if param_rng.random() < 0.5:
                parameter = param_rng.choice([20.0, 30.0])
            else:
                parameter = param_rng.uniform(16.0 if self.profile == "paper_30_30_speed_noise" else 20.0, 30.0)
            he = 0.85 if (is_speed_profile_noise := self.profile in ("paper_30_30_speed_noise", "paper_30_30_speed_balanced")) and param_rng.random() < 0.25 else 0.0
            gen = torch.Generator(device=wave.device).manual_seed(_keyed_int(self.base_seed, f"noise:{key}") % (2**31 - 1))
            result = gaussian_noise(wave, parameter, generator=gen, high_emphasis=he)
        elif attack == "mp3":
            parameter, result = 64, mp3_batch_straight_through(wave)
        elif attack == "requant":
            parameter, result = 8, quantize(wave, 8, straight_through=True)
        elif attack == "crop":
            parameter, result = 0.30, crop(wave, 0.30, param_rng)
        elif attack == "resample":
            hw, ro = param_rng.choice([(8, 0.945), (16, 0.95), (32, 0.95), (64, 0.95)])
            parameter = 0.5 if param_rng.random() < 0.5 else param_rng.uniform(0.45, 0.72)
            result = self.time_pitch.resample_ratio(wave, parameter, half_width=hw, rolloff=ro)
        elif attack == "amplitude":
            parameter = param_rng.choice([0.8, 0.9])
            result = wave * parameter
        else:
            parameter, result = None, wave
        self.last = f"{attack}:{parameter:.4f}" if isinstance(parameter, float) else f"{attack}:{parameter}"
        return result
