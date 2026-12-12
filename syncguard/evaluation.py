"""Independent external attack implementations and quality metrics for evaluation."""
import hashlib
import math
import subprocess

import numpy as np
from scipy import signal

from .attacks import ffmpeg_executable, mp3_numpy

ATTACKS = [
    "clean", "resample_0.8", "resample_0.9", "noise_20", "noise_30", "mp3_64",
    "amplitude_0.85", "requant_8", "lowpass_6000", "jitter_100",
    "tsm_0.8", "tsm_0.9", "tsm_1.1", "tsm_1.2", "crop_0.1", "crop_0.2", "ps_0.9", "ps_1.1",
]


def attack_numpy(wave, attack, identifier="", seed=20261017, backend="librosa1024"):
    wave = np.asarray(wave, dtype=np.float32)
    digest = hashlib.sha256(f"{seed}:{identifier}:{attack}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    name, *parameters = attack.split("_")
    parameter = float(parameters[0]) if parameters else None
    if name == "clean":
        return wave.copy()
    if name == "noise":
        noise = rng.standard_normal(wave.shape).astype(np.float32)
        scale = np.sqrt(np.mean(wave ** 2) / max(np.mean(noise ** 2), 1e-20) / 10 ** (parameter / 10))
        return (wave + noise * scale).astype(np.float32)
    if name == "resample":
        a, b = round(parameter * 10), 10
        reduced = signal.resample_poly(wave, a, b)
        restored = signal.resample_poly(reduced, b, a)
        return np.pad(restored, (0, max(0, len(wave) - len(restored))))[:len(wave)].astype(np.float32)
    if name == "amplitude":
        return (wave * parameter).astype(np.float32)
    if name == "requant":
        levels = float(2 ** (int(parameter) - 1))
        return (np.round(np.clip(wave, -1, 1 - 1 / levels) * levels) / levels).astype(np.float32)
    if name == "lowpass":
        sos = signal.butter(6, parameter, fs=22050, btype="lowpass", output="sos")
        return signal.sosfilt(sos, wave).astype(np.float32)
    if name == "mp3":
        return mp3_numpy(wave, f"{int(parameter)}k")
    if name == "crop":
        length = round(len(wave) * parameter)
        position = parameters[1] if len(parameters) > 1 else "random"
        if position == "start":
            start = 0
        elif position == "end":
            start = len(wave) - length
        elif position == "middle":
            start = (len(wave) - length) // 2
        else:
            start = int(rng.integers(len(wave) - length + 1))
        return np.concatenate([wave[:start], wave[start + length:]]).astype(np.float32)
    if name == "jitter":
        block = int(parameter)
        groups = len(wave) // block
        deleted = np.arange(groups) * block + rng.integers(0, block, groups)
        keep = np.ones(len(wave), dtype=bool)
        keep[deleted] = False
        return wave[keep].astype(np.float32)
    if name in ("tsm", "ps"):
        if backend == "librosa":
            import librosa
            if name == "tsm":
                return librosa.effects.time_stretch(wave, rate=parameter, n_fft=2048, hop_length=512).astype(np.float32)
            return librosa.effects.pitch_shift(
                wave, sr=22050, n_steps=12 * math.log2(parameter),
                n_fft=2048, hop_length=512, res_type="soxr_hq",
            ).astype(np.float32)
        if backend == "librosa1024":
            import librosa
            if name == "tsm":
                return librosa.effects.time_stretch(wave, rate=parameter, n_fft=1024, hop_length=256).astype(np.float32)
            return librosa.effects.pitch_shift(
                wave, sr=22050, n_steps=12 * math.log2(parameter),
                n_fft=1024, hop_length=256, res_type="soxr_hq",
            ).astype(np.float32)
        if backend == "ffmpeg":
            effect = f"atempo={parameter}" if name == "tsm" else f"asetrate={22050 * parameter},aresample=22050,atempo={1 / parameter}"
            result = subprocess.run(
                [ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
                 "-filter_threads", "1", "-f", "f32le", "-ar", "22050", "-ac", "1", "-i", "pipe:0",
                 "-af", effect, "-f", "f32le", "-ac", "1", "-ar", "22050", "pipe:1"],
                input=wave.tobytes(), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            out = np.frombuffer(result.stdout, dtype=np.float32).copy()
            if name == "ps":
                out = np.pad(out, (0, max(0, len(wave) - len(out))))[:len(wave)]
            return out
    raise ValueError(f"Unknown attack/backend: {attack}/{backend}")


def quality_numpy(original, marked):
    from pesq import pesq
    original = np.asarray(original, dtype=np.float32)
    marked = np.asarray(marked, dtype=np.float32)
    snr = 10 * np.log10(
        max(float(np.sum(original.astype(np.float64) ** 2)), 1e-20)
        / max(float(np.sum((original.astype(np.float64) - marked) ** 2)), 1e-20)
    )
    result = {"snr_db": float(snr), "pesq_wb16k": None, "pesq_nb16k": None,
              "pesq_nb8k": None, "pesq_error": None, "pesq_additional_errors": {}}
    original16 = signal.resample_poly(original, 320, 441)
    marked16 = signal.resample_poly(marked, 320, 441)
    original8 = signal.resample_poly(original, 160, 441)
    marked8 = signal.resample_poly(marked, 160, 441)
    for key, rate, mode, clean, encoded in [
        ("pesq_wb16k", 16000, "wb", original16, marked16),
        ("pesq_nb16k", 16000, "nb", original16, marked16),
        ("pesq_nb8k", 8000, "nb", original8, marked8),
    ]:
        try:
            result[key] = float(pesq(rate, clean, encoded, mode))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if key == "pesq_wb16k":
                result["pesq_error"] = error
            else:
                result["pesq_additional_errors"][key] = error
    return result
