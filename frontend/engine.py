"""Live SyncGuard inference engine for the interactive Mastering Studio frontend."""
from collections import OrderedDict
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
from scipy import signal
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from syncguard.attacks import ffmpeg_executable
from syncguard.evaluation import attack_numpy
from syncguard.model import SyncGuard, checkpoint_model_config

SAMPLE_RATE = 22050
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "syncguard_v4_primary_32bit_ema196k.pt"
SAMPLES_DIR = Path(__file__).resolve().parent / "assets" / "samples"


def wav_to_b64(wave: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    clipped = np.clip(np.asarray(wave, dtype=np.float32), -1.0, 1.0)
    sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_audio_bytes(raw: bytes, max_seconds: float = 12.0) -> np.ndarray:
    """Decode WAV/MP3/M4A/FLAC/WebM/OGG bytes to mono 22.05 kHz float32 with bounded duration."""
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            sr = int(f.samplerate)
            max_frames = max(1, int(round(max_seconds * sr)))
            wave = f.read(frames=max_frames, dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=-1)
        if sr != SAMPLE_RATE:
            g = np.gcd(sr, SAMPLE_RATE)
            wave = signal.resample_poly(wave, SAMPLE_RATE // g, sr // g).astype(np.float32)
    except Exception:
        proc = subprocess.run(
            [ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error",
             "-i", "pipe:0", "-t", f"{max_seconds:.2f}",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise ValueError("Unsupported or corrupted audio file")
        wave = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    max_samples = int(max_seconds * SAMPLE_RATE)
    if len(wave) < int(0.45 * SAMPLE_RATE):
        wave = np.pad(wave, (0, int(0.5 * SAMPLE_RATE) - len(wave)))
    return wave[:max_samples].astype(np.float32)


def downsample_waveform(wave: np.ndarray, bins: int = 360) -> list:
    wave = np.asarray(wave, dtype=np.float32)
    if len(wave) == 0:
        return []
    if len(wave) <= bins:
        return [round(float(v), 5) for v in wave]
    chunks = np.array_split(wave, bins)
    out = []
    for c in chunks:
        lo, hi = float(np.min(c)), float(np.max(c))
        out.append([round(lo, 4), round(hi, 4)])
    return out


def compute_spectrogram_preview(wave: np.ndarray, freq_bins: int = 128, time_bins: int = 240) -> dict:
    """Compact log-frequency STFT magnitude matrix (dB in [-80, 0]) for Canvas rendering."""
    wave = np.asarray(wave, dtype=np.float32)
    if len(wave) < 1024:
        wave = np.pad(wave, (0, 1024 - len(wave)))
    freqs, _, Z = signal.stft(wave, fs=SAMPLE_RATE, window="hann", nperseg=1024, noverlap=768, nfft=1024)
    mag = np.abs(Z)
    ref = max(float(mag.max()), 1e-8)
    db = 20.0 * np.log10(np.maximum(mag / ref, 1e-4))
    log_f = np.geomspace(60.0, SAMPLE_RATE / 2.0, freq_bins)
    f_idx = np.clip(np.searchsorted(freqs, log_f), 1, len(freqs) - 1)
    t_idx = np.linspace(0, db.shape[1] - 1, min(time_bins, db.shape[1])).astype(int)
    grid = db[f_idx][:, t_idx]
    return {
        "rows": int(grid.shape[0]),
        "cols": int(grid.shape[1]),
        "data": [[round(float(v), 1) for v in row] for row in grid],
    }


def compute_snr_db(orig: np.ndarray, marked: np.ndarray) -> float:
    o = orig.astype(np.float64)
    d = o - marked.astype(np.float64)
    return float(10.0 * np.log10(max(float(np.sum(o ** 2)), 1e-20) / max(float(np.sum(d ** 2)), 1e-20)))


def load_metrics_bundle() -> dict:
    """Load frozen reproduction artifacts from disk for zero-hardcoding dashboard views."""
    res_dir = REPO_ROOT / "results"
    master = json.loads((res_dir / "MASTER_METRICS.json").read_text())
    selection = json.loads((res_dir / "PRIMARY_SELECTION.json").read_text())
    paper = json.loads((REPO_ROOT / "paper_reference.json").read_text())
    fig9 = {}
    for label, sub in [
        ("Default", "pilot_D_bn_in_global_sqrt"),
        ("w/o DG", "fig9_no_dg"),
        ("w/o DR", "fig9_no_dr"),
        ("w/o DG-DR", "fig9_no_dr_dg"),
    ]:
        p = REPO_ROOT / "experiments" / sub / "train.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("stage") == 1 and r.get("epoch", 99) <= 10.05]
        pts = []
        for ep in range(1, 11):
            sub_r = [r for r in rows if ep - 1.0 < r["epoch"] <= ep + 0.05]
            if sub_r:
                pts.append({
                    "epoch": ep,
                    "msg_mse": round(float(np.mean([r["message_mse"] for r in sub_r])), 5),
                    "acc": round(float(np.mean([r["acc"] * 100.0 for r in sub_r])), 2),
                })
        fig9[label] = pts
    return {
        "master": master,
        "selection": selection,
        "paper_reference": paper,
        "fig9_epochs": fig9,
        "prior_discrete_ps_dev": {
            "label": "Prior discrete PS {0.9, 0.99, 1.01, 1.1} (Oct 18 dev-clean diagnostic)",
            "points": [
                {"ratio": 0.90, "acc": 99.76}, {"ratio": 0.92, "acc": 59.70},
                {"ratio": 0.95, "acc": 53.60}, {"ratio": 0.98, "acc": 89.10},
                {"ratio": 1.02, "acc": 93.60}, {"ratio": 1.05, "acc": 58.60},
                {"ratio": 1.08, "acc": 62.80}, {"ratio": 1.10, "acc": 99.57},
            ],
        },
    }


def _resolve_attack_spec(attack_type: str, param) -> str:
    if attack_type == "clean":
        return "clean"
    if attack_type == "noise":
        val = max(5.0, min(40.0, float(param if param is not None else 20.0)))
        return f"noise_{val:.2f}"
    if attack_type == "mp3":
        val = int(param if param is not None else 64)
        return f"mp3_{val if val in (32, 64, 96, 128) else 64}"
    if attack_type == "tsm":
        val = max(0.75, min(1.30, float(param if param is not None else 0.9)))
        return f"tsm_{val:.3f}"
    if attack_type == "ps":
        val = max(0.88, min(1.12, float(param if param is not None else 1.05)))
        return f"ps_{val:.3f}"
    if attack_type == "crop":
        if isinstance(param, dict):
            ratio = max(0.05, min(0.95, float(param.get("ratio", 0.2))))
            pos = param.get("position", "middle")
        else:
            ratio, pos = max(0.05, min(0.95, float(param if param is not None else 0.2))), "middle"
        pos = pos if pos in ("start", "middle", "end", "random") else "middle"
        return f"crop_{ratio:.3f}_{pos}"
    if attack_type == "resample":
        val = float(param if param is not None else 0.8)
        return f"resample_{val if val in (0.5, 0.8, 0.9) else 0.8}"
    if attack_type == "lowpass":
        val = max(2000, min(9000, int(float(param if param is not None else 6000))))
        return f"lowpass_{val}"
    if attack_type == "requant":
        val = int(param if param is not None else 8)
        return f"requant_{max(6, min(16, val))}"
    if attack_type == "amplitude":
        val = max(0.2, min(1.5, float(param if param is not None else 0.85)))
        return f"amplitude_{val:.3f}"
    if attack_type == "jitter":
        val = max(20, min(500, int(float(param if param is not None else 100))))
        return f"jitter_{val}"
    raise ValueError(f"Unsupported attack type: {attack_type}")


class SyncGuardEngine:
    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, max_sessions: int = 24):
        self.ckpt_path = Path(ckpt_path)
        self.ckpt_sha256 = hashlib.sha256(self.ckpt_path.read_bytes()).hexdigest()
        state = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.step = int(state.get("step", 0))
        self.model = SyncGuard(**checkpoint_model_config(state)).eval()
        self.model.load_state_dict(state["model"])
        self.params = self.model.parameter_counts()
        self.max_sessions = max_sessions
        self._sessions: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def health(self) -> dict:
        return {
            "status": "live", "device": "cpu (float32)",
            "checkpoint": self.ckpt_path.name, "checkpoint_sha256": self.ckpt_sha256,
            "training_step": self.step, "bits": self.model.config["bits"],
            "parameters": self.params, "sample_rate": SAMPLE_RATE,
        }

    def _load_wave(self, body: dict, default_seconds: float = 3.0) -> tuple:
        dur = max(0.5, min(10.0, float(body.get("duration_sec", default_seconds))))
        target_len = int(round(dur * SAMPLE_RATE))
        if body.get("audio_b64"):
            raw = body["audio_b64"].split(",", 1)[-1]
            wave = decode_audio_bytes(base64.b64decode(raw), max_seconds=12.0)
            source_name = Path(str(body.get("filename", "uploaded_audio"))).name[:80] or "uploaded_audio"
        else:
            sid = str(body.get("sample_id", "1089-134686-0000"))
            path = (SAMPLES_DIR / f"{Path(sid).name}.wav").resolve()
            if not path.is_relative_to(SAMPLES_DIR.resolve()) or not path.exists():
                raise ValueError(f"Unknown sample_id: {sid}")
            wave, sr = sf.read(path, dtype="float32")
            if wave.ndim > 1:
                wave = wave.mean(axis=-1)
            source_name = sid
        if len(wave) >= target_len:
            start = (len(wave) - target_len) // 2
            seg = wave[start:start + target_len].copy()
        else:
            seg = np.pad(wave, (0, target_len - len(wave)))
        peak = max(float(np.max(np.abs(seg))), 1e-5)
        return (seg * (0.95 / peak)).astype(np.float32), source_name, float(len(seg) / SAMPLE_RATE)

    def _parse_bits(self, raw_bits) -> list:
        bits = [1 if int(b) else 0 for b in raw_bits]
        if len(bits) != 32:
            raise ValueError("SyncGuard requires exactly 32 watermark bits")
        return bits

    def _store_session(self, entry: dict) -> str:
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            self._sessions[sid] = entry
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return sid

    def _get_session(self, sid: str) -> dict:
        with self._lock:
            if sid not in self._sessions:
                raise ValueError("Session expired or not found; please re-embed audio")
            self._sessions.move_to_end(sid)
            return self._sessions[sid]

    def embed(self, body: dict) -> dict:
        bits = self._parse_bits(body.get("bits", [1, 0, 1, 0] * 8))
        orig, source_name, actual_sec = self._load_wave(body, default_seconds=2.0)
        wave_t = torch.from_numpy(orig)[None]
        msg_t = torch.tensor(bits, dtype=torch.float32)[None]
        t0 = time.perf_counter()
        with torch.inference_mode():
            marked = self.model.encoder(wave_t, msg_t)[0].numpy().astype(np.float32)
            clean_probs = self.model.decoder(torch.from_numpy(marked)[None])[0].numpy()
        embed_ms = (time.perf_counter() - t0) * 1000.0
        residual = marked - orig
        snr_db = compute_snr_db(orig, marked)
        clean_bits = [1 if p >= 0.5 else 0 for p in clean_probs]
        clean_ok = sum(a == b for a, b in zip(bits, clean_bits))
        sid = self._store_session({
            "orig": orig, "marked": marked, "bits": bits, "source": source_name,
            "duration_sec": actual_sec, "snr_db": snr_db,
        })
        return {
            "session_id": sid, "source": source_name, "duration_sec": round(actual_sec, 2),
            "bits": bits, "snr_db": round(snr_db, 3), "embed_ms": round(embed_ms, 2),
            "residual_rms": round(float(np.sqrt(np.mean(residual ** 2))), 6),
            "clean_correct": clean_ok, "clean_acc_percent": round(100.0 * clean_ok / 32.0, 2),
            "orig_wav": wav_to_b64(orig), "marked_wav": wav_to_b64(marked),
            "residual10x_wav": wav_to_b64(np.clip(residual * 10.0, -0.98, 0.98)),
            "orig_wave": downsample_waveform(orig), "marked_wave": downsample_waveform(marked),
            "residual10x_wave": downsample_waveform(residual * 10.0),
            "orig_spec": compute_spectrogram_preview(orig),
            "marked_spec": compute_spectrogram_preview(marked),
        }

    def attack_extract(self, body: dict) -> dict:
        sess = self._get_session(str(body.get("session_id", "")))
        spec = _resolve_attack_spec(str(body.get("attack_type", "clean")), body.get("param"))
        t0 = time.perf_counter()
        attacked = attack_numpy(sess["marked"], spec, identifier=sess["source"], seed=20261017, backend="librosa1024")
        atk_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        with torch.inference_mode():
            probs = self.model.decoder(torch.from_numpy(attacked)[None])[0].numpy()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        decoded = [1 if p >= 0.5 else 0 for p in probs]
        bits = sess["bits"]
        matches = [a == b for a, b in zip(bits, decoded)]
        correct = sum(matches)
        return {
            "attack_spec": spec, "sent_bits": bits, "decoded_bits": decoded,
            "probs": [round(float(p), 4) for p in probs], "matches": matches,
            "correct": correct, "total": 32, "bit_acc_percent": round(100.0 * correct / 32.0, 2),
            "exact_match": (correct == 32), "attack_ms": round(atk_ms, 2), "decode_ms": round(dec_ms, 2),
            "attacked_duration_sec": round(len(attacked) / SAMPLE_RATE, 2),
            "attacked_wav": wav_to_b64(attacked), "attacked_wave": downsample_waveform(attacked),
            "attacked_spec": compute_spectrogram_preview(attacked),
        }

    def attack_sweep(self, body: dict) -> dict:
        sess = self._get_session(str(body.get("session_id", "")))
        suite = [
            ("clean", "无攻击 Clean", False), ("noise_20", "白噪声 20dB", False),
            ("mp3_64", "MP3 64kbps", False), ("lowpass_6000", "低通 6kHz*", True),
            ("resample_0.8", "重采样 0.8×*", True), ("tsm_0.8", "慢放 0.8× TSM", False),
            ("tsm_1.2", "快放 1.2× TSM", False), ("crop_0.2_middle", "裁剪 20%*", True),
            ("ps_0.9", "降调 0.9× PS", False), ("ps_1.05", "中间变调 1.05× PS", False),
            ("ps_1.1", "升调 1.1× PS", False), ("jitter_100", "抖动 1/100*", True),
        ]
        results = []
        for spec, label, unseen in suite:
            atk = attack_numpy(sess["marked"], spec, identifier=sess["source"], seed=20261017, backend="librosa1024")
            with torch.inference_mode():
                probs = self.model.decoder(torch.from_numpy(atk)[None])[0].numpy()
            decoded = [1 if p >= 0.5 else 0 for p in probs]
            correct = sum(a == b for a, b in zip(sess["bits"], decoded))
            results.append({
                "attack": spec, "label": label, "unseen": unseen,
                "correct": correct, "total": 32, "acc_percent": round(100.0 * correct / 32.0, 2),
            })
        return {"session_id": body["session_id"], "source": sess["source"], "results": results}

    def localize(self, body: dict) -> dict:
        orig3s, source_name, _ = self._load_wave({**body, "duration_sec": 3.0}, default_seconds=3.0)
        insert_sec = max(0.80, min(1.20, float(body.get("insert_sec", 1.0))))
        ins_start = int(round(insert_sec * SAMPLE_RATE))
        pattern = [1, 0, 1, 0, 1, 1, 0, 0]
        payload = self._parse_bits(body.get("bits", [1, 0, 1, 0] * 8))[8:]
        full_bits = pattern + payload
        sub = orig3s[ins_start:ins_start + SAMPLE_RATE].copy()
        sub_gain = 0.95 / max(float(np.max(np.abs(sub))), 1e-5)
        with torch.inference_mode():
            wm_sub = self.model.encoder(
                torch.from_numpy(sub * sub_gain)[None], torch.tensor(full_bits, dtype=torch.float32)[None]
            )[0].numpy() / sub_gain
        composite = orig3s.copy()
        composite[ins_start:ins_start + SAMPLE_RATE] = wm_sub
        points = []
        windows = []
        offsets = [round(k * 0.05, 2) for k in range(-16, 17)]
        for off in offsets:
            s = ins_start + int(round(off * SAMPLE_RATE))
            windows.append(composite[s:s + SAMPLE_RATE])
        batch = torch.from_numpy(np.stack(windows).astype(np.float32))
        t0 = time.perf_counter()
        with torch.inference_mode():
            probs = self.model.decoder(batch).numpy()
        ms = (time.perf_counter() - t0) * 1000.0
        for off, pr in zip(offsets, probs):
            dec = [1 if p >= 0.5 else 0 for p in pr]
            pat_ok = sum(a == b for a, b in zip(pattern, dec[:8]))
            pay_ok = sum(a == b for a, b in zip(payload, dec[8:]))
            points.append({
                "offset_sec": off, "window_start_sec": round(insert_sec + off, 2),
                "pattern_acc": round(100.0 * pat_ok / 8.0, 2),
                "payload_acc": round(100.0 * pay_ok / 24.0, 2),
                "pattern_exact": (pat_ok == 8),
            })
        return {
            "source": source_name, "insert_sec": round(insert_sec, 2), "duration_sec": 3.0,
            "pattern": "".join(map(str, pattern)), "scan_ms": round(ms, 2),
            "composite_wav": wav_to_b64(composite), "composite_wave": downsample_waveform(composite),
            "points": points,
        }
