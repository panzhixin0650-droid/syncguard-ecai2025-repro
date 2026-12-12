"""Deterministic LibriSpeech 22.05 kHz dataset and payload generator."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SpeechDataset(Dataset):
    def __init__(self, manifest, seconds=1.0, training=False, limit=None,
                 seed=20261017, normalize=True, min_original_seconds=0.0):
        self.manifest_path = Path(manifest)
        if not self.manifest_path.is_absolute():
            self.manifest_path = ROOT / self.manifest_path
        self.manifest_sha256 = file_sha256(self.manifest_path)
        self.rows = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        if min_original_seconds:
            min_samples = round(min_original_seconds * 22050)
            self.rows = [row for row in self.rows if row["samples"] >= min_samples]
        if limit:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(self.rows), min(limit, len(self.rows)), replace=False))
            self.rows = [self.rows[i] for i in indices]
        self.length = round(seconds * 22050) if seconds else None
        self.training, self.seed, self.normalize = training, seed, normalize

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        source = np.load(ROOT / row["path"], mmap_mode="r")
        length = self.length or len(source)
        available = len(source) - length
        if available > 0:
            start = np.random.randint(available + 1) if self.training else available // 2
            wave = np.array(source[start:start + length], dtype=np.float32)
        else:
            start = 0
            wave = np.pad(np.array(source, dtype=np.float32), (0, max(0, -available)))
        peak = max(float(np.max(np.abs(wave))), 1e-5)
        gain = 0.95 / peak if self.normalize else 1.0
        return {"wave": torch.from_numpy(wave * gain), "gain": float(gain), "id": row["id"], "start": int(start)}


def fixed_message(identifier, bits=32, seed=20261017):
    digest = hashlib.sha256(f"{seed}:{identifier}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return torch.from_numpy(rng.integers(0, 2, bits).astype(np.float32))
