"""Batched adapter for the public FSVC code, preserving its numerical method.

The source has been pinned, licensed, and minimally patched by prepare_fsvc.py.
No watermark encryption is needed for independent uniformly random payloads.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


class FsvcAdapter:
    def __init__(self, bits=32, alpha=3.0, sample_rate=22050):
        folder = Path(__file__).resolve().parents[1] / "third_party" / "fsvc"
        source = folder / "fsvc_watermarking.py"
        if not source.exists():
            raise FileNotFoundError(f"Missing pinned FSVC implementation: {source}")
        spec = importlib.util.spec_from_file_location("a047_public_fsvc", source)
        self.implementation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.implementation)
        self.implementation.alpha = float(alpha)
        self.config = {"method": "FSVC_public_reimplementation", "bits": bits,
                       "alpha": float(alpha), "sample_rate": sample_rate,
                       "band_scaling": "upstream_sr_over_44100"}
        self.provenance = json.loads((folder / "provenance.json").read_text())
        fingerprint = {"config": self.config,
                       "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                       "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        self.digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()

    def encoder(self, wave, message):
        marked = [self.implementation.fsvc_watermark_embedding(
            x.astype(np.float64), bits.astype(np.int64), sr=self.config["sample_rate"])
            for x, bits in zip(wave.detach().float().cpu().numpy(), message.detach().cpu().numpy())]
        output = np.stack(marked).astype(np.float32)
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite FSVC embedding")
        return torch.from_numpy(output).to(wave.device)

    def decoder(self, wave):
        decoded = [self.implementation.fsvc_watermark_detection(
            x.astype(np.float64), watermark_length=self.config["bits"], sr=self.config["sample_rate"])
            for x in wave.detach().float().cpu().numpy()]
        return torch.from_numpy(np.stack(decoded).astype(np.float32)).to(wave.device)
