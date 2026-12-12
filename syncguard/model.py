"""Clean Fig. 3 SyncGuard architecture with duration-invariant normalization and fair ablations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralTransform(nn.Module):
    def __init__(self, n_fft=1024, hop=256):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def stft(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            x = wave.float()
            min_len = self.n_fft // 2 + 1
            if x.shape[-1] < min_len:
                x = F.pad(x, (0, min_len - x.shape[-1]))
            return torch.stft(
                x, n_fft=self.n_fft, hop_length=self.hop,
                win_length=self.n_fft, window=self.window.float(),
                center=True, return_complex=True,
            )

    def istft(self, spectrum, length):
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            return torch.istft(
                spectrum.to(torch.complex64), n_fft=self.n_fft,
                hop_length=self.hop, win_length=self.n_fft,
                window=self.window.float(), center=True, length=length,
            )


class FrameGroupNorm(nn.Module):
    """Apply GroupNorm independently per STFT frame without tensor transposes."""
    def __init__(self, channels, groups=8, eps=1e-5):
        super().__init__()
        self.groups = groups if channels % groups == 0 else math.gcd(channels, groups)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        b, c, f, t = x.shape
        g = self.groups
        z = x.float().reshape(b, g, c // g, f, t)
        mean = z.mean(dim=(2, 3), keepdim=True)
        var = (z - mean).square().mean(dim=(2, 3), keepdim=True)
        z = ((z - mean) * torch.rsqrt(var + self.eps)).reshape(b, c, f, t)
        out = z * self.weight.float()[None, :, None, None] + self.bias.float()[None, :, None, None]
        return out.to(x.dtype)


def normalization_layer(channels, kind="frame_gn"):
    if kind == "frame_gn":
        return FrameGroupNorm(channels, groups=8)
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "instance":
        return nn.GroupNorm(channels, channels)
    if kind == "instance_noaffine":
        return nn.InstanceNorm2d(channels, affine=False, track_running_stats=False)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"Unknown normalization: {kind}")


def compute_energy_scale(magnitude, mode="local", smooth_frames=9, detach=True):
    """Compute spectral energy scale q_t, or None for raw linear magnitude (mode='none')."""
    if mode == "none":
        return None
    global_rms = magnitude.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    if mode == "global":
        return global_rms.detach() if detach else global_rms
    if mode == "local":
        frame_energy = magnitude.square().mean(dim=1, keepdim=True)
        pad = smooth_frames // 2
        if pad > 0:
            smoothed = F.avg_pool1d(F.pad(frame_energy, (pad, pad), mode="replicate"),
                                    kernel_size=smooth_frames, stride=1)
        else:
            smoothed = frame_energy
        eps_sq = (1e-3 * global_rms).square().clamp_min(1e-20)
        scale = (smoothed + eps_sq).sqrt()
        return scale.detach() if detach else scale
    raise ValueError(f"Unknown energy_norm mode: {mode}")


class DRBlock(nn.Module):
    def __init__(self, channels, dilation, normalization="frame_gn"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            normalization_layer(channels, normalization), nn.LeakyReLU(0.2),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            normalization_layer(channels, normalization),
        )

    def forward(self, x):
        return F.leaky_relu(x + self.net(x), 0.2)


class DGBlock(nn.Module):
    def __init__(self, channels, dilation, normalization="frame_gn"):
        super().__init__()
        self.norm = normalization_layer(channels, normalization)
        self.filter_gate = nn.Conv2d(channels, 2 * channels, 3, padding=dilation, dilation=dilation)
        self.residual = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        filt, gate = self.filter_gate(self.norm(x)).chunk(2, dim=1)
        z = torch.tanh(filt) * torch.sigmoid(gate)
        return x + self.residual(z)


class PlainDRReplacement(nn.Module):
    """Matched-depth non-residual dilation-1 CNN block for Fig. 9 w/o DR ablation."""
    def __init__(self, channels, normalization="frame_gn"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
            normalization_layer(channels, normalization), nn.LeakyReLU(0.2),
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
            normalization_layer(channels, normalization), nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)


class PlainDGReplacement(nn.Module):
    """Matched-depth ungated non-residual dilation-1 CNN block for Fig. 9 w/o DG ablation."""
    def __init__(self, channels, normalization="frame_gn"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 3, padding=1, dilation=1),
            normalization_layer(2 * channels, normalization), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * channels, channels, 1),
            normalization_layer(channels, normalization), nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)


class TimbreDRBlock(nn.Module):
    """Timbre-style dilated residual block with configurable normalization and LeakyReLU(0.01)."""
    def __init__(self, channels, dilation, normalization="instance_noaffine"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            normalization_layer(channels, normalization), nn.LeakyReLU(0.01),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            normalization_layer(channels, normalization),
        )

    def forward(self, x):
        return F.leaky_relu(x + self.net(x), 0.01)


class TimbreDGBlock(nn.Module):
    """Timbre SkipGatedBlock generalized with dilation: conv(x) * sigmoid(gate(x)) + x, no norm."""
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gate = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        return x + self.conv(x) * torch.sigmoid(self.gate(x))


def make_block(kind, channels, dilation, ablation=None, normalization="frame_gn", block_style="default"):
    if kind == "DR" and ablation in ("no_dr", "no_dr_dg"):
        return PlainDRReplacement(channels, normalization)
    if kind == "DG" and ablation in ("no_dg", "no_dr_dg"):
        return PlainDGReplacement(channels, normalization)
    if block_style == "timbre":
        return TimbreDRBlock(channels, dilation, normalization) if kind == "DR" else TimbreDGBlock(channels, dilation)
    if block_style == "default":
        return (DRBlock if kind == "DR" else DGBlock)(channels, dilation, normalization)
    raise ValueError(f"Unknown block_style: {block_style}")


class CarrierEncoder(nn.Module):
    def __init__(self, channels=56, ablation=None, normalization="frame_gn", block_style="default"):
        super().__init__()
        self.input = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[
            make_block(kind, channels, dil, ablation, normalization, block_style)
            for kind, dil in [("DG", 1), ("DG", 2), ("DR", 2), ("DR", 1)]
        ])

    def forward(self, s):
        return self.blocks(self.input(s))


class WatermarkTrunk(nn.Module):
    schedule = [("DG", 1), ("DG", 2), ("DR", 4),
                ("DR", 8), ("DR", 16), ("DR", 32), ("DG", 1)]

    def __init__(self, input_channels, channels=56, condition_channels=0,
                 ablation=None, normalization="frame_gn", block_style="default"):
        super().__init__()
        self.ablation = ablation
        self.use_dg_topology = ablation not in ("no_dg", "no_dr_dg")
        self.schedule = list(type(self).schedule)
        self.input = nn.Conv2d(input_channels, channels, 3, padding=1)
        self.blocks = nn.ModuleList([
            make_block(kind, channels, dil, ablation, normalization, block_style)
            for kind, dil in self.schedule
        ])
        self.condition = nn.ModuleDict({
            str(i): nn.Conv2d(channels + condition_channels, channels, 1)
            for i, (kind, _) in enumerate(self.schedule)
            if kind == "DG" and condition_channels and self.use_dg_topology
        })
        self.output = nn.Conv2d(channels, 1, 1)

    def forward(self, x, condition=None):
        x = self.input(x)
        dg_shortcut = None
        for i, ((kind, _), block) in enumerate(zip(self.schedule, self.blocks)):
            if str(i) in self.condition:
                x = self.condition[str(i)](torch.cat([x, condition], dim=1))
            if self.use_dg_topology and kind == "DG" and dg_shortcut is not None:
                x = (x + dg_shortcut) / math.sqrt(2)
            x = block(x)
            if self.use_dg_topology and kind == "DG":
                dg_shortcut = x
        return self.output(x)


class Encoder(nn.Module):
    def __init__(self, bits=32, channels=56, ablation=None,
                 encoder_norm="frame_gn", energy_norm="local",
                 embedding_parameterization="sqrt_relative", block_style="default"):
        super().__init__()
        self.bits = bits
        self.energy_norm = energy_norm
        if embedding_parameterization not in ("additive", "relative", "sqrt_relative"):
            raise ValueError(f"Unknown parameterization: {embedding_parameterization}")
        self.embedding_parameterization = embedding_parameterization
        self.spectral = SpectralTransform()
        self.message = nn.Linear(bits, 513)
        self.carrier = CarrierEncoder(channels, ablation, encoder_norm, block_style)
        self.embedder = WatermarkTrunk(channels + 2, channels, 2, ablation, encoder_norm, block_style)
        nn.init.normal_(self.embedder.output.weight, std=1e-3)
        nn.init.zeros_(self.embedder.output.bias)

    def forward(self, wave, message):
        spectrum = self.spectral.stft(wave)
        magnitude = spectrum.abs()
        scale = compute_energy_scale(magnitude, self.energy_norm, detach=True)
        s = (magnitude if scale is None else magnitude / scale).unsqueeze(1)
        w = self.message(message * 2 - 1).unsqueeze(1).unsqueeze(-1)
        w = w.expand(-1, -1, -1, s.shape[-1])
        condition = torch.cat([s, w], dim=1)
        features = self.carrier(s)
        residual = self.embedder(torch.cat([features, condition], dim=1), condition).squeeze(1).float()
        if self.embedding_parameterization == "relative":
            residual_scale = magnitude
        elif self.embedding_parameterization == "sqrt_relative":
            eff_scale = 1.0 if scale is None else scale
            residual_scale = (magnitude * eff_scale).clamp_min(1e-20).sqrt()
        else:
            residual_scale = 1.0 if scale is None else scale
        watermarked_mag = (magnitude + residual * residual_scale).clamp_min(0)
        phase = torch.polar(torch.ones_like(magnitude), spectrum.angle())
        return self.spectral.istft(watermarked_mag * phase, wave.shape[-1])


class Decoder(nn.Module):
    def __init__(self, bits=32, channels=56, ablation=None,
                 decoder_norm="frame_gn", energy_norm="local", block_style="default",
                 max_freq_bin=None):
        super().__init__()
        self.energy_norm = energy_norm
        self.max_freq_bin = max_freq_bin
        self.spectral = SpectralTransform()
        if max_freq_bin is not None:
            mask = torch.zeros(1, self.spectral.n_fft // 2 + 1, 1)
            mask[:, :int(max_freq_bin), :] = 1.0
            self.register_buffer("freq_mask", mask, persistent=False)
        else:
            self.freq_mask = None
        self.trunk = WatermarkTrunk(1, channels, 0, ablation, decoder_norm, block_style)
        self.message = nn.Linear(513, bits)

    def forward(self, wave):
        magnitude = self.spectral.stft(wave).abs()
        if self.freq_mask is not None:
            magnitude = magnitude * self.freq_mask.to(dtype=magnitude.dtype)
        # Keep scale differentiable so radial gradient matches forward scale invariance.
        scale = compute_energy_scale(magnitude, self.energy_norm, detach=False)
        features = self.trunk((magnitude if scale is None else magnitude / scale).unsqueeze(1))
        feature = features.squeeze(1).float().mean(dim=-1)
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.message(feature)


class Discriminator(nn.Module):
    """Waveform discriminator with spectral normalization."""
    def __init__(self):
        super().__init__()
        layers, previous = [], 1
        for channels, stride in [(16, 4), (32, 4), (64, 4), (128, 4), (128, 2)]:
            layers.extend([
                nn.utils.parametrizations.spectral_norm(
                    nn.Conv1d(previous, channels, 15, stride=stride, padding=7)
                ),
                nn.LeakyReLU(0.2),
            ])
            previous = channels
        self.features = nn.Sequential(*layers)
        self.output = nn.utils.parametrizations.spectral_norm(nn.Linear(previous, 1))

    def forward(self, wave):
        x = self.features(wave.unsqueeze(1))
        return self.output(x.mean(dim=-1)).squeeze(-1).float()


class SpectralDiscriminator(nn.Module):
    """Log-magnitude STFT discriminator with spectral normalization."""
    def __init__(self, n_fft=1024, hop=256):
        super().__init__()
        self.spectral = SpectralTransform(n_fft, hop)
        previous, layers = 1, []
        for channels, stride in [(16, (2, 1)), (32, 2), (64, 2), (128, 2), (128, 2)]:
            layers.extend([
                nn.utils.parametrizations.spectral_norm(
                    nn.Conv2d(previous, channels, 3, stride=stride, padding=1)
                ),
                nn.LeakyReLU(0.2),
            ])
            previous = channels
        self.features = nn.Sequential(*layers)
        self.output = nn.utils.parametrizations.spectral_norm(nn.Conv2d(previous, 1, 3, padding=1))

    def forward(self, wave):
        magnitude = self.spectral.stft(wave).abs()
        scale = compute_energy_scale(magnitude, mode="global", detach=False)
        feature = torch.log(magnitude / scale + 1e-3).unsqueeze(1) / 5.0
        return self.output(self.features(feature)).mean((1, 2, 3)).float()


class LinearSpectralDiscriminator(nn.Module):
    """Timbre-style 3-layer linear-magnitude STFT discriminator (no log compression)."""
    def __init__(self, n_fft=1024, hop=256, scale_norm=False):
        super().__init__()
        self.spectral = SpectralTransform(n_fft, hop)
        self.scale_norm = scale_norm
        layers, prev = [], 1
        for ch in (16, 32, 64):
            layers.extend([
                nn.utils.parametrizations.spectral_norm(nn.Conv2d(prev, ch, 3, stride=1, padding=1)),
                nn.InstanceNorm2d(ch, affine=False, track_running_stats=False),
                nn.LeakyReLU(0.01),
            ])
            prev = ch
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.utils.parametrizations.spectral_norm(nn.Linear(64, 1))

    def forward(self, wave):
        magnitude = self.spectral.stft(wave).abs()
        if self.scale_norm:
            scale = compute_energy_scale(magnitude, mode="global", detach=False)
            magnitude = magnitude / scale
        x = self.pool(self.conv(magnitude.unsqueeze(1))).flatten(1)
        return self.linear(x).squeeze(-1).float()


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            SpectralDiscriminator(n_fft, n_fft // 4) for n_fft in (512, 1024, 2048)
        ])

    def forward(self, wave):
        return torch.stack([branch(wave) for branch in self.branches]).mean(0)


def make_discriminator(kind="linear_spectral"):
    if kind == "waveform":
        return Discriminator()
    if kind == "spectral":
        return SpectralDiscriminator()
    if kind == "linear_spectral":
        return LinearSpectralDiscriminator(scale_norm=False)
    if kind == "linear_spectral_scaled":
        return LinearSpectralDiscriminator(scale_norm=True)
    if kind == "multiresolution":
        return MultiResolutionDiscriminator()
    raise ValueError(f"Unknown discriminator: {kind}")


class SyncGuard(nn.Module):
    def __init__(self, bits=32, channels=56, ablation=None,
                 encoder_norm="frame_gn", decoder_norm="frame_gn",
                 energy_norm="local", embedding_parameterization="sqrt_relative",
                 block_style="default", input_normalize=True, decoder_max_bin=None):
        super().__init__()
        self.config = dict(
            bits=bits, channels=channels, ablation=ablation,
            encoder_norm=encoder_norm, decoder_norm=decoder_norm,
            energy_norm=energy_norm,
            embedding_parameterization=embedding_parameterization,
            block_style=block_style,
            input_normalize=bool(input_normalize),
            decoder_max_bin=None if decoder_max_bin is None else int(decoder_max_bin),
        )
        self.encoder = Encoder(
            bits=bits, channels=channels, ablation=ablation,
            encoder_norm=encoder_norm, energy_norm=energy_norm,
            embedding_parameterization=embedding_parameterization,
            block_style=block_style,
        )
        self.decoder = Decoder(
            bits=bits, channels=channels, ablation=ablation,
            decoder_norm=decoder_norm, energy_norm=energy_norm,
            block_style=block_style, max_freq_bin=decoder_max_bin,
        )

    def forward(self, wave, message, attack=None, attack_gain=None):
        marked = self.encoder(wave, message)
        attack_input = marked if attack_gain is None else marked / attack_gain[:, None]
        distorted = attack(attack_input) if attack is not None else attack_input
        decoded = self.decoder(distorted)
        return marked, decoded

    def parameter_counts(self):
        return {
            name: sum(p.numel() for p in module.parameters())
            for name, module in [("encoder", self.encoder), ("decoder", self.decoder)]
        }


def checkpoint_model_config(state):
    config = dict(state["model_config"])
    config.setdefault("encoder_norm", "batch")
    config.setdefault("decoder_norm", "batch")
    config.setdefault("energy_norm", "global")
    config.setdefault("embedding_parameterization", "sqrt_relative")
    config.setdefault("block_style", "default")
    config.setdefault("input_normalize", True)
    config.setdefault("decoder_max_bin", None)
    valid = {"bits", "channels", "ablation", "encoder_norm", "decoder_norm",
             "energy_norm", "embedding_parameterization", "block_style",
             "input_normalize", "decoder_max_bin"}
    return {k: v for k, v in config.items() if k in valid}
