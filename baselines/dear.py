"""Independent DeAR reconstruction from arXiv:2212.02339v4, not author code.

Core method: one-level DWT; modify approximation coefficients by a learned
1-D convolutional residual; preserve detail coefficients; reconstruct before
the reverberation -> 1--4 kHz band-pass -> 20--25 dB noise training pipeline.
The source does not publish its wavelet, layer widths, kernels or expansion
operator. Those choices are explicit below and in BASELINES.md.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def haar_analysis(wave):
    if wave.shape[-1] % 2:
        wave = F.pad(wave, (0, 1))
    even, odd = wave[..., 0::2], wave[..., 1::2]
    return (even + odd) / math.sqrt(2), (even - odd) / math.sqrt(2)


def haar_synthesis(approximation, detail, samples):
    even = (approximation + detail) / math.sqrt(2)
    odd = (approximation - detail) / math.sqrt(2)
    return torch.stack([even, odd], dim=-1).flatten(-2)[..., :samples]


def conv_block(inputs, outputs, kernel=15, stride=1, instance=False):
    return nn.Sequential(nn.Conv1d(inputs, outputs, kernel, stride=stride, padding=kernel // 2),
                         nn.GroupNorm(outputs, outputs) if instance else nn.BatchNorm1d(outputs), nn.LeakyReLU(.2))


class DearEncoder(nn.Module):
    def __init__(self, bits=100, samples=250000, channels=32, layers=5,
                 message_expansion="dense_linear"):
        super().__init__()
        self.samples = samples
        self.message_expansion = message_expansion
        coefficient_samples = (samples + 1) // 2
        if message_expansion == "dense_linear":
            # Retain the first, unsuccessful reconstruction and its weights.
            self.expansion = nn.Linear(bits, coefficient_samples)
        elif message_expansion == "transposed_convolution":
            if coefficient_samples % bits:
                raise ValueError("The fixed transposed-convolution expansion needs integer samples per bit")
            ratio = coefficient_samples // bits
            # Fig.3 labels message processing as a convolutional block. Its
            # exact upsampling operator is unpublished. This explicit branch
            # learns one shared local expansion kernel, with one input bit
            # per fixed temporal position. It is not frame-wise broadcasting.
            self.expansion = nn.ConvTranspose1d(1, 1, ratio, stride=ratio)
            nn.init.normal_(self.expansion.weight, std=.5)
            nn.init.zeros_(self.expansion.bias)
        else:
            raise ValueError(f"Unknown DeAR message expansion: {message_expansion}")
        self.input = conv_block(2, channels)
        self.blocks = nn.ModuleList([conv_block(channels + 2, channels) for _ in range(layers - 1)])
        self.output = nn.Conv1d(channels + 2, 1, 1)
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)

    def coefficients(self, wave, message):
        if wave.shape[-1] != self.samples:
            raise ValueError(f"DeAR's configured fixed embedding length is {self.samples}, got {wave.shape[-1]}")
        approximation, detail = haar_analysis(wave)
        # This fixed-length expansion is a declared implementation choice,
        # distinct from SyncGuard's frequency-vector frame-wise broadcast.
        signed_message = message * 2 - 1
        expanded = (self.expansion(signed_message) if self.message_expansion == "dense_linear"
                    else self.expansion(signed_message[:, None]).squeeze(1))
        initial = torch.stack([approximation, expanded], dim=1)
        feature = self.input(initial)
        for block in self.blocks:
            feature = block(torch.cat([feature, initial], dim=1))
        residual = self.output(torch.cat([feature, initial], dim=1)).squeeze(1)
        return approximation + residual, approximation, detail

    def forward(self, wave, message):
        marked, _, detail = self.coefficients(wave, message)
        return haar_synthesis(marked, detail, self.samples)


class DearDecoder(nn.Module):
    def __init__(self, bits=100, samples=250000, channels=32, layers=5,
                 decoder_head="fixed_temporal_convolution_v1"):
        super().__init__()
        self.samples, self.bits = samples, bits
        self.decoder_head = decoder_head
        if decoder_head not in ("fixed_temporal_convolution_v1", "fixed_global_convolution_v2"):
            raise ValueError("Unsupported DeAR convolutional extraction head")
        self.input = conv_block(1, channels, instance=True)
        self.blocks = nn.ModuleList([conv_block(channels + 1, channels, instance=True)
                                    for _ in range(layers - 1)])
        # DeAR Fig.3 ends the decoder with convolutional downsampling;
        # the text assigns the mean operation to the discriminator. Preserve
        # bit positions instead of making extraction invariant to duration.
        approximation_samples = (samples + 1) // 2
        if approximation_samples % bits:
            raise ValueError("Choose a fixed carrier length divisible by its payload length after DWT")
        ratio = approximation_samples // bits
        strides = []
        for divisor in (5, 3, 2):
            while ratio > 1 and ratio % divisor == 0:
                strides.append(divisor)
                ratio //= divisor
        if ratio > 1:
            strides.append(ratio)
        if not strides:
            strides = [1]
        self.downsample_strides = strides
        previous, head = channels + 1, []
        for index, stride in enumerate(strides):
            if index == len(strides) - 1 and decoder_head == "fixed_temporal_convolution_v1":
                head.append(nn.Conv1d(previous, 1, 15, stride=stride, padding=7))
            else:
                head.append(conv_block(previous, channels, stride=stride, instance=True))
            previous = channels
        if decoder_head == "fixed_global_convolution_v2":
            # The unpublished downsampling head is explored as a fixed
            # global convolution over the remaining `bits` time positions,
            # producing one signed value per output channel. This is still
            # a fixed-duration convolutional decoder, without time averaging
            # or SyncGuard-style frame-wise message broadcasting. It gives a
            # dense global message expansion access to the complete carrier.
            head.append(nn.Conv1d(channels, bits, bits, stride=bits))
            self.downsample_strides = [*strides, bits]
        self.downsample = nn.Sequential(*head)

    def signed(self, wave):
        # The paper's network accepts a fixed-length carrier. Attack-altered
        # inputs are left-aligned, right-zero-padded or tail-truncated; no time
        # rescaling, true-message search, or known-ratio compensation is used.
        wave = F.pad(wave, (0, max(0, self.samples - wave.shape[-1])))[..., :self.samples]
        approximation, _ = haar_analysis(wave)
        scale = approximation.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
        initial = (approximation / scale).unsqueeze(1)
        feature = self.input(initial)
        for block in self.blocks:
            feature = block(torch.cat([feature, initial], dim=1))
        projected = self.downsample(torch.cat([feature, initial], dim=1))
        decoded = (projected.squeeze(1) if self.decoder_head == "fixed_temporal_convolution_v1"
                   else projected.squeeze(-1)).float()
        if decoded.shape[-1] != self.bits:
            raise RuntimeError("The fixed convolutional extraction head must return one value per message position")
        return decoded

    def forward(self, wave):
        # Public adapter returns the 0/1 convention used by evaluate.py.
        # Training uses the paper's -1/+1 targets without changing its MSE.
        return (self.signed(wave) + 1) / 2


class DearDiscriminator(nn.Module):
    """Classifier on DWT approximation coefficients, as in DeAR Fig. 3."""
    def __init__(self):
        super().__init__()
        previous, layers = 1, []
        for channels in (16, 32, 64, 64):
            layers += [nn.utils.parametrizations.spectral_norm(
                nn.Conv1d(previous, channels, 15, stride=4, padding=7)), nn.LeakyReLU(.2)]
            previous = channels
        self.features = nn.Sequential(*layers)
        self.output = nn.utils.parametrizations.spectral_norm(nn.Conv1d(previous, 1, 1))

    def forward(self, approximation):
        return self.output(self.features(approximation.unsqueeze(1))).mean((1, 2)).float()


class DearModel(nn.Module):
    def __init__(self, bits=100, samples=250000, channels=32, layers=5,
                 decoder_head="fixed_temporal_convolution_v1", message_expansion="dense_linear"):
        super().__init__()
        if decoder_head not in ("fixed_temporal_convolution_v1", "fixed_global_convolution_v2"):
            raise ValueError("Unsupported DeAR decoder architecture")
        architecture = dict(bits=bits, samples=samples, channels=channels, layers=layers)
        self.config = dict(**architecture, decoder_head=decoder_head)
        if message_expansion != "dense_linear":
            self.config["message_expansion"] = message_expansion
        self.encoder = DearEncoder(**architecture, message_expansion=message_expansion)
        self.decoder = DearDecoder(**architecture, decoder_head=decoder_head)

    def forward(self, wave, message, distortion=None):
        marked_coefficients, original_coefficients, detail = self.encoder.coefficients(wave, message)
        marked = haar_synthesis(marked_coefficients, detail, wave.shape[-1])
        attacked = distortion(marked) if distortion is not None else marked
        decoded = self.decoder.signed(attacked)
        return marked, decoded, marked_coefficients, original_coefficients


class DearDistortion(nn.Module):
    """The complete DeAR DAR sequence; actual source RIR bank is mandatory."""
    def __init__(self, impulses, sample_rate=22050):
        super().__init__()
        if impulses.ndim != 2 or impulses.shape[0] == 0:
            raise ValueError("Supply the prepared, provenance-recorded impulse-response bank")
        self.register_buffer("impulses", impulses.float())
        # A windowed-sinc FIR is an explicit choice for the unpublished filter.
        t = torch.arange(257, dtype=torch.float32) - 128
        low = 2 * 1000 / sample_rate * torch.sinc(2 * 1000 / sample_rate * t)
        high = 2 * 4000 / sample_rate * torch.sinc(2 * 4000 / sample_rate * t)
        fir = (high - low) * torch.hann_window(257, periodic=False)
        self.register_buffer("bandpass", fir)

    def forward(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float()
            indices = torch.randint(len(self.impulses), (wave.shape[0],), device=wave.device)
            impulse = self.impulses[indices]
            length = wave.shape[-1] + impulse.shape[-1] - 1
            fft_size = 1 << (length - 1).bit_length()
            reverberated = torch.fft.irfft(torch.fft.rfft(wave, fft_size) *
                                          torch.fft.rfft(impulse, fft_size), fft_size)[..., :wave.shape[-1]]
            filtered = F.conv1d(reverberated[:, None], self.bandpass[None, None], padding=128).squeeze(1)
            snr = torch.rand(wave.shape[0], 1, device=wave.device) * 5 + 20
            sigma = filtered.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt() * 10 ** (-snr / 20)
            return filtered + torch.randn_like(filtered) * sigma
