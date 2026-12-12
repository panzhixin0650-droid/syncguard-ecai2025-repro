"""Verify v3 paper-aligned architectures, TF32 default, anti-aliasing mask, attack sampling, radial gradients, and checkpoint loading."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".deps"), str(ROOT)]

from syncguard.attacks import TrainingDistortion
from syncguard.model import SyncGuard, make_discriminator, checkpoint_model_config
from syncguard.runtime import resolve_precision, configure_precision, autocast_for_precision

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
passed, skipped = 0, 0

# 1. Verify TF32 runtime precision policy (supported & disables BF16 autocast)
assert resolve_precision(override="tf32") == "tf32"
configure_precision("tf32")
assert not autocast_for_precision("tf32", device_type=device.type)._enabled
passed += 1
print("PASS runtime TF32 policy (autocast disabled, FP32 weights/activations)")

# 2. Verify loading frozen v4 primary checkpoint (weights_only=True), precision=tf32 & param counts
v4_ckpt = ROOT / "checkpoints/syncguard_v4_primary_32bit_ema196k.pt"
if v4_ckpt.exists():
    st = torch.load(v4_ckpt, map_location="cpu", weights_only=True)
    assert resolve_precision(st) == "tf32", f"Expected checkpoint precision tf32, got {resolve_precision(st)}"
    cfg = checkpoint_model_config(st)
    assert cfg.get("decoder_max_bin") == 340, f"Expected decoder_max_bin=340, got {cfg}"
    m_v4 = SyncGuard(**cfg).to(device).eval()
    m_v4.load_state_dict(st["model"])
    cnts = m_v4.parameter_counts()
    assert cnts == {"encoder": 696770, "decoder": 423793}, f"Unexpected param counts: {cnts}"
    with torch.no_grad():
        x_t = torch.randn(1, 22050, device=device) * 0.08
        w_t = torch.randint(0, 2, (1, 32), device=device).float()
        mk_t, dec_t = m_v4(x_t, w_t)
        assert torch.isfinite(mk_t).all() and torch.isfinite(dec_t).all()
    passed += 1
    print(f"PASS frozen v4 checkpoint load & forward: step={st.get('step')} cfg={cfg}")
else:
    skipped += 1
    print(f"SKIP frozen v4 checkpoint missing: {v4_ckpt}")

# 3. Verify optional backward-compatible loading of legacy v2 checkpoint
v2_ckpt = ROOT / "checkpoints/syncguard_primary_32bit_ema140k.pt"
if v2_ckpt.exists():
    st2 = torch.load(v2_ckpt, map_location="cpu", weights_only=True)
    cfg2 = checkpoint_model_config(st2)
    m_old = SyncGuard(**cfg2).to(device).eval()
    m_old.load_state_dict(st2["model"])
    passed += 1
    print(f"PASS backward-compat load v2: {cfg2}")
else:
    skipped += 1
    print(f"SKIP legacy v2 checkpoint missing: {v2_ckpt}")

# 4. Verify Decoder receiver anti-aliasing mask (decoder_max_bin=340 -> exact invariance to >7.32 kHz bins)
torch.manual_seed(42)
m_aa = SyncGuard(bits=32, channels=56, encoder_norm="batch", decoder_norm="instance",
                 energy_norm="global", embedding_parameterization="sqrt_relative",
                 input_normalize=True, decoder_max_bin=340).to(device).eval()
with torch.no_grad():
    sig = torch.randn(2, 22050, device=device) * 0.08
    stft_s = m_aa.decoder.spectral.stft(sig).abs()
    stft_perturbed = stft_s.clone()
    stft_perturbed[:, 340:, :] += 5.0 * torch.randn_like(stft_s[:, 340:, :]).abs()
    masked_a = stft_s * m_aa.decoder.freq_mask
    masked_b = stft_perturbed * m_aa.decoder.freq_mask
    diff_aa = float((masked_a - masked_b).abs().max().item())
    assert diff_aa == 0.0 and m_aa.decoder.freq_mask.shape[1] == 513, f"Anti-aliasing mask failed: diff={diff_aa}"
    assert float(m_aa.decoder.freq_mask[:, :340, :].min().item()) == 1.0
    assert float(m_aa.decoder.freq_mask[:, 340:, :].max().item()) == 0.0
passed += 1
print(f"PASS decoder_max_bin=340 anti-aliasing mask exact out-of-band zeroing: diff={diff_aa:.1e}")

# 5. Verify paper_30_30_noise & paper_30_30_speed_balanced attack weights, zero held-out * leakage, & identity passthrough
td = TrainingDistortion(seed=20261017, profile="paper_30_30_noise", ps_continuous_prob=0.85)
wmap = dict(td.probabilities)
expected = {"ps": 0.30, "noise": 0.30, "tsm": 0.10, "mp3": 0.10, "requant": 0.05, "crop": 0.05, "resample": 0.05, "amplitude": 0.05}
assert wmap == expected and abs(sum(wmap.values()) - 1.0) < 1e-9, f"Unexpected attack weights: {wmap}"
td_v4 = TrainingDistortion(seed=20261017, profile="paper_30_30_speed_balanced", ps_continuous_prob=0.70)
wmap_v4 = dict(td_v4.probabilities)
assert abs(sum(wmap_v4.values()) - 1.0) < 1e-9 and "jitter" not in wmap_v4 and "lowpass" not in wmap_v4
probe_s = torch.randn(1, 22050, device=device) * 0.05
sp_out = td_v4.time_pitch.speed_resample(probe_s, 1.01)
assert torch.isfinite(sp_out).all() and sp_out.shape[-1] == round(22050 / 1.01)
assert "jitter" not in wmap and "lowpass" not in wmap
td_nops = TrainingDistortion(seed=20261017, exclude="ps", profile="paper_30_30_noise")
probe = torch.randn(1, 22050, device=device) * 0.05
saw_excluded = False
for k in range(30):
    out = td_nops(probe, step_key=k)
    assert not td_nops.last.startswith(("jitter", "lowpass")), f"Held-out leaked: {td_nops.last}"
    if td_nops.last == "excluded_ps:identity":
        assert torch.equal(out, probe), "Excluded slot must return exact identity"
        saw_excluded = True
assert saw_excluded, "Expected at least one excluded_ps:identity slot in 30 draws"
passed += 1
print("PASS paper_30_30_noise weights, zero held-out * leakage, & identity passthrough")

# 6. Verify all 4 Pilot-2 arms: param counts, forward/backward finite, and radial gradient check
arms = {
    "A_timbre_raw": (dict(block_style="timbre", encoder_norm="instance_noaffine", decoder_norm="instance_noaffine",
                          energy_norm="none", embedding_parameterization="additive", input_normalize=False), "linear_spectral"),
    "B_timbre_scaled": (dict(block_style="timbre", encoder_norm="instance_noaffine", decoder_norm="instance_noaffine",
                             energy_norm="global", embedding_parameterization="additive", input_normalize=True), "linear_spectral_scaled"),
    "C_framegn_add": (dict(block_style="default", encoder_norm="frame_gn", decoder_norm="frame_gn",
                           energy_norm="global", embedding_parameterization="additive", input_normalize=True), "linear_spectral_scaled"),
    "D_bnin_add": (dict(block_style="default", encoder_norm="batch", decoder_norm="instance",
                        energy_norm="global", embedding_parameterization="additive", input_normalize=True), "linear_spectral_scaled"),
}
torch.manual_seed(0)
x = torch.randn(2, 22050, device=device) * 0.08
w = torch.randint(0, 2, (2, 32), device=device).float()
for name, (cfg, d_kind) in arms.items():
    m = SyncGuard(bits=32, channels=56, **cfg).to(device)
    d = make_discriminator(d_kind).to(device)
    cnts = m.parameter_counts()
    mk, dec = m(x, w)
    loss = F.mse_loss(mk, x) + 0.01 * F.mse_loss(dec, w) + 0.01 * F.logsigmoid(-d(mk)).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    rad_msg = "raw-scale (N/A)"
    if cfg["energy_norm"] == "global":
        m.eval()
        xr = x[:1].detach().clone().requires_grad_(True)
        ld = F.mse_loss(m.decoder(xr), w[:1])
        g = torch.autograd.grad(ld, xr)[0]
        ag_rad = float((g * xr).sum().item())
        eps = 1e-2
        with torch.no_grad():
            fd_rad = (F.mse_loss(m.decoder(xr * (1 + eps)), w[:1]).item() - F.mse_loss(m.decoder(xr * (1 - eps)), w[:1]).item()) / (2 * eps)
        assert abs(ag_rad) < 1e-5 and abs(fd_rad) < 5e-4, f"Radial grad mismatch in {name}: ag={ag_rad} fd={fd_rad}"
        rad_msg = f"ag={ag_rad:+.2e} fd={fd_rad:+.2e} PASS"
    passed += 1
    print(f"PASS {name:16s} | Enc={cnts['encoder']/1e6:.4f}M Dec={cnts['decoder']/1e6:.4f}M | radial: {rad_msg}")

print(f"\nSUMMARY: {passed} PASSED, {skipped} SKIPPED (device={device})")
