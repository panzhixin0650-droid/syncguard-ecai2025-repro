"""Explicit, checkpointed arithmetic precision for training and inference."""
import torch


def resolve_precision(state=None, override=None):
    state = state or {}
    precision = override or state.get("precision") or state.get("args", {}).get("precision") or "bfloat16"
    if precision not in ("bfloat16", "float32", "tf32"):
        raise ValueError(f"Unsupported arithmetic precision: {precision}")
    return precision


def configure_precision(precision):
    resolve_precision(override=precision)
    # float32 disables TF32 (full IEEE FP32); tf32 keeps FP32 weights/activations/grads with TF32 tensor cores.
    allow_tf32 = precision != "float32"
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def autocast_for_precision(precision, device_type="cuda"):
    resolve_precision(override=precision)
    return torch.autocast(device_type, dtype=torch.bfloat16, enabled=precision == "bfloat16")
