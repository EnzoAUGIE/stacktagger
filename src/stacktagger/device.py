"""Compute device selection (``cuda`` -> ``mps`` -> ``cpu``) with a lazy torch import."""

from __future__ import annotations


def get_device(preference: str = "auto") -> str:
    """Return ``preference`` as is, or the best available device when it is ``"auto"``.

    Returns ``"cpu"`` when torch is not installed.
    """
    if preference != "auto":
        return preference
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
