"""Audio loading, anti-aliased resampling, uniform pocket trimming, and simulated domain-shift helpers."""
from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

DEFAULT_RAW_SR = 22_050


def load_wav(path: str | Path, target_sr: int | None = None, trim_leading_zeros: bool = False) -> tuple[np.ndarray, int]:
    """Load a mono PCM WAV as float32 in [-1, 1] and optionally resample via polyphase FIR."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float32)
    if trim_leading_zeros:
        nz = count_leading_zeros(x)
        x = x[nz:]
    if target_sr is not None and target_sr != sr:
        x = resample_audio(x, sr, target_sr)
        sr = target_sr
    return x, sr


def count_leading_zeros(x: np.ndarray) -> int:
    """Count consecutive exact-zero samples at the start of a waveform."""
    if len(x) == 0:
        return 0
    nz = np.flatnonzero(x != 0.0)
    return int(nz[0]) if len(nz) else len(x)


def resample_audio(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased polyphase resampling."""
    if orig_sr == target_sr:
        return np.asarray(x, dtype=np.float32)
    g = math.gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    y = resample_poly(x.astype(np.float64), up, down)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def trim_clip(x: np.ndarray, sr: int, start_s: float = 4.5, end_s: float = 3.5) -> np.ndarray:
    """Uniformly trim start_s from beginning and end_s from end (for pocket handling noise)."""
    i0 = int(round(start_s * sr))
    i1 = len(x) - int(round(end_s * sr))
    if i1 <= i0:
        raise ValueError(f"Clip too short ({len(x) / sr:.2f}s) for trim ({start_s}s, {end_s}s)")
    return x[i0:i1].copy()


def slice_seconds(x: np.ndarray, sr: int, start_s: float, end_s: float, pad_to_min_s: float = 0.0) -> np.ndarray:
    """Extract [start_s, end_s) from x, optionally symmetrically padding to pad_to_min_s."""
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(x), int(round(end_s * sr)))
    seg = x[i0:i1]
    if pad_to_min_s > 0.0:
        min_len = int(round(pad_to_min_s * sr))
        if len(seg) < min_len:
            need = min_len - len(seg)
            left = need // 2
            right = need - left
            # Prefer real surrounding context when available, zero-pad only at file boundaries.
            ctx_l = max(0, i0 - left)
            ctx_r = min(len(x), i1 + right)
            seg = x[ctx_l:ctx_r]
            if len(seg) < min_len:
                pad_l = max(0, left - (i0 - ctx_l))
                pad_r = min_len - len(seg) - pad_l
                seg = np.pad(seg, (pad_l, max(0, pad_r)))
    return np.asarray(seg, dtype=np.float32)


# --- Simulated mobile domain shifts (explicitly flagged as simulated in experiments) ---

def sim_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Simulate pocket muffling via 2nd-order Butterworth low-pass (matches prepare.py style)."""
    sos = butter(2, cutoff_hz, btype="low", fs=sr, output="sos")
    return np.clip(sosfilt(sos, x.astype(np.float64)), -1.0, 1.0).astype(np.float32)


def sim_gain(x: np.ndarray, gain_db: float) -> np.ndarray:
    """Simulate quieter distance / mic sensitivity shift."""
    return np.clip(x * (10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)


def sim_add_noise(
    x: np.ndarray,
    sr: int,
    bg: np.ndarray,
    snr_db: float,
    active_span_s: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix a random slice of real ambient background noise at target SNR over active_span_s."""
    if len(bg) <= len(x):
        repeats = int(np.ceil(len(x) / max(1, len(bg)))) + 1
        bg_pool = np.tile(bg, repeats)
    else:
        bg_pool = bg
    off = int(rng.integers(0, len(bg_pool) - len(x)))
    noise = bg_pool[off : off + len(x)].astype(np.float64)
    a0 = max(0, int(round(active_span_s[0] * sr)))
    a1 = min(len(x), int(round(active_span_s[1] * sr)))
    if a1 <= a0:
        a0, a1 = 0, len(x)
    p_sig = float(np.mean(x[a0:a1].astype(np.float64) ** 2)) + 1e-12
    p_noi = float(np.mean(noise[a0:a1] ** 2)) + 1e-12
    scale = math.sqrt(p_sig / (p_noi * (10.0 ** (snr_db / 10.0))))
    return np.clip(x.astype(np.float64) + scale * noise, -1.0, 1.0).astype(np.float32)


def sim_pitch_shift(x: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Simulate unseen lock brand with shifted pitch (semitones)."""
    y = librosa.effects.pitch_shift(x.astype(np.float32), sr=sr, n_steps=n_steps)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def sim_time_stretch(x: np.ndarray, rate: float) -> np.ndarray:
    """Simulate unseen lock brand with faster/slower tempo (rate < 1 slows down)."""
    y = librosa.effects.time_stretch(x.astype(np.float32), rate=rate)
    return np.clip(y, -1.0, 1.0).astype(np.float32)
