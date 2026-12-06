"""Log-mel feature specification -- MUST stay identical to
android/app/src/main/java/com/heardelock/audio/LogMelProcessor.kt (see MODEL_DEVELOPMENT.md).

  sample rate 16 kHz, float input = int16 / 32768
  frames: 400-sample window (25 ms), 160 hop (10 ms), NO centre padding -> 98 frames per 1 s
  periodic Hann window (length 400), zero-padded on the right to n_fft = 512
  power spectrum |X|^2 -> 257 bins
  64 triangular mel filters, HTK mel scale, 0..8000 Hz, no area normalisation (librosa htk=True, norm=None)
  natural log: ln(mel + 1e-6)
Output: float32 array [n_frames, 64].
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
WIN_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512
N_BINS = N_FFT // 2 + 1
N_MELS = 64
F_MIN = 0.0
F_MAX = 8_000.0
LOG_EPS = 1e-6
WINDOW_SAMPLES = SAMPLE_RATE
N_FRAMES = 1 + (WINDOW_SAMPLES - WIN_LENGTH) // HOP_LENGTH  # 98
PRE_ONSET_SAMPLES = 3_200
CLIP_SAMPLES = 3 * SAMPLE_RATE
# Sound classes = model output order (must equal android AudioConfig.CLASS_LABELS). 2026-12-06: `unlock` removed as a
# class; unlock melodies and keypad tones are recorded as `other` (hard negatives).
CLASS_LABELS = ["lock", "door_open", "door_close", "other"]
# Labels of earlier class sets: such clips are kept unchanged, reported by the validator and excluded from training.
# They are never relabelled automatically.
LEGACY_LABELS = {"unlock": "removed 2026-12-06 (unlock melodies and keypad tones are now 'other')"}


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """[N_MELS, N_BINS] float64 triangular filters."""
    mels = np.linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2)
    hz = mel_to_hz(mels)
    bin_hz = np.arange(N_BINS, dtype=np.float64) * SAMPLE_RATE / N_FFT
    fb = np.zeros((N_MELS, N_BINS), dtype=np.float64)
    for m in range(N_MELS):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bin_hz - lo) / (c - lo)
        down = (hi - bin_hz) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FB = mel_filterbank()
_WINDOW = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN_LENGTH) / WIN_LENGTH)


def log_mel(samples: np.ndarray) -> np.ndarray:
    """samples: float array in [-1, 1] (any length >= 400). Returns [frames, 64] float32."""
    x = np.asarray(samples, dtype=np.float64)
    n_frames = 1 + (len(x) - WIN_LENGTH) // HOP_LENGTH
    idx = np.arange(WIN_LENGTH)[None, :] + HOP_LENGTH * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = spec.real ** 2 + spec.imag ** 2
    mel = power @ _FB.T
    return np.log(mel + LOG_EPS).astype(np.float32)


def int16_to_float(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32) / 32768.0
