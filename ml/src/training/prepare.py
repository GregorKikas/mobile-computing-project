"""Turns validated 3 s clips into 1 s log-mel training windows, placed exactly like the phone places
inference windows: start = onset - 0.2 s (OnsetGate mirror). Clips without an onset fall back to the
loudest 20 ms frame. Augmentation (training split only) acts on the waveform before feature extraction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import CLASS_LABELS, PRE_ONSET_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from src.preprocessing.onset import FRAME, detect_onsets


@dataclass
class Window:
    clip_id: str
    group: str
    label: int
    start: int


def window_starts(x: np.ndarray, max_windows: int = 3) -> list[int]:
    onsets = detect_onsets(x)
    if not onsets:
        e = [np.mean(x[i:i + FRAME] ** 2) for i in range(0, len(x) - FRAME + 1, FRAME)]
        onsets = [int(np.argmax(e)) * FRAME]
    starts = []
    for o in onsets[:max_windows]:
        s = min(max(0, o - PRE_ONSET_SAMPLES), len(x) - WINDOW_SAMPLES)
        starts.append(s)
    return starts


def crop(x: np.ndarray, start: int) -> np.ndarray:
    start = int(np.clip(start, 0, len(x) - WINDOW_SAMPLES))
    return x[start:start + WINDOW_SAMPLES]


_LP = {fc: butter(2, fc, btype="low", fs=SAMPLE_RATE, output="sos") for fc in (1500, 2500, 4000)}


def augment(x: np.ndarray, rng: np.random.Generator, noise_pool: list[np.ndarray]) -> np.ndarray:
    y = x.copy()
    if rng.random() < 0.5:   # pocket / muffled: low-pass
        y = sosfilt(_LP[rng.choice(list(_LP))], y)
    y = y * 10 ** (rng.uniform(-6, 6) / 20)  # gain
    if noise_pool and rng.random() < 0.6:     # background noise at 0-20 dB SNR
        n = noise_pool[rng.integers(len(noise_pool))]
        n = crop(n, int(rng.integers(0, max(1, len(n) - WINDOW_SAMPLES))))
        ps, pn = np.mean(y ** 2) + 1e-12, np.mean(n ** 2) + 1e-12
        snr = rng.uniform(0, 20)
        y = y + n * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    return np.clip(y, -1, 1).astype(np.float32)


def build_windows(rows: list[dict], audio: dict[str, np.ndarray], rng: np.random.Generator, train: bool,
                  n_aug: int = 4, noise_pool: list[np.ndarray] | None = None, jitter: int = 1600):
    """Returns X [N, 98, 64, 1], y [N], groups [N], clip ids [N]."""
    X, y, g, ids = [], [], [], []
    for r in rows:
        x = audio[r["id"]]
        lab = CLASS_LABELS.index(r["label"])
        starts = window_starts(x)
        if r["label"] == "other":  # negatives: onset windows (hard negatives) + random windows
            starts = starts + [int(rng.integers(0, len(x) - WINDOW_SAMPLES)) for _ in range(2)]
        for s in starts:
            variants = [crop(x, s)]
            if train:
                for _ in range(n_aug):
                    variants.append(augment(crop(x, s + int(rng.integers(-jitter, jitter + 1))), rng, noise_pool or []))
            for v in variants:
                X.append(log_mel(v)[..., None]); y.append(lab); g.append(r.get("session_id", r["id"])); ids.append(r["id"])
    return np.stack(X).astype(np.float32), np.array(y), np.array(g), np.array(ids)


def load_audio(rows: list[dict]) -> dict[str, np.ndarray]:
    out = {}
    for r in rows:
        x, sr, ch, _ = read_wav(r["_path"])
        assert sr == SAMPLE_RATE and ch == 1
        out[r["id"]] = x
    return out
