"""Turns recordings into labelled 1 s log-mel windows on the same 0.5 s grid the phone uses (training/windows.py).

* Only windows labelled lock / not_lock are used; ambiguous (boundary) windows are dropped and counted.
* At most ``cap_negatives`` not_lock windows per recording, so a long negative recording cannot dominate.
* Augmentation (training split only) acts on the waveform before feature extraction: small time shifts that keep
  the label (lock windows stay on the melody), pocket low-pass, gain, and background noise from not_lock recordings.
* Every window carries its recording id (the split/grouping unit), original label, subtype and phone position.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt

from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from src.training.windows import AMBIGUOUS, LOCK, NOT_LOCK, labelled_windows, window_label

_LP = {fc: butter(2, fc, btype="low", fs=SAMPLE_RATE, output="sos") for fc in (1500, 2500, 4000)}
SHIFT = 1600       # +-0.1 s jitter for augmented not_lock copies (label re-checked after the shift)
LOCK_SHIFT = 4000  # +-0.25 s for lock copies: other real crops that still cover the melody (label re-checked)
LOCK_AUG_FACTOR = 4  # lock windows get n_aug * 4 augmented copies (a 3 s lock clip has only ~1 lock window on the grid)


@dataclass
class Windows:
    X: np.ndarray
    y: np.ndarray                       # 0 = lock, 1 = not_lock
    rec: np.ndarray                     # recording id per window
    start: np.ndarray                   # start sample in the recording
    subtype: np.ndarray                 # negative subtype or "" / "unspecified"
    position: np.ndarray
    original: np.ndarray
    ambiguous_dropped: int = 0
    per_recording: dict = field(default_factory=dict)


def load_audio(recs) -> dict[str, np.ndarray]:
    return {r.id: read_wav(r.path)[0] for r in recs}


def crop(x: np.ndarray, start: int) -> np.ndarray:
    start = int(np.clip(start, 0, len(x) - WINDOW_SAMPLES))
    return x[start:start + WINDOW_SAMPLES]


def augment(x: np.ndarray, rng: np.random.Generator, noise_pool: list[np.ndarray]) -> np.ndarray:
    y = x.copy()
    if rng.random() < 0.5:                       # pocket / muffled
        y = sosfilt(_LP[rng.choice(list(_LP))], y)
    y = y * 10 ** (rng.uniform(-6, 6) / 20)      # gain
    if noise_pool and rng.random() < 0.6:        # background noise at 0-20 dB SNR
        n = noise_pool[rng.integers(len(noise_pool))]
        n = crop(n, int(rng.integers(0, max(1, len(n) - WINDOW_SAMPLES))))
        ps, pn = np.mean(y ** 2) + 1e-12, np.mean(n ** 2) + 1e-12
        y = y + n * np.sqrt(ps / (pn * 10 ** (rng.uniform(0, 20) / 10)))
    return np.clip(y, -1, 1).astype(np.float32)


def build_windows(recs, audio: dict[str, np.ndarray], rng: np.random.Generator, train: bool, n_aug: int = 2,
                  cap_negatives: int | None = 40, noise_pool: list[np.ndarray] | None = None) -> Windows:
    X, y, ids, starts, subs, pos, orig = [], [], [], [], [], [], []
    dropped = 0
    per = {}
    for r in recs:
        x = audio[r.id]
        wins = labelled_windows(r, cap_negatives if train else None, rng if train else None)
        dropped += sum(1 for _, lab in wins if lab == AMBIGUOUS)
        use = [(s, lab) for s, lab in wins if lab != AMBIGUOUS]
        per[r.id] = {"lock": sum(1 for _, l in use if l == LOCK), "not_lock": sum(1 for _, l in use if l == NOT_LOCK),
                     "ambiguous": sum(1 for _, l in wins if l == AMBIGUOUS)}
        for s, lab in use:
            variants = [crop(x, s)]
            if train:
                shift, copies = (LOCK_SHIFT, n_aug * LOCK_AUG_FACTOR) if lab == LOCK else (SHIFT, n_aug)
                for _ in range(copies):
                    s2 = int(np.clip(s + rng.integers(-shift, shift + 1), 0, len(x) - WINDOW_SAMPLES))
                    if window_label(s2, r.melody, r.ambiguous) == lab:   # never let a shift change the label
                        variants.append(augment(crop(x, s2), rng, noise_pool or []))
            for v in variants:
                X.append(log_mel(v)[..., None]); y.append(0 if lab == LOCK else 1); ids.append(r.id); starts.append(s)
                subs.append(r.subtype or ("" if r.label == "lock" else "unspecified")); pos.append(r.position); orig.append(r.original_label)
    if not X:
        return Windows(np.zeros((0, 98, 64, 1), np.float32), np.zeros(0, int), np.array([]), np.zeros(0, int),
                       np.array([]), np.array([]), np.array([]), dropped, per)
    return Windows(np.stack(X).astype(np.float32), np.array(y), np.array(ids), np.array(starts), np.array(subs),
                   np.array(pos), np.array(orig), dropped, per)
