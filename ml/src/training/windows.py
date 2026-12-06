"""Fixed-length windows exactly as the phone analyses audio during monitoring.

Android (AudioEventProcessor) classifies every 1 s window [k * 0.5 s, k * 0.5 s + 1 s) of the microphone stream,
k = 0, 1, 2, ... (STREAM_HOP_SAMPLES = 8000 at 16 kHz). Python training, evaluation and the session replay use the
same grid. A recording shorter than one window yields no window (it is never zero-padded).

Window labels in a recording (times in seconds, window w = [s, s + 1)):
* recording WITH an annotated locking-melody interval m = [ms, me):
      lock       if overlap(w, m) >= LOCK_COVERAGE * min(|m|, 1 s)   (the window contains most of the melody)
      not_lock   if w does not touch [ms - GUARD_S, me + GUARD_S)
      ambiguous  otherwise (boundary windows: never used for training, reported separately)
* recording WITHOUT a lock melody (binary label not_lock): not_lock, except windows touching an annotated ambiguous
  region (e.g. truncated lock-melody tones in a door_close clip), which are ambiguous.
* lock recording WITHOUT melody annotation: unusable for window labels (the caller excludes it as "needs annotation").
Duration is never a feature: every window is 1 s of audio, whatever the recording length.
"""
from __future__ import annotations

import numpy as np

from src.preprocessing.features import SAMPLE_RATE, STREAM_HOP_SAMPLES, WINDOW_SAMPLES

LOCK_COVERAGE = 0.75
GUARD_S = 0.25
WIN_S = WINDOW_SAMPLES / SAMPLE_RATE
LOCK, NOT_LOCK, AMBIGUOUS = "lock", "not_lock", "ambiguous"


def window_starts(n_samples: int, hop: int = STREAM_HOP_SAMPLES) -> list[int]:
    """Start samples of all complete windows (same as the Android stream; no padding)."""
    if n_samples < WINDOW_SAMPLES:
        return []
    return list(range(0, n_samples - WINDOW_SAMPLES + 1, hop))


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def window_label(start_sample: int, melody: tuple[float, float] | None, ambiguous=()) -> str:
    s = start_sample / SAMPLE_RATE
    e = s + WIN_S
    for a0, a1, *_ in ambiguous:
        if _overlap(s, e, a0 - GUARD_S, a1 + GUARD_S) > 0:
            return AMBIGUOUS
    if melody is None:
        return NOT_LOCK
    ms, me = melody
    if _overlap(s, e, ms, me) >= LOCK_COVERAGE * min(me - ms, WIN_S) - 1e-9:
        return LOCK
    if _overlap(s, e, ms - GUARD_S, me + GUARD_S) == 0:
        return NOT_LOCK
    return AMBIGUOUS


def labelled_windows(rec, cap_negatives: int | None = None, rng: np.random.Generator | None = None) -> list[tuple[int, str]]:
    """(start_sample, label) for every window of [rec]; at most [cap_negatives] not_lock windows per recording
    (evenly spread, or random with [rng]) so one long negative recording cannot dominate training."""
    out = [(s, window_label(s, rec.melody, rec.ambiguous)) for s in window_starts(rec.num_samples)]
    if cap_negatives is not None:
        neg = [w for w in out if w[1] == NOT_LOCK]
        if len(neg) > cap_negatives:
            if rng is not None:
                keep = set(rng.choice(len(neg), cap_negatives, replace=False).tolist())
            else:
                keep = set(np.linspace(0, len(neg) - 1, cap_negatives).round().astype(int).tolist())
            kept = {neg[i][0] for i in keep}
            out = [w for w in out if w[1] != NOT_LOCK or w[0] in kept]
    return out
