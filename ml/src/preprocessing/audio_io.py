from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def read_wav(path: str | Path) -> tuple[np.ndarray, int, int, str]:
    """Returns (float32 mono samples in [-1,1], sample_rate, channels, subtype)."""
    info = sf.info(str(path))
    data, sr = sf.read(str(path), dtype="int16", always_2d=True)
    mono = data[:, 0].astype(np.float32) / 32768.0
    return mono, sr, info.channels, info.subtype


def write_wav(path: str | Path, samples_float: np.ndarray, sr: int = 16_000) -> None:
    x = np.clip(np.round(np.asarray(samples_float) * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(str(path), x, sr, subtype="PCM_16")
