"""Generates deterministic parity vectors for the Kotlin unit test (FeatureParityTest).

Writes to android/app/src/test/resources/parity/:
  parity_input.wav     1.5 s int16 mono 16 kHz synthetic signal (tones, chirp, click, noise; seed 1234)
  parity_logmel.csv    98 x 64 log-mel of samples [0, 16000)  (Python reference)
  parity_onsets.txt    onset-gate sample indices for the whole file
Run: python -m src.preprocessing.make_parity_vectors
"""
from pathlib import Path

import numpy as np

from src.preprocessing.audio_io import write_wav, read_wav
from src.preprocessing.features import SAMPLE_RATE, log_mel
from src.preprocessing.onset import detect_onsets

OUT = Path(__file__).resolve().parents[3] / "android" / "app" / "src" / "test" / "resources" / "parity"


def synth() -> np.ndarray:
    rng = np.random.default_rng(1234)
    n = int(1.5 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    x = 0.003 * rng.standard_normal(n)
    # two-tone "melody" burst at 0.3 s, chirp at 0.7 s, click at 1.1 s
    for start, f in [(0.30, 1320.0), (0.42, 1760.0)]:
        m = (t >= start) & (t < start + 0.1)
        x[m] += 0.25 * np.sin(2 * np.pi * f * t[m]) * np.hanning(m.sum())
    m = (t >= 0.7) & (t < 0.95)
    x[m] += 0.2 * np.sin(2 * np.pi * (300 + 6000 * (t[m] - 0.7)) * t[m])
    k = int(1.1 * SAMPLE_RATE)
    x[k:k + 80] += 0.6 * np.exp(-np.arange(80) / 12.0) * rng.choice([-1, 1], 80)
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_wav(OUT / "parity_input.wav", synth())
    x, sr, ch, _ = read_wav(OUT / "parity_input.wav")  # re-read: quantised exactly like the phone sees it
    assert sr == SAMPLE_RATE and ch == 1
    lm = log_mel(x[:SAMPLE_RATE])
    np.savetxt(OUT / "parity_logmel.csv", lm, delimiter=",", fmt="%.6f")
    onsets = detect_onsets(x)
    (OUT / "parity_onsets.txt").write_text("\n".join(map(str, onsets)) + "\n")
    print(f"log-mel {lm.shape}, onsets {onsets} -> {OUT}")


if __name__ == "__main__":
    main()
