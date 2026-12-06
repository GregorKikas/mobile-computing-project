"""Creates a SYNTHETIC smoke-test dataset in the Android export format, ONLY to check that the
pipeline runs end to end. Every metadata row carries "synthetic": true; train.py propagates the flag,
evaluation reports are stamped as smoke tests and export_android.py refuses to ship such models.

Usage: python -m src.dataset.make_synthetic_smoke --out dataset/synthetic_smoke
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.preprocessing.audio_io import write_wav
from src.preprocessing.features import CLASS_LABELS, CLIP_SAMPLES, SAMPLE_RATE


def clip(label: str, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    x = 0.005 * rng.standard_normal(CLIP_SAMPLES)
    s = rng.uniform(0.5, 1.5)
    def tone(f, start, dur, amp=0.2):
        m = (t >= start) & (t < start + dur)
        x[m] += amp * np.sin(2 * np.pi * f * t[m]) * np.hanning(m.sum())
    if label == "lock":
        for k, f in enumerate([1047, 1319, 1568, 2093]): tone(f * rng.uniform(0.98, 1.02), s + 0.12 * k, 0.11)
    elif label == "door_open":
        m = (t >= s) & (t < s + 0.6); x[m] += 0.05 * rng.standard_normal(m.sum()) * np.linspace(0, 1, m.sum())
        tone(180, s, 0.5, 0.1)
    elif label == "door_close":
        k = int(s * SAMPLE_RATE); n = 1600
        x[k:k + n] += 0.3 * np.exp(-np.arange(n) / 250) * rng.standard_normal(n)
    else:
        kind = rng.integers(3)
        if kind == 0:    # unlock-like melody (descending): a hard negative, not a class
            for k, f in enumerate([2093, 1568, 1319, 1047]): tone(f * rng.uniform(0.98, 1.02), s + 0.12 * k, 0.11)
        elif kind == 1:  # keypad-like repeated tone
            f = rng.uniform(1400, 1700)
            for k in range(4): tone(f, s + 0.3 * k, 0.08)
        else:
            tone(rng.uniform(300, 3000), s, rng.uniform(0.1, 0.8), rng.uniform(0.02, 0.2))
    return x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="dataset/synthetic_smoke"); ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); rng = np.random.default_rng(0); meta = []
    for label in CLASS_LABELS:
        for i in range(a.n * (2 if label == "other" else 1)):
            sess = f"synthetic_s{i % 4}"
            rel = f"clips/{label}/{label}_synthetic_{i:03d}.wav"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            write_wav(out / rel, clip(label, rng))
            meta.append({"id": f"{label}{i:03d}", "filename": rel, "label": label, "timestamp_ms": 0, "door_id": "synthetic",
                         "phone_position": "none", "session_id": sess, "sample_rate": SAMPLE_RATE, "num_samples": CLIP_SAMPLES,
                         "synthetic": True, "sensors": {}})
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(meta)} synthetic clips to {out}")


if __name__ == "__main__":
    main()
