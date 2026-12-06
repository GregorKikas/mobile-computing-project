"""Creates a SYNTHETIC smoke-test dataset in the Android export format, ONLY to check that the pipeline runs end to
end. Every metadata row carries "synthetic": true; train.py flags the run, evaluation reports are stamped as smoke
tests and both export scripts refuse such models.

Binary labels as written by the current app: ``lock`` (with a melody interval, annotation_source "synthetic") and
``not_lock`` with a negative subtype; negatives have varied durations (3-20 s), positives are 3 s, so a model can
only succeed by recognising the melody, not the duration.
Usage: python -m src.dataset.make_synthetic_smoke --out dataset/synthetic_smoke [--n 12]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.preprocessing.audio_io import write_wav
from src.preprocessing.features import SAMPLE_RATE

SUBTYPES = ["keypad", "unlock_melody", "door_open", "door_close", "background"]


def clip(label: str, sub: str | None, seconds: float, rng: np.random.Generator):
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    x = 0.005 * rng.standard_normal(n)
    s = rng.uniform(0.5, max(0.6, seconds - 1.5))
    def tone(f, start, dur, amp=0.2):
        m = (t >= start) & (t < start + dur)
        x[m] += amp * np.sin(2 * np.pi * f * t[m]) * np.hanning(m.sum())
    melody = None
    if label == "lock":
        for k, f in enumerate([2093, 2637, 3520, 4186]): tone(f * rng.uniform(0.99, 1.01), s + 0.12 * k, 0.11)
        melody = (round(s, 3), round(s + 0.47, 3))
    elif sub == "unlock_melody":
        for k, f in enumerate([4186, 3520, 2637, 2093]): tone(f, s + 0.12 * k, 0.11)
    elif sub == "keypad":
        f = rng.uniform(1450, 1700)
        for k in range(4): tone(f, s + 0.3 * k, 0.08)
    elif sub == "door_open":
        m = (t >= s) & (t < s + 0.6); x[m] += 0.05 * rng.standard_normal(m.sum()) * np.linspace(0, 1, m.sum())
    elif sub == "door_close":
        k = int(s * SAMPLE_RATE); m = 1600
        x[k:k + m] += 0.3 * np.exp(-np.arange(m) / 250) * rng.standard_normal(m)
    else:
        tone(rng.uniform(300, 1200), s, rng.uniform(0.1, 0.8), rng.uniform(0.02, 0.2))
    return x, melody


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="dataset/synthetic_smoke"); ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); rng = np.random.default_rng(0); meta = []
    plan = [("lock", None, 3.0)] * a.n + [("not_lock", SUBTYPES[i % len(SUBTYPES)], float(rng.choice([3, 8, 20]))) for i in range(2 * a.n)]
    for i, (label, sub, sec) in enumerate(plan):
        x, melody = clip(label, sub, sec, rng)
        rel = f"clips/{label}/{label}_synthetic_{i:03d}.wav"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        write_wav(out / rel, x)
        row = {"id": f"syn{i:03d}", "filename": rel, "label": label, "timestamp_ms": 1_000_000 * i, "door_id": "synthetic",
               "phone_position": ["hand", "pocket"][i % 2], "session_id": f"synthetic_s{i % 4}", "sample_rate": SAMPLE_RATE,
               "num_samples": len(x), "synthetic": True, "sensors": {}}
        if sub:
            row["negative_subtype"] = sub
        if melody:
            row.update({"melody_start_s": melody[0], "melody_end_s": melody[1], "annotation_source": "synthetic"})
        meta.append(row)
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(meta)} synthetic recordings to {out}")


if __name__ == "__main__":
    main()
