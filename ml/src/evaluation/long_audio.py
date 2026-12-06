"""EVALUATION-ONLY replay of long continuous recordings (e.g. the feasibility-experiment audio: walking, keypad entry,
unlock melodies, door chimes, real lock melodies). These recordings are never used for training.

Reference: locking-melody intervals proposed by the same tone rule as the annotations (dataset/annotate_lock.py,
``auto_tone_v1``) on the full recording — a PROXY reference, not manual annotation.
Replay: every 1 s window on the 0.5 s grid -> model -> lock-event rule in CONTINUING mode (no stop, de-duplicated,
refractory), i.e. everything the phone would have reported over the whole recording.
Reports: melodies with an event within [start, end + 3 s] (detected), delays, and every other event = FALSE lock
event; false events per hour of audio outside the melodies.

Usage: python -m src.evaluation.long_audio --run bin1 --wav <a.wav> [--wav <b.wav>] [--tflite models/bin1/model_int8.tflite --tag int8]
Writes models/<run>/long_audio_<tag>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset.annotate_lock import lock_melodies
from src.evaluation.session import replay
from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import SAMPLE_RATE, log_mel
from src.training.windows import window_starts


def run_file(wav: str, probs_fn, threshold: float, consecutive: int, late_s: float = 3.0) -> dict:
    x, sr, _, _ = read_wav(wav)
    assert sr == SAMPLE_RATE, f"{wav}: {sr} Hz"
    melodies = lock_melodies(x)
    starts = window_starts(len(x))
    X = np.stack([log_mel(x[s:s + SAMPLE_RATE])[..., None] for s in starts]).astype(np.float32)
    p = probs_fn(X)[:, 0]
    st = np.array(starts) / SAMPLE_RATE
    events = replay(st, p, threshold, consecutive, stop_after_lock=False, timeout_s=1e9)
    used, det = set(), []
    for ms, me in melodies:
        hit = next((i for i, e in enumerate(events) if i not in used and ms <= e.decision_s <= me + late_s), None)
        if hit is not None:
            used.add(hit); det.append(round(events[hit].decision_s - ms, 3))
    false = [round(e.decision_s, 2) for i, e in enumerate(events) if i not in used]
    dur = len(x) / SAMPLE_RATE
    neg_h = (dur - sum(me - ms for ms, me in melodies)) / 3600
    return {"file": Path(wav).parent.name + "/" + Path(wav).name, "duration_s": round(dur, 1), "reference_melodies": len(melodies),
            "detected": len(det), "missed": len(melodies) - len(det), "delays_s": det, "events": len(events),
            "false_events": len(false), "false_event_times_s": false, "false_events_per_hour": len(false) / neg_h if neg_h > 0 else None,
            "windows": len(starts), "max_p_lock_outside_melodies": float(max([pp for s, pp in zip(st, p) if not any(ms - 1.25 <= s <= me + 0.25 for ms, me in melodies)], default=0.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bin1"); ap.add_argument("--wav", action="append", required=True)
    ap.add_argument("--tflite", default=None); ap.add_argument("--tag", default="keras")
    a = ap.parse_args()
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    T, K = cfg["decision"]["threshold"], cfg["decision"]["consecutive"]
    if a.tflite:
        from src.evaluation.evaluate import predict_tflite
        fn = lambda X: predict_tflite(a.tflite, X)
    else:
        import tensorflow as tf
        m = tf.keras.models.load_model(d / "model.keras"); fn = lambda X: m.predict(X, verbose=0)
    files = [run_file(w, fn, T, K) for w in a.wav]
    tot = {k: sum(f[k] for f in files) for k in ("duration_s", "reference_melodies", "detected", "missed", "false_events")}
    neg_h = sum(f["duration_s"] for f in files) / 3600
    out = {"run": a.run, "tag": a.tag, "decision": cfg["decision"], "reference": "auto_tone_v1 proxy (not manual)",
           "use": "evaluation only, never training", "files": files, "total": tot,
           "false_events_per_hour_total": tot["false_events"] / neg_h if neg_h else None}
    (d / f"long_audio_{a.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
    for f in files:
        print(f["file"], {k: f[k] for k in ("duration_s", "reference_melodies", "detected", "missed", "delays_s", "false_events", "false_event_times_s", "max_p_lock_outside_melodies")})


if __name__ == "__main__":
    main()
