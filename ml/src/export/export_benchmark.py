"""Writes DEBUG-build benchmark assets for a final_combined run's model (e.g. the monitoring model E0), so the existing
on-device benchmark (androidTest ExperimentBenchmarkTest -> ExperimentBenchmark.run) measures exactly that model.

Target: android/app/benchmark-assets/experiments/ (git-ignored; packaged ONLY into the debug build, application id
com.heardelock.debug, where it overrides assets/experiments/). The production (release) app is never affected.
Files: model_fp32.tflite and model_int8.tflite (byte copies of the evaluated files), model_metadata.json (class order and
decision rule), test_windows.bin/json (identical raw 1 s int16 windows for both models, with Python's p(lock) for parity),
and evaluation.json (marker only).
Windows: the run's FINAL-TEST labelled windows: every lock window plus evenly spaced not_lock windows (default 200 in total).

Usage: python -m src.export.export_benchmark --run final_combined_20261207/E0 [--n 200]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[3] / "android" / "app" / "benchmark-assets" / "experiments"


def main():
    from src.evaluation.evaluate import predict_tflite
    from src.experiments.final_combined import FINAL_TEST, load
    from src.preprocessing.features import WINDOW_SAMPLES, log_mel
    from src.training.prepare import build_windows, crop
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    d = Path("models") / a.run
    md = json.loads((d / "model_metadata.json").read_text(encoding="utf-8"))
    recs, audio, _, info = load()
    test = [r for r in recs if r.occasion in FINAL_TEST]   # same windows as the run's final test (a latency input set, not a new test claim)
    w = build_windows(test, audio, np.random.default_rng(0), train=False)
    lock = np.flatnonzero(w.y == 0); neg = np.flatnonzero(w.y == 1)
    keep = np.concatenate([lock, neg[np.linspace(0, len(neg) - 1, max(0, a.n - len(lock))).round().astype(int)]])
    raw = np.stack([np.round(crop(audio[w.rec[i]], int(w.start[i])) * 32768).clip(-32768, 32767).astype("<i2") for i in keep])
    assert raw.shape[1] == WINDOW_SAMPLES
    X = np.stack([log_mel(r.astype(np.float32) / 32768)[..., None] for r in raw]).astype(np.float32)
    py = {v: [round(float(p), 6) for p in predict_tflite(str(d / f"model_{v}.tflite"), X)[:, 0]] for v in ("fp32", "int8")}
    OUT.mkdir(parents=True, exist_ok=True)
    for v in ("fp32", "int8"):
        shutil.copy(d / f"model_{v}.tflite", OUT / f"model_{v}.tflite")
    (OUT / "model_metadata.json").write_text(json.dumps({**md, "benchmark_assets": True}, indent=1), encoding="utf-8")
    (OUT / "test_windows.bin").write_bytes(raw.tobytes())
    (OUT / "test_windows.json").write_text(json.dumps({
        "count": int(len(raw)), "samples_per_window": WINDOW_SAMPLES, "run": a.run,
        "labels": ["lock" if w.y[i] == 0 else "not_lock" for i in keep], "subtype": [str(w.subtype[i]) for i in keep],
        "source": "final-test labelled windows (all lock + evenly spaced not_lock)",
        "python_p_lock_fp32": py["fp32"], "python_p_lock_int8": py["int8"]}, indent=1), encoding="utf-8")
    (OUT / "evaluation.json").write_text(json.dumps({"run": a.run, "note": "debug-build benchmark assets only (no evaluation tables)"}), encoding="utf-8")
    agree = float(np.mean((np.array(py["fp32"]) >= md["decision"]["threshold"]) == (np.array(py["int8"]) >= md["decision"]["threshold"])))
    print(f"benchmark assets for {a.run}: {len(raw)} windows ({len(lock)} lock); FP32 {(d / 'model_fp32.tflite').stat().st_size} B "
          f"sha256 {hashlib.sha256((d / 'model_fp32.tflite').read_bytes()).hexdigest()[:16]}, INT8 {(d / 'model_int8.tflite').stat().st_size} B "
          f"sha256 {hashlib.sha256((d / 'model_int8.tflite').read_bytes()).hexdigest()[:16]}; Python FP32/INT8 decision agreement {agree:.4f} -> {OUT}")


if __name__ == "__main__":
    main()
