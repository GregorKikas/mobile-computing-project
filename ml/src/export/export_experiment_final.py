"""Exports a final_combined run (e.g. the monitoring model E0) as the Experiments-screen assets of the app.

Target: android/app/experiment-assets/experiments/ (git-ignored; the Experiments screen only, never monitoring).
Every value comes from the run's own files; nothing is typed in:
  evaluation.json              the FULL final-test evaluation (results.json): window metrics, confusion matrix, sessions,
                               false lock events and negative audio, sizes; selection described (no CV table)
  model_fp32.tflite / model_int8.tflite / model_metadata.json   byte copies of the evaluated models
  device_benchmark_pixel7a.json the MEASURED Pixel 7a benchmark (device_benchmark_pixel7a.json of the run), tagged with
                               the run, the benchmark window subset and the FP32/INT8 decision agreement on that subset
  test_windows.bin / .json     the identical windows the benchmark used (export_benchmark.py: android/app/benchmark-assets/)
The 200-window benchmark subset is NOT the accuracy result: the screen shows it separately.

Usage: python -m src.export.export_experiment_final --run final_combined_20261207/E0
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "android" / "app" / "experiment-assets" / "experiments"
BENCH_ASSETS = ROOT / "android" / "app" / "benchmark-assets" / "experiments"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
    d = Path("models") / a.run
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    md = json.loads((d / "model_metadata.json").read_text(encoding="utf-8"))
    bench = json.loads((d / "device_benchmark_pixel7a.json").read_text(encoding="utf-8"))
    tw = json.loads((BENCH_ASSETS / "test_windows.json").read_text(encoding="utf-8"))
    if tw.get("run") != a.run:
        raise SystemExit(f"benchmark windows belong to {tw.get('run')}, not {a.run}: run export_benchmark.py first")
    T = res["decision"]["threshold"]

    def block(ft):
        s = {k: v for k, v in ft["session"].items() if k != "recordings"}
        s["false_lock_events"] = ft["false_events"]                       # continuing mode, all negative recordings
        s["negative_audio_s"] = round(ft["negative_audio_min"] * 60, 1)
        s["false_alarms_per_hour"] = ft["false_events_per_hour"]
        s["false_alarms_per_hour_note"] = f"{ft['negative_audio_min']} min of negative audio: too little for a reliable rate"
        return {"window": ft["window"], "session": s}
    test = res["data"]["test"]
    ev = {
        "run": a.run, "selected_model": "cnn (four-block CNN, E0 = no background mixing)",
        "split_type": "final test = new sessions never used before (" + ", ".join(res["test_sessions"]) + ")",
        "decision": {k: v for k, v in res["decision"].items() if k != "grid"},
        "cv": {},
        "selection_note": f"leave-one-session-out on {len(res['dev_sessions'])} development sessions (Door 1 Pixel + Door 2 iPhone); "
                          f"frozen before the final test: {res['epoch']} epochs, p(lock) >= {T}",
        "fp32": {**block(res["final_test"]["all"]), "test_recordings": {"lock": sum(v for k, v in test.items() if k.endswith("/lock")),
                                                                         "not_lock": sum(v for k, v in test.items() if k.endswith("/not_lock"))}},
        "int8": block(res["int8"]["final_test"]),
        "optimization": {"fp32": {"size_bytes": res["fp32"]["size_bytes"]}, "int8": {"size_bytes": res["int8"]["size_bytes"]},
                         "size_reduction_percent": round(100 * (1 - res["int8"]["size_bytes"] / res["fp32"]["size_bytes"]), 1),
                         "int8_decision_agreement_with_keras_on_final_test": res["int8"]["agreement_with_keras_at_T"]},
        "note": "Door 1 / Pixel pocket locks only in the final test; Door 2 lock detection not independently validated.",
    }
    agree = sum((f >= T) == (i >= T) for f, i in zip(tw["python_p_lock_fp32"], tw["python_p_lock_int8"]))
    bench_out = {**bench, "run": a.run,
                 "subset": {"windows": tw["count"], "lock": tw["labels"].count("lock"), "not_lock": tw["labels"].count("not_lock"),
                            "source": tw["source"], "note": "latency / parity subset - NOT the accuracy result (see the full final evaluation)"},
                 "fp32_int8_agreement": {"agree": int(agree), "windows": tw["count"], "threshold": T,
                                         "basis": "decisions of both models on the identical windows (Python outputs; on-device outputs equal Python, see max |p diff|)"}}
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.iterdir():
        f.unlink()
    for v in ("fp32", "int8"):
        shutil.copy(d / f"model_{v}.tflite", OUT / f"model_{v}.tflite")
    (OUT / "model_metadata.json").write_text(json.dumps({**md, "experiments_screen": True}, indent=1), encoding="utf-8")
    (OUT / "evaluation.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    (OUT / "device_benchmark_pixel7a.json").write_text(json.dumps(bench_out, indent=1), encoding="utf-8")
    for n in ("test_windows.bin", "test_windows.json"):
        shutil.copy(BENCH_ASSETS / n, OUT / n)
    print(f"Experiments assets for {a.run} -> {OUT}: final test CM {ev['fp32']['window']['confusion_matrix']}, "
          f"lock {ev['fp32']['session']['detected']}/{ev['fp32']['session']['positive_recordings']}, false lock events {ev['fp32']['session']['false_lock_events']} "
          f"in {ev['fp32']['session']['negative_audio_s'] / 60:.1f} min; benchmark {bench['device']} {bench['timestamp']}, agreement {agree}/{tw['count']}")


if __name__ == "__main__":
    main()
