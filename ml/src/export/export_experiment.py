"""Exports an evaluated run as EXPERIMENT assets for the app's Experiments / Model evaluation screen.

Target: android/app/experiment-assets/experiments/ (git-ignored; packaged as extra assets). It is NOT the monitoring
model (assets/models/heardelock.tflite): monitoring keeps reporting MODEL NOT AVAILABLE until a model is approved and
exported with export_android.py. Files:
  model_fp32.tflite, model_int8.tflite    the two models compared by the optimisation step
  model_metadata.json                     class order, decision rule, window/hop, feature spec, run, EXPERIMENTAL flag
  evaluation.json                         CV summary, held-out window + session results (fp32 and int8), comparison
  test_windows.bin / test_windows.json    the held-out raw 1 s test windows (int16 LE) with labels and the Python
                                          fp32/int8 p(lock), so the phone benchmarks identical inputs and checks parity
Refuses synthetic runs. The test windows are the user's own recordings: the folder must stay out of Git.

Usage: python -m src.export.export_experiment --run bin1
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "android" / "app" / "experiment-assets" / "experiments"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="bin1"); a = ap.parse_args()
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    if cfg.get("synthetic_data"):
        raise SystemExit("REFUSED: synthetic smoke-test run; experiment results must come from real recordings.")
    comp = json.loads((d / "optimization_comparison.json").read_text(encoding="utf-8"))
    ev = {m: json.loads((d / f"evaluation_{m}.json").read_text(encoding="utf-8")) for m in ("fp32", "int8")}
    arr = np.load(d / "arrays.npz", allow_pickle=True)
    raw = np.load(d / "test_windows_int16.npy")
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("fp32", "int8"):
        shutil.copy(d / f"model_{m}.tflite", OUT / f"model_{m}.tflite")
    meta = {"run": a.run, "experimental": True, "for_monitoring": False,
            "note": "EXPERIMENTAL evaluation model (Experiments screen only); not installed for normal monitoring",
            "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "class_order": cfg["class_order"], "selected_model": cfg["selected_model"], "params": cfg["params"],
            "decision": cfg["decision"], "window": cfg["window"], "feature_spec": cfg["feature_spec"],
            "input": {"shape": [1, 98, 64, 1], "content": "raw log-mel ln(mel+1e-6); normalisation inside the model"},
            "output": {"shape": [1, len(cfg["class_order"])], "content": "softmax probabilities in class_order"},
            "int8_io": comp["int8_io"]}
    (OUT / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    slim = lambda e: {k: e[k] for k in ("tag", "window", "session", "decision", "split_type", "test_recordings")}
    evaluation = {"run": a.run, "experimental": True, "selected_model": cfg["selected_model"], "split_type": cfg["split_type"],
                  "cv": {k: {kk: v[kk] for kk in ("params", "best_epoch", "cv_macro_f1", "fold_macro_f1_at_best")} for k, v in cfg["cv"].items()},
                  "decision": cfg["decision"], "windows": cfg["windows"],
                  "dataset": {"dev_recordings": len(cfg["recordings"]["dev"]), "test_recordings": len(cfg["recordings"]["test"]),
                              "excluded": cfg["recordings"]["excluded"]},
                  "fp32": slim(ev["fp32"]), "int8": slim(ev["int8"]),
                  "optimization": {k: comp[k] for k in ("size_reduction_percent", "host_model_latency_change_percent")} |
                                  {m: {"size_bytes": comp[m]["size_bytes"], "host_latency": comp[m]["host_latency"],
                                       "agreement_with_keras": comp[m]["agreement_with_keras"]} for m in ("fp32", "int8")},
                  "device_latency": None}
    (OUT / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (OUT / "test_windows.bin").write_bytes(raw.astype("<i2").tobytes())
    (OUT / "test_windows.json").write_text(json.dumps({
        "count": int(len(raw)), "samples_per_window": int(raw.shape[1]) if len(raw) else 16000, "dtype": "int16 little-endian",
        "labels": [cfg["class_order"][int(v)] for v in arr["yte"]], "recording": arr["rte"].tolist(), "start_sample": arr["ste"].tolist(),
        "subtype": arr["subte"].tolist(), "position": arr["poste"].tolist(),
        "python_p_lock_fp32": ev["fp32"]["p_lock_windows"], "python_p_lock_int8": ev["int8"]["p_lock_windows"]}, indent=1), encoding="utf-8")
    print(f"experiment assets written to {OUT} ({len(raw)} test windows)")


if __name__ == "__main__":
    main()
