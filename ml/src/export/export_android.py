"""Copies a quantised model + metadata into the Android app assets.

  android/app/src/main/assets/models/heardelock.tflite
  android/app/src/main/assets/models/model_metadata.json

Refuses models trained on synthetic smoke-test data, so the app can never show simulated predictions.
Usage: python -m src.export.export_android --run run1 [--variant int8]
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.preprocessing.features import CLASS_LABELS

ASSETS = Path(__file__).resolve().parents[3] / "android" / "app" / "src" / "main" / "assets" / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--variant", default="int8", choices=["int8", "fp32", "dynamic"])
    a = ap.parse_args()
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text())
    if cfg.get("synthetic_data"):
        raise SystemExit("REFUSED: this run was trained on synthetic smoke-test data and must not be shipped.")
    if cfg["class_order"] != CLASS_LABELS:
        raise SystemExit(f"REFUSED: run class order {cfg['class_order']} differs from the app classes {CLASS_LABELS}; retrain.")
    q = json.loads((d / "quantization_report.json").read_text())
    ev = {}
    for tag in ("keras", "int8"):
        p = d / f"evaluation_{tag}.json"
        if p.exists():
            e = json.loads(p.read_text()); ev[tag] = {"macro_f1": e["macro_f1"], "accuracy": e["accuracy"], "n_windows": e["n_windows"]}
    meta = {
        "model_name": f"heardelock_cnn_{a.run}_{a.variant}",
        "description": f"4-block CNN, {cfg['params']} params, trained on {sum(cfg['dataset_counts'].values())} clips; split {cfg['split_type']}",
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_order": cfg["class_order"],
        "input": {"shape": [1, 98, 64, 1], "content": "raw log-mel ln(mel+1e-6), row-major [frame][mel]",
                  "dtype": q["int8_io"]["input"]["dtype"] if a.variant == "int8" else "float32",
                  "quantization": q["int8_io"]["input"] if a.variant == "int8" else None},
        "output": {"shape": [1, len(cfg["class_order"])], "content": "softmax probabilities in class_order",
                   "quantization": q["int8_io"]["output"] if a.variant == "int8" else None},
        "normalization": {"inside_model": True, "mean": cfg["norm_mean"], "variance": cfg["norm_var"]},
        "feature_spec": cfg["feature_spec"],
        "training": {k: cfg[k] for k in ("seed", "epochs_trained", "split_type", "clips", "windows", "dataset_counts")},
        "evaluation": ev, "quantization": {k: q[k] for k in ("fp32", "dynamic", "int8")},
        "preliminary": True,
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / f"model_{a.variant}.tflite", ASSETS / "heardelock.tflite")
    (ASSETS / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {a.variant} model to {ASSETS}")


if __name__ == "__main__":
    main()
