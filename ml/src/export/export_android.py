"""Installs an evaluated model as the app's MONITORING model (normal lock-sound detection):

  android/app/src/main/assets/models/heardelock.tflite
  android/app/src/main/assets/models/model_metadata.json

Only for a model that has been reviewed and approved for normal monitoring (--approve-production). Refuses runs
trained on synthetic smoke-test data and runs whose class order differs from the app's, so the app can never show
simulated predictions. For the Experiments screen use export_experiment.py instead (it does not touch monitoring).
Usage: python -m src.export.export_android --run bin1 --variant int8 --approve-production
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
    ap.add_argument("--run", default="bin1")
    ap.add_argument("--variant", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--approve-production", action="store_true", help="required: the model was reviewed for normal monitoring")
    a = ap.parse_args()
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text())
    if cfg.get("synthetic_data"):
        raise SystemExit("REFUSED: this run was trained on synthetic smoke-test data and must not be shipped.")
    if cfg["class_order"] != CLASS_LABELS:
        raise SystemExit(f"REFUSED: run class order {cfg['class_order']} differs from the app classes {CLASS_LABELS}; retrain.")
    if not a.approve_production:
        raise SystemExit("REFUSED: pass --approve-production only for a model reviewed for normal monitoring "
                         "(use export_experiment.py for the Experiments screen).")
    q = json.loads((d / "optimization_comparison.json").read_text())
    ev = json.loads((d / f"evaluation_{a.variant}.json").read_text())
    meta = {
        "model_name": f"heardelock_{cfg['selected_model']}_{a.run}_{a.variant}",
        "description": f"binary lock/not_lock {cfg['selected_model']}, {cfg['params']} params; {cfg['split_type']}",
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_order": cfg["class_order"], "decision": cfg["decision"], "window": cfg["window"],
        "input": {"shape": [1, 98, 64, 1], "content": "raw log-mel ln(mel+1e-6), row-major [frame][mel]",
                  "quantization": q["int8_io"]["input"] if a.variant == "int8" else None},
        "output": {"shape": [1, len(cfg["class_order"])], "content": "softmax probabilities in class_order",
                   "quantization": q["int8_io"]["output"] if a.variant == "int8" else None},
        "feature_spec": cfg["feature_spec"],
        "evaluation": {"window": ev["window"], "session": {k: v for k, v in ev["session"].items() if k != "recordings"}},
        "preliminary": True,
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / f"model_{a.variant}.tflite", ASSETS / "heardelock.tflite")
    (ASSETS / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {a.variant} model to {ASSETS}")


if __name__ == "__main__":
    main()
