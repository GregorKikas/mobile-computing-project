"""Installs an evaluated model as the app's MONITORING model (normal lock-sound detection):

  android/app/src/main/assets/models/heardelock.tflite
  android/app/src/main/assets/models/model_metadata.json

Only for a model that has been reviewed and approved for normal monitoring (--approve-production). Refuses runs
trained on synthetic smoke-test data and runs whose class order differs from the app's, so the app can never show
simulated predictions. For the Experiments screen use export_experiment.py instead (it does not touch monitoring).
Usage: python -m src.export.export_android --run bin1 --variant int8 --approve-production
       python -m src.export.export_android --run final_combined_20261207/E0 --variant int8 --approve-production
Two run layouts are accepted: the train.py layout (config.json, optimization_comparison.json, evaluation_<variant>.json)
and the final_combined.py layout (results.json + model_metadata.json; the evaluation is its single final test on
new sessions). INT8 input/output quantisation is read from the .tflite file itself.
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
    cfg, rest = (_train_layout(d, a.variant) if (d / "config.json").exists() else _final_layout(d, a.variant))
    if cfg.get("synthetic_data"):
        raise SystemExit("REFUSED: this run was trained on synthetic smoke-test data and must not be shipped.")
    if cfg["class_order"] != CLASS_LABELS:
        raise SystemExit(f"REFUSED: run class order {cfg['class_order']} differs from the app classes {CLASS_LABELS}; retrain.")
    if not a.approve_production:
        raise SystemExit("REFUSED: pass --approve-production only for a model reviewed for normal monitoring "
                         "(use export_experiment.py for the Experiments screen).")
    q, ev = rest()          # remaining files are read only after all refusal checks passed
    meta = {
        "model_name": f"heardelock_{cfg['selected_model']}_{a.run.replace('/', '_')}_{a.variant}",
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
        **({"training_data": cfg["training_data"], "limitations": cfg["limitations"]} if "limitations" in cfg else {}),
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / f"model_{a.variant}.tflite", ASSETS / "heardelock.tflite")
    (ASSETS / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {a.variant} model to {ASSETS}")


def _int8_io(tflite: Path) -> dict:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(tflite)); it.allocate_tensors()
    qi, qo = it.get_input_details()[0], it.get_output_details()[0]
    return {"input": {"scale": float(qi["quantization"][0]), "zero_point": int(qi["quantization"][1])},
            "output": {"scale": float(qo["quantization"][0]), "zero_point": int(qo["quantization"][1])}}


def _train_layout(d: Path, variant: str):
    cfg = json.loads((d / "config.json").read_text())
    return cfg, lambda: (json.loads((d / "optimization_comparison.json").read_text()),
                         json.loads((d / f"evaluation_{variant}.json").read_text()))


def _final_layout(d: Path, variant: str):
    """final_combined.py run: metadata + results.json; evaluation = the frozen model's single final test."""
    md = json.loads((d / "model_metadata.json").read_text())
    res = json.loads((d / "results.json").read_text())
    if any(s in res.get("dev_sessions", []) for s in res.get("test_sessions", [])):
        raise SystemExit("REFUSED: test sessions overlap development sessions")
    ft = res[variant]["final_test"] if variant in res else res["final_test"]["all"]
    cfg = {"synthetic_data": False, "class_order": md["class_order"], "selected_model": "cnn",
           "params": 98130, "split_type": f"final test = new sessions {', '.join(res['test_sessions'])} (frozen epoch {res['epoch']} and decision from leave-one-session-out development data)",
           "decision": {k: v for k, v in res["decision"].items() if k != "grid"} | {"selected_on": md["decision"]["selected_on"]},
           "window": md["window"], "feature_spec": md["feature_spec"],
           "training_data": res["data"]["dev"],
           "limitations": ["final test: Door 1 / Pixel pocket locks only (11 recordings); 3 false lock events in 33.5 min of negative audio",
                           "Door 2 lock detection not independently validated (one iPhone session, used for training)",
                           "no hand-held lock recordings in the final test"]}
    from src.training.model import build_model
    cfg["params"] = int(build_model(0.0, 1.0, "cnn").count_params())
    return cfg, lambda: ({"int8_io": _int8_io(d / "model_int8.tflite")}, {"window": ft.get("window", {}), "session": ft["session"]})


if __name__ == "__main__":
    main()
