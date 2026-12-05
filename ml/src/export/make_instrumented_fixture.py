"""Builds the fixture for the Android instrumented test ModelInferenceTest (test APK only, never the app):
  android/app/src/androidTest/assets/models/heardelock.tflite      (any run's int8 model, e.g. the smoke run)
  android/app/src/androidTest/assets/models/model_metadata.json
  android/app/src/androidTest/assets/expected_probs.json          (Python TFLite output on the parity window)
The test checks that the Kotlin int8 quantise -> invoke -> dequantise path reproduces Python.
Usage: python -m src.export.make_instrumented_fixture --run smoke
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import predict_tflite
from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import CLASS_LABELS, log_mel

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "android" / "app" / "src" / "androidTest" / "assets"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="smoke"); a = ap.parse_args()
    d = Path("models") / a.run
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "model_int8.tflite", OUT / "models" / "heardelock.tflite")
    (OUT / "models" / "model_metadata.json").write_text(json.dumps({"model_name": f"TEST FIXTURE ({a.run})", "class_order": CLASS_LABELS}))
    x, *_ = read_wav(ROOT / "android/app/src/test/resources/parity/parity_input.wav")
    probs = predict_tflite(str(d / "model_int8.tflite"), log_mel(x[:16000])[None, ..., None])[0]
    (OUT / "expected_probs.json").write_text(json.dumps({"probs": probs.tolist()}))
    print("fixture written; expected", np.round(probs, 4))


if __name__ == "__main__":
    main()
