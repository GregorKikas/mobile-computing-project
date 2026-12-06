# HearDeLock — ML pipeline

Python pipeline for the 4-class door-sound CNN (`lock, door_open, door_close, other`). `unlock` was removed as a class
on 2026-12-06: unlock melodies and keypad tones are recorded as `other`. Clips with the legacy label `unlock` are
reported by the validator (`legacy_label_excluded`) and excluded from training; they are never relabelled.
The feature front-end is specified once and mirrored exactly in Kotlin
(`android/app/src/main/java/com/heardelock/audio/LogMelProcessor.kt`); see `../MODEL_DEVELOPMENT.md`.

## Setup (Windows, Python 3.12)

```powershell
cd ml
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests
```

## End-to-end workflow

1. **Collect** clips on the phone (Collect tab) and press *Export ZIP + metadata*.
2. **Copy** the ZIP to the PC and extract it into its own folder under `ml/dataset/raw/`
   (several exports may sit side by side):
   ```powershell
   adb pull /sdcard/Android/data/com.heardelock/files/exports/ ml/dataset/exports
   Expand-Archive ml\dataset\exports\exports\heardelock_dataset_<stamp>.zip ml\dataset\raw\<stamp>
   ```
3. **Validate**: `python -m src.dataset.validate --root dataset/raw` → `reports/dataset_report.md`
4. **Train**: `python -m src.training.train --root dataset/raw --run run1`
   (cross-door: add `--test-door door_B`)
5. **Evaluate**: `python -m src.evaluation.evaluate --run run1`
6. **Quantise** (fp32 / dynamic / int8 + comparison): `python -m src.quantization.quantize --run run1`
7. **Evaluate int8**: `python -m src.evaluation.evaluate --run run1 --tflite models/run1/model_int8.tflite --tag int8`
8. **Export to the app**: `python -m src.export.export_android --run run1` then rebuild the APK.

All commands run from `ml/` with the venv's python (`.venv\Scripts\python -m ...`).

## Other tools

| Command | Purpose |
|---|---|
| `python -m src.preprocessing.make_parity_vectors` | Regenerates Kotlin/Python parity vectors (after any feature change) |
| `python -m src.sensors.analyze_trace <trace.csv>` | Plots a door-sensor trace exported from the app |
| `python -m src.dataset.make_synthetic_smoke` | SYNTHETIC smoke-test data (pipeline check only; flagged, never exportable) |
| `python -m src.export.make_instrumented_fixture --run smoke` | Test-APK-only model fixture for the on-device inference test |

## Layout

```
src/preprocessing/  features.py (log-mel spec), onset.py (OnsetGate mirror), audio_io.py, make_parity_vectors.py
src/dataset/        validate.py, make_synthetic_smoke.py
src/training/       prepare.py (windows + augmentation), model.py (4-block CNN, 98,517 params), train.py
src/evaluation/     evaluate.py
src/quantization/   quantize.py
src/export/         export_android.py, make_instrumented_fixture.py
src/sensors/        analyze_trace.py
tests/              pytest suite
dataset/  models/  reports/   (raw data, runs and smoke reports are git-ignored)
```
