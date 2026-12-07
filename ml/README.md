# HearDeLock — ML pipeline

Python pipeline for the binary locking-melody classifier (`lock` / `not_lock`). Original dataset labels
(door_open, door_close, other, unlock) are mapped to `not_lock` at load time and never rewritten
(`src/dataset/labels.py`). The feature front-end is specified once and mirrored exactly in Kotlin
(`android/app/src/main/java/com/heardelock/audio/LogMelProcessor.kt`); see `../MODEL_DEVELOPMENT.md`.

## Setup (Windows, Python 3.12)

```powershell
cd ml
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests
```

## End-to-end workflow

See `../MODEL_DEVELOPMENT.md` §8 for the exact commands. In short:
1. **Export** the dataset ZIP on the phone (Collect tab); extract it unchanged into `ml/dataset/raw/<export>/`.
2. **Validate**: `python -m src.dataset.validate --root dataset/raw/<export> --out reports`
3. **Annotate** lock melodies (sidecar file, review it): `python -m src.dataset.annotate_lock --root ... --out ...`
4. **Train** with grouped cross-validation: `python -m src.training.train --root ... --run bin1 --exclude ... --annotations ...`
5. **Evaluate** (held-out window + session): `python -m src.evaluation.evaluate --run bin1`
6. **FP32 vs INT8**: `python -m src.quantization.quantize --run bin1`
7. **Long audio** (evaluation only): `python -m src.evaluation.long_audio --run bin1 --wav <wav>`
8. **Experiments screen**: `python -m src.export.export_experiment --run bin1`, then rebuild the APK.
9. **Monitoring model** (only after review and approval): `python -m src.export.export_android --run bin1 --approve-production`

All commands run from `ml/` with the venv's python (`.venv\Scripts\python -m ...`).

## Other tools

| Command | Purpose |
|---|---|
| `python -m src.preprocessing.make_parity_vectors` | Regenerates Kotlin/Python parity vectors (after any feature change) |
| `python -m src.sensors.analyze_trace <trace.csv>` | Plots a door-sensor trace exported from the app |
| `python -m src.dataset.make_synthetic_smoke` | SYNTHETIC smoke-test data (pipeline check only; flagged, never exportable) |
| `python -m src.export.make_instrumented_fixture --run smoke` | Test-APK-only model fixture for the on-device inference test |
| `python -m src.dataset.import_iphone --src <folder> --out dataset/raw/<name> --door door_B` | Imports folder-labelled iPhone WAVs (22.05 kHz → 16 kHz, pieces ≤ 180 s, metadata as the app's export; unknown folders skipped) |
| `python -m src.experiments.final_combined --config E0` / `E3` / `--report` | Final combined (Door 1 Pixel + Door 2 iPhone) training: selection by leave-one-session-out on development data, one final test on new sessions, FP32/INT8 export to `models/final_combined_20261207/` |
| `python -m src.export.export_benchmark --run final_combined_20261207/E0` then `python -m src.export.export_experiment_final --run final_combined_20261207/E0` | Benchmark windows for the debug build, then the Experiments-tab assets (full final evaluation + measured Pixel benchmark) |
| `python -m src.export.build_dataset_package` | Private, privacy-cleaned data package (git-ignored `data/`) |
| `python -m src.experiments.loso --config E3_bgsnr` / `--report` | Controlled leave-one-session-out experiments (volume, background mixing, normalisation); results in `models/exp_loso_20261207/` |
| `python -m src.evaluation.compare_runs --base bin1 --target bin2` | Compares two runs on the target's held-out inputs (refuses if they overlap) |
| `python -m src.evaluation.make_lock_event_vectors` | Regenerates the window-grid / lock-event parity vectors shared with Kotlin |

## Layout

```
src/preprocessing/  features.py (log-mel spec, classes, 0.5 s hop), onset.py, audio_io.py, make_parity_vectors.py
src/dataset/        labels.py (binary mapping, annotations, exclusions, occasions), annotate_lock.py, validate.py,
                    make_synthetic_smoke.py
src/training/       windows.py (grid + window labels), prepare.py (windows + augmentation), model.py (3 candidates), train.py
src/evaluation/     evaluate.py (window + session), session.py (lock-event replay), long_audio.py, make_lock_event_vectors.py
src/quantization/   quantize.py (FP32 vs INT8)
src/export/         export_experiment.py, export_android.py, make_instrumented_fixture.py
src/sensors/        analyze_trace.py
tests/              pytest suite
dataset/  models/  reports/   (raw data, runs and reports are git-ignored)
```
