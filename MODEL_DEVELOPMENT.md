# Model development

## 1. Feature specification (single source of truth)

Implemented twice and kept identical:
- Kotlin: `android/app/src/main/java/com/heardelock/audio/{AudioConfig,LogMelProcessor,OnsetGate}.kt`
- Python: `ml/src/preprocessing/{features,onset}.py`

| Item | Value |
|---|---|
| Sample rate / format | 16 kHz, mono, PCM 16-bit; float = int16 / 32768 |
| Classifier window | 1 s = 16,000 samples |
| Window placement | every 1 s window `[k·0.5 s, k·0.5 s + 1 s)` of a recording / microphone episode (hop 8,000 samples), identical on the phone (`AudioEventProcessor`) and in Python (`training/windows.py`); no padding |
| Frame / hop | 400 samples (25 ms) / 160 samples (10 ms), **no centre padding** → **98 frames** |
| Window function | periodic Hann, length 400 |
| FFT | 512-point; frame zero-padded on the right |
| Spectrum | power, \|X\|², 257 bins |
| Mel filterbank | 64 triangular filters, **HTK** mel (2595·log10(1+f/700)), 0–8000 Hz, **no area normalisation** (= librosa `htk=True, norm=None`) |
| Compression | natural log, `ln(mel + 1e-6)` |
| Tensor layout | `[1, 98, 64, 1]`, row-major `[frame][mel]` |
| Normalisation | scalar mean/variance of the training log-mel, **inside the model** (Keras `Normalization` layer) |

Onset gate (20 ms non-overlapping frames; since the binary model it only feeds the live level/onset statistics, it no longer selects windows): `energyDb = 10·log10(mean(x²)+1e-10)`. The spectral flux is the
normalised positive magnitude difference over a 512-point Hann FFT. An onset fires if the energy is above −65 dBFS,
the gate is outside its 0.4 s refractory period, and the energy is **≥18 dB above an adaptive noise floor**, or
**≥9 dB above it with flux ≥0.6**.

**Parity (verified):**
- Kotlin and Python log-mel on the same WAV: max abs diff **9.5 × 10⁻⁷** (`AudioPipelineTest.logMelMatchesPythonReference`).
- Python filterbank vs librosa: max abs diff **3 × 10⁻⁸**.
- The onset gate yields identical onset indices in both languages (`onsetGateMatchesPythonReference`).
- Window grid and lock-event rule: shared vectors `android/app/src/test/resources/parity/lock_event_vectors.json`
  (`python -m src.evaluation.make_lock_event_vectors`), checked by `LockEventDetectorTest` and pytest.
- To regenerate the vectors after any change, run `python -m src.preprocessing.make_parity_vectors`.

## 2. Task and labels (binary, 2026-12-06)

The model answers one question: **does this 1 s window contain the electronic locking melody?** The output order
is `lock, not_lock` (`AudioConfig.CLASS_LABELS` = `features.CLASS_LABELS`; `SoundClassesTest` checks that they are
equal).

**Non-destructive mapping** (`ml/src/dataset/labels.py` and `AudioConfig.ORIGINAL_LABELS`). Recordings, metadata
and labels are never rewritten.

| Original label | Binary label | Default negative subtype |
|---|---|---|
| `lock` | lock | – |
| `door_open` | not_lock | door_open |
| `door_close` | not_lock | door_close |
| `other` | not_lock | unspecified |
| `unlock` (a class until 2026-12-06) | not_lock | unlock_melody |
| `not_lock` (current app) | not_lock | as recorded |

**Negative subtypes** (keypad, unlock_melody, door_open, door_close, background) are metadata for evaluation only,
never classes.

**Annotations.** Later sources override earlier ones field by field:
1. the metadata row (the current app stores `melody_start_s`, `melody_end_s`, `annotation_source` and
   `negative_subtype`);
2. `annotations.json` inside an export (annotations added later in the app);
3. sidecar files passed with `--annotations`.

`ambiguous_regions` mark audio that must never be used as a negative. A lock-melody interval annotated in a
`not_lock` recording is always converted into an ambiguous region, never into positive windows.

**Exclusions.** `--exclude` takes JSON of the form `{"<filename>": "<reason>"}`. The excluded recordings stay on
disk. Currently excluded: the two `lock` clips without the locking melody.

**Automatic melody proposals** (`python -m src.dataset.annotate_lock`, source `auto_tone_v1`). This is a Python
port of the app's `ToneDetector`.
- **Lock recordings:** the melody is the first tone group with ≥ 2 of this lock's notes (2094 / 2625 / 3500 /
  4188 Hz, ± 150 Hz) including ~3.5 kHz.
- **Negatives:** tone groups that look like this lock are marked ambiguous. In `door_close` clips, so are lock
  notes in the last 0.6 s.
- **Output:** a sidecar JSON that must be reviewed. The app shows the same proposal (`LockMelodyLocator`) for
  the user to confirm or adjust.

## 3. Windows and window labels (`ml/src/training/windows.py`)

- **Windows:** every complete 1 s window on the 0.5 s grid. A recording shorter than 1 s yields none; nothing is
  padded.
- **Labels,** for melody interval m:

  | Window label | Rule |
  |---|---|
  | **lock** | overlap ≥ 75 % of min(\|m\|, 1 s) |
  | **not_lock** | the window does not touch [m.start − 0.25 s, m.end + 0.25 s) |
  | **ambiguous** | otherwise (boundary windows) |

  Windows touching an ambiguous region are ambiguous. Ambiguous windows are never trained on and are excluded
  from window metrics; the session replay sees every window.
- **No duration shortcut:** a positive recording contributes lock windows only where the melody is. Its other
  windows are negatives or ambiguous. Duration is never an input.
- **Balance:**
  - at most 40 not_lock windows per recording, randomly chosen;
  - balanced class weights in the loss;
  - lock windows get 4 × more augmented copies. These are other real crops shifted by up to ± 0.25 s, each
    re-labelled by the same rule.
- **Augmentation** (training only): pocket low-pass at 1.5 / 2.5 / 4 kHz with p = 0.5, gain ± 6 dB, and
  background from not_lock recordings at 0–20 dB SNR with p = 0.6.

## 4. Candidates, selection and decision rule (`ml/src/training/{model,train}.py`)

All three candidates take the raw log-mel `[98, 64, 1]`, with normalisation inside the model, and output a 2-way
softmax.

| Candidate | Architecture | Parameters |
|---|---|---|
| `linear` | logistic regression on per-band max and mean over time | 258 |
| `cnn_small` | 3 × (Conv 8/16/32 → BN → ReLU → MaxPool), global max pooling | 6,122 |
| `cnn` | the proposal's 4 conv blocks (16/32/64/128), global average pooling | 98,130 |

1. **Test set:** a whole collection occasion is held out; by default the latest one with both classes. It is used
   only by `evaluate.py`.
2. **Cross-validation on the development set:** StratifiedGroupKFold, grouped by recording. Each candidate trains
   for `--max-epochs`, with validation macro-F1 recorded after every epoch.
   - Number of epochs = the best mean over folds. This replaces early stopping on one tiny validation set, which
     failed in runs `real1` and `real2`.
   - Candidate = the best mean CV macro-F1; ties go to the smaller model.
3. **Decision rule** (threshold T, K consecutive windows): the best event-level F1 of the complete-session replay
   on the selected candidate's out-of-fold predictions.
4. **Final model:** the selected candidate, retrained on all development recordings for the chosen number of epochs.

Outputs in `ml/models/<run>/` (git-ignored): `model.keras`, `config.json`, `cv_report.md`, and `arrays.npz` (test
windows, all test session windows, 300 representative training windows).

## 5. Evaluation (`evaluate.py`, `session.py`, `long_audio.py`)

- **Window level:** accuracy, precision, recall and F1 for lock, macro-F1, the confusion matrix, FP/FN, and false
  positives per negative subtype and per phone position.
- **Session level** (`session.py`), the same rule as `LockEventDetector` on the phone (parity vectors):
  1. windows in time order;
  2. a lock event when K consecutive windows have p(lock) ≥ T;
  3. consecutive positives are merged, with a 5 s refractory period;
  4. stop after the first event, or at the 180 s timeout.

  Reported: detected, missed, false early and late events, delay from the annotated melody start, false lock events
  in negative recordings, false alarms per hour (continuing mode), and results by subtype and position.
- **`long_audio.py`:** an evaluation-only replay of long continuous recordings (feasibility audio). It uses the
  proxy reference `auto_tone_v1`.

## 6. Optimisation: INT8 (`quantize.py`)

1. FP32 TFLite (no optimisation).
2. Full-integer INT8: int8 weights, activations, input and output, with a representative dataset of 300
   **training** windows.
3. Both models are loaded and validated against Keras.
4. Both are evaluated on the identical held-out windows and sessions.
5. Desktop latency is clearly labelled as host. On-device latency comes from `ExperimentBenchmark`: the app button,
   or the instrumented `ExperimentBenchmarkTest`.

Results: MODEL_EVALUATION.md §5.

## 7. Android contract

| | |
|---|---|
| Input | `[1, 98, 64, 1]`, int8 (scale/zero-point from the tensor) or float32; raw log-mel |
| Output | `[1, 2]` softmax in `class_order` = `lock, not_lock`; the size must equal the class count |
| Class order | from `model_metadata.json`; any other order (old 4- or 5-class models) is refused with a model error |
| Windows | `AudioEventProcessor`: every 1 s window on the 0.5 s grid of the microphone episode |
| Decision | `LockEventDetector`: p(lock) ≥ T in K consecutive windows → one lock event (merged, 5 s refractory); T and K come from `model_metadata.json` "decision" (bin1: T = 0.70, K = 1) |
| Event logic | the first lock event ends the episode (*Lock sound detected*); otherwise the 3-minute timeout gives *Lock sound not detected within the observation period* (OUT / unknown) or *Arrival — no lock sound heard* (IN); no model or microphone gives *Verification unavailable*. Door-close detection is not a prerequisite. |
| No model | status **MODEL NOT AVAILABLE**; `classify()` returns null; nothing is simulated |

**Two separate exports:**
- `export_experiment.py` writes the FP32 and INT8 evaluation models, evaluation JSON and held-out test windows to
  `android/app/experiment-assets/experiments/`. This folder is git-ignored and packaged as extra assets. It is used
  **only** by the Experiments screen and the benchmark.
- `export_android.py --approve-production` installs a monitoring model in `src/main/assets/models/`. It refuses
  synthetic runs, a wrong class order, and any run without the approval flag. **Not used yet.**

## 8. Workflow (from `ml/`, real data only)

```bash
R=dataset/raw/<export>                     # extracted export ZIP (git-ignored), never modified
.venv/Scripts/python -m src.dataset.validate --root $R --out reports
.venv/Scripts/python -m src.dataset.annotate_lock --root $R --exclude <excl.json> --out dataset/raw/annotations_auto_<export>.json   # review!
.venv/Scripts/python -m src.training.train --root $R --run bin1 --exclude <excl.json> --annotations dataset/raw/annotations_auto_<export>.json [--annotations <subtypes.json>] [--dry-run]
.venv/Scripts/python -m src.evaluation.evaluate --run bin1
.venv/Scripts/python -m src.quantization.quantize --run bin1          # FP32 + INT8, evaluated on identical inputs
.venv/Scripts/python -m src.evaluation.long_audio --run bin1 --wav <long.wav> [--tflite models/bin1/model_int8.tflite --tag int8]
.venv/Scripts/python -m src.export.export_experiment --run bin1      # Experiments screen only
# rebuild the APK; on the phone: Experiments > Run on-device benchmark (or connectedDebugAndroidTest)
```

## 9. History (condensed)

- **2026-12-05:** a 5-class CNN pipeline (`lock, unlock, door_open, door_close, other`) with onset-gated windows.
  It was validated end to end on synthetic smoke data only.
- **2026-12-06 morning:** `unlock` was removed and the pipeline became 4-class.
  - The first real export gave 62 clips; the second, 72.
  - The 4-class runs `real1` and `real2` failed (macro-F1 0.19). Early stopping relied on a validation set with
    2–6 lock windows.
- **2026-12-06 evening:** the binary task, annotated melody windows on the phone's 0.5 s grid, and grouped
  cross-validation for model and epoch selection. Run `bin1` is in MODEL_EVALUATION.md.

## Appendix — 4-class dataset audit and training attempts (2026-12-06 afternoon; SUPERSEDED by the binary pipeline)

Kept for the record. The commands in this appendix belong to the superseded 4-class trainer.

### First real dataset (export `heardelock_dataset_20261206_125105`)
The export is kept local and out of Git. A copy is extracted unchanged to `ml/dataset/raw/heardelock_dataset_20261206_125105/`
(git-ignored); the original ZIP's checksum was verified unchanged.

| Check | Result |
|---|---|
| Format | 62/62 clips: 16 kHz, mono, PCM-16, exactly 48,000 samples. No corrupt, missing, silent (all-zero) or duplicate files; no label/folder mismatch; no legacy labels |
| Classes | lock 10 · door_open 11 · door_close 10 · other 31. Demo targets (10/10/10/30) met; imbalance 3.1 |
| Phone position | pocket 38 (lock 4, door_open 7, door_close 7, other 20) · hand 24 (lock 6, door_open 4, door_close 3, other 11) |
| Sessions | 3 session IDs, but only **2 recording occasions**: 9 `other` clips at 02:22–02:28, and 53 clips at 12:31–12:50 split into hand and pocket. One door, one phone, one day |
| Negatives | 1.6 min of `other` audio (proposal target: 60 min) |

**Content audit.**
- **Method:** a Python port of the app's `ToneDetector`, plus a narrow-band tone-burst scan over 1–5 kHz, with the
  `door_open` clips as a control. This was an acoustic evidence check: nothing was listened to and nothing was
  relabelled.
- **Unlock and keypad negatives:** only 2 of 31 `other` clips contain keypad-like tones (2656 Hz, 12:49:17 and
  12:50:41), and one contains an unrelated multi-tone melody (02:22:35). The other 28 contain no tone events, and
  16 `other` clips peak below −40 dBFS. **The target of ≥ 10 unlock-melody or keypad clips was not met by the audio
  evidence.**
- **Lock clips:** 8 of 10 contain the lock-melody tones. In 2 clips (12:35:26 and 12:50:57, both pocket) no
  lock-melody tones were found. Both were later excluded at the user's request.
- **Door-close clips:** some contain the start of the lock melody near the end of the clip. In the binary pipeline
  these regions are ambiguous.
- **The 2.4 kHz chime** (≈ 2375 Hz, often with 1.5–1.85 kHz) occurs in `door_close`, `lock` and a few `other`
  windows. It is probably the lock's door-closed signal.

### Second export (`heardelock_dataset_20261206_200728`) and the 4-class attempts
- **The export:** all 62 earlier clips unchanged, plus 10 new clips recorded 20:01–20:05 (lock 3, other 5,
  door_open 1, door_close 1). Validation: 72/72 valid. The 5 new `other` clips contain no keypad or unlock tones.
- **Exclusions:** following the user's rule ("exclude all lock clips without the locking melody"), the 2 lock clips
  without the melody are listed in `ml/dataset/raw/exclusions_20261206_200728.json` (labels unchanged).
- **`real1`:** clip-level split. Early stopping restored epoch 4, which predicts `other` for every window; test
  macro-F1 0.19.
  - Cause: the unweighted validation loss favoured the majority class.
  - Fix: the validation loss was weighted with the class weights.
- **`real2`:** still macro-F1 0.19, with lock predicted as door_close. With about 44 training clips the CNN overfits
  at once.
- **Learnability check:** a class-balanced logistic regression reached macro-F1 0.60 in 5-fold CV grouped by clip,
  so the data did contain the signal.
- **Superseded trainer options:** `--test-position`, `--exclude` and `--dry-run` were added to the 4-class trainer
  on this day. All three carry over to the binary trainer.
