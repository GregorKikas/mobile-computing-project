# Model development

## 1. Feature specification (single source of truth)

Implemented twice and kept identical:
- Kotlin: `android/app/src/main/java/com/heardelock/audio/{AudioConfig,LogMelProcessor,OnsetGate}.kt`
- Python: `ml/src/preprocessing/{features,onset}.py`

| Item | Value |
|---|---|
| Sample rate / format | 16 kHz, mono, PCM 16-bit; float = int16 / 32768 |
| Classifier window | 1 s = 16,000 samples |
| Window placement | `[onset − 0.2 s, onset + 0.8 s)` on the phone and in training |
| Frame / hop | 400 samples (25 ms) / 160 samples (10 ms), **no centre padding** → **98 frames** |
| Window function | periodic Hann, length 400 |
| FFT | 512-point; frame zero-padded on the right |
| Spectrum | power, \|X\|², 257 bins |
| Mel filterbank | 64 triangular filters, **HTK** mel (2595·log10(1+f/700)), 0–8000 Hz, **no area normalisation** (= librosa `htk=True, norm=None`) |
| Compression | natural log, `ln(mel + 1e-6)` |
| Tensor layout | `[1, 98, 64, 1]`, row-major `[frame][mel]` |
| Normalisation | scalar mean/variance of the training log-mel, **inside the model** (Keras `Normalization` layer) |

Onset gate (20 ms non-overlapping frames): `energyDb = 10·log10(mean(x²)+1e-10)`. The spectral flux is the
normalised positive magnitude difference over a 512-point Hann FFT. An onset fires if the energy is above −65 dBFS,
the gate is outside its 0.4 s refractory period, and the energy is **≥18 dB above an adaptive noise floor**, or
**≥9 dB above it with flux ≥0.6**.

**Parity (verified):**
- Kotlin and Python log-mel on the same WAV: max abs diff **9.5 × 10⁻⁷** (`AudioPipelineTest.logMelMatchesPythonReference`).
- Python filterbank vs librosa: max abs diff **3 × 10⁻⁸**.
- The onset gate yields identical onset indices in both languages (`onsetGateMatchesPythonReference`).
- To regenerate the vectors after any change, run `python -m src.preprocessing.make_parity_vectors`.

## 2. Architecture

Follows the proposal: four conv blocks, ~100k parameters. Four classes (`lock, door_open, door_close, other`). The
proposal's `unlock` class was removed on 2026-12-06: the event logic only needs the lock sound, and unlock melodies
and keypad tones are hard negatives in `other`.

```
log_mel [98,64,1] → Normalization → 4 × (Conv3×3 [16,32,64,128] → BN → ReLU → MaxPool2 (first 3))
→ GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax           total 98,388 parameters
```

Only standard conv, BN, ReLU, pool and dense ops are used, so the model converts cleanly to full-integer int8.

## 3. Training

`ml/src/training/train.py`:
- **Data:** each validated 3 s clip contributes 1 s windows at the onsets found by the mirrored onset gate (up
  to 3 per clip; loudest frame if none). `other` clips also add random windows, so the negatives cover both
  "something sudden" and background.
- **Augmentation** (training split only): time jitter ±0.1 s, gain ±6 dB, 2nd-order low-pass at
  1.5/2.5/4 kHz (pocket muffling, p=0.5), and background noise from training `other` clips at 0–20 dB SNR
  (p=0.6).
- **Splits avoid leakage:** windows of one clip never cross splits.
  - With ≥3 recording sessions, the split is **grouped by session**.
  - With a test door given, the split is **cross-door**.
  - Otherwise it is clip-level and is explicitly labelled **OPTIMISTIC** in every report.
- **Optimisation:** class-balanced weights, Adam 1e-3, up to 60 epochs, early stopping on validation loss
  (patience 12, best weights restored), best checkpoint saved, seed 42.
- **Outputs** (`ml/models/<run>/`): `model.keras`, `best.keras`, `config.json`, `split.json`,
  `history.csv`, `curves.png`, `arrays.npz`.

## 4. Quantisation and Android integration

`ml/src/quantization/quantize.py` produces fp32, dynamic-range and full-integer **int8** TFLite models.
The int8 variant uses a representative set of 300 training windows and int8 input and output. The script
compares size, macro-F1, agreement with Keras and host latency.

`ml/src/export/export_android.py` copies the chosen model to `android/app/src/main/assets/models/heardelock.tflite`
and writes `model_metadata.json`. **It refuses runs trained on synthetic data.**

Android contract (`ml/SoundClassifier.kt`):

| | |
|---|---|
| Input | `[1,98,64,1]`, int8 (scale/zero-point read from the tensor) or float32; raw log-mel |
| Output | `[1,4]` softmax, int8 dequantised as `(q − zp) × scale`; the output size must equal the class count |
| Class order | `lock, door_open, door_close, other` (from metadata). A model whose `class_order` differs from `AudioConfig.CLASS_LABELS` (e.g. an old 5-class model) is refused with a model error; `export_android.py` refuses such runs too |
| Decision | top-1; a class counts as heard if its confidence is ≥ 0.6 (`EventStateMachine.Config.minConfidence`) |
| No model | status **MODEL NOT AVAILABLE**; `classify()` returns null; nothing is simulated |

The int8 path was verified on a Pixel 7a by the instrumented test `ModelInferenceTest`, which agrees with
Python TFLite within ±0.01 per class. That test uses a test-APK-only fixture model (regenerated with four
outputs on 2026-12-06 from the synthetic smoke run).

### Legacy `unlock` clips (migration)
- **Phone (2026-12-06):** the dataset held 9 clips, all `other`. No `unlock` clips existed, so no migration was
  needed.
- **On the phone:** if older `unlock` clips exist, they stay in `clips/unlock/` with their metadata unchanged.
  - The Collect screen lists them as "legacy".
  - The dataset export includes them unchanged.
- **In the pipeline:** the validator reports them as `legacy_label_excluded` and training excludes them.
- **To use them as negatives:** relabel them deliberately to `other`. Edit the label in the exported metadata and
  keep the original as an `original_label` field. Nothing is relabelled automatically.
