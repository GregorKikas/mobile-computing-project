# Model evaluation

## Status

**No model has been trained on real recordings yet.** No real lock or door clips existed when this was written
(2026-12-05), so:

- The app ships **without** a model and shows **MODEL NOT AVAILABLE**. No predictions are simulated.
- The full pipeline (validation → training → evaluation → int8 quantisation → export) was run end to end on a
  **synthetic smoke-test dataset**. That checks the code paths only. Its metrics are **not results** and are not
  reported as such. The export step refuses synthetic runs.

After the first real recordings, run the workflow in `ml/README.md` and paste the generated reports below.

## What each run reports

- **`evaluate.py`**:
  - per-class precision, recall and F1, macro-F1 and accuracy
  - the confusion matrix (`.png` and markdown)
  - false positives on `other` at the app's 0.6 confidence threshold
  - false alarms per hour, **only when ≥10 min of negative audio is in the test split**; otherwise the report
    states that there is too little negative audio
- **`quantize.py`**: fp32, dynamic-range and int8 — size, macro-F1, Δ macro-F1 vs fp32, agreement with Keras, and
  host median/p95 latency over 1,000 runs.
- **Every report** states the split type. Grouped-by-session and cross-door splits are honest. A clip-level split is
  labelled **OPTIMISTIC**.

## Measured so far (genuine)

| Measurement | Value | How |
|---|---|---|
| Model size (architecture) | 98,517 parameters | `model.count_params()` |
| int8 vs fp32 file size | 106.8 KiB vs 386.2 KiB (3.6× smaller) | same architecture; smoke weights, but size does not depend on the data |
| **On-device int8 latency, Pixel 7a (Android 17)** | **median 1.73 ms, p95 1.84 ms** (200 runs, 2 threads) | `ModelInferenceTest` on the phone; latency does not depend on the weights |
| Kotlin vs Python int8 output | agree within ±0.01 per class | `ModelInferenceTest.int8InferenceMatchesPython` |
| Kotlin vs Python log-mel | max abs diff 9.5 × 10⁻⁷ | `AudioPipelineTest` |

For the 1,000-run benchmark from the proposal, use the app's Debug tab → *Run 1000-inference benchmark* once a
real model is installed.

## Proposal goals still open (need real data)

- Lock-event recall ≥95 % within-door and ≥90 % on an unseen door
- int8 ≈4× smaller with ≤1 point macro-F1 loss (3.6× size measured; F1 loss pending)
- ≤1 false alert per day

## Results

*(pending real recordings — insert `ml/models/<run>/evaluation_keras.md`, `evaluation_int8.md` and
`quantization_report.md` here, and state that the dataset is preliminary)*
