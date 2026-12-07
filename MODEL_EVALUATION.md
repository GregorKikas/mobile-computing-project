# Model evaluation — binary locking-melody classifier

All numbers on this page are measurements from real recordings. Each one names the file it comes from:
- pipeline outputs in `ml/models/bin1/` (git-ignored; they contain the user's own data);
- the Pixel 7a benchmark export.

The evaluated model is **EXPERIMENTAL**:
- it is packaged only for the app's **Experiments** screen;
- it is **not** installed as the monitoring model, so monitoring still shows MODEL NOT AVAILABLE.

The reason is that the dataset is far too small to call any model production-ready (see "Limitations").

**Task.** Does a 1 s audio window contain the door's electronic **locking melody**? The classes are `lock` and
`not_lock`. Door opening, door closing, keypad tones, unlock melodies, footsteps, speech and background are all
`not_lock`.

## Run `bin2` (2026-12-07): current EXPERIMENTAL model (Experiments screen only)

**Status:** sections 1–7 below describe `bin1`. `bin2` is the run now exported to the experiment assets; it is not a
monitoring model, and monitoring still shows MODEL NOT AVAILABLE. Source files are in `ml/models/bin2/`:
`config.json`, `cv_report.md`, `evaluation_*.json`, `optimization_comparison.md`, `compare_bin1.md` and
`long_audio_*.json`.

**Data:** export `heardelock_dataset_20261206_235403` (121 recordings). Sidecar files, all in `ml/dataset/raw/`, in this
order:
1. `exclusions_20261206_235403.json`: 1 melody-less lock clip and the 10 Android-silenced recordings.
2. `annotations_auto_20261206_200728.json`
3. `annotations_subtypes_20261206_200728.json`
4. `annotations_reviewed_20261207.json`: 23:41:04 melody 4.966–5.490 s, reviewed by the user.
5. `annotations_quality_20261206_235403.json` (last): exact-zero tails of 17 older pocket clips. This drops the only lock
   window of the 20:04:01 clip.

| | Recordings | Labelled windows (lock / not_lock / ambiguous dropped) |
|---|---|---|
| Development (occasions 02:22, 12:31, 20:01, 22:22) | 74: 13 lock, 61 not_lock | 12 / 339 / 50 (training: 1,116 after augmentation, 100 lock) |
| **Held-out test** (occasion 23:22–23:54, never used for selection, threshold or calibration) | 36: 15 lock (6 hand, 9 pocket), 21 not_lock (7 keypad, 4 background, 3 door_open, 7 unspecified) | 22 / 1,150 / 39; 1,211 session windows |

**Model selection** (5-fold cross-validation grouped by recording, development data only):

| Candidate | Parameters | Epochs | CV macro-F1 |
|---|---|---|---|
| linear | 258 | 40 | 0.827 |
| small CNN | 6,122 | 26 | 0.948 |
| **four-block CNN** (selected) | 98,130 | 17 | **1.000** |

The decision rule, chosen on the out-of-fold development replay, is **p(lock) ≥ 0.80 in 1 window**: thresholds 0.5–0.8
all detect 13 of 13 with 0 false events, and the highest is taken.

**Held-out test, FP32 and INT8 identical:**

| Metric | Value |
|---|---|
| Accuracy | 0.992 |
| Precision (lock) | 1.000 |
| Recall (lock) | 0.591 |
| F1 (lock) | 0.743 |
| Macro-F1 | 0.869 |
| Confusion matrix (rows = true lock, not_lock) | [[13, 9], [0, 1150]] |
| False positives by source | keypad 0/125, background 0/302, door_open 0/34, unspecified 0/501 |
| Sessions | 11 of 15 lock recordings detected: hand 6/6, **pocket 5/9**. Delay median 0.48 s (0.22–0.85 s). 0 of 21 negatives with a false event; 0 events in 8.3 min without stopping (not a reliable per-hour rate) |
| Highest p(lock) on a negative window | 0.68 |

**The four missed pocket recordings** (23:35:34, 23:43:39, 23:46:14, 23:52:21) peak at p(lock) 0.15–0.54. Development
data contains only 5 pocket lock recordings, one of which (20:04:01) has no usable lock window.

**`bin1` vs `bin2` on identical inputs** (`bin2` test set; `bin1` never saw any of these recordings, which is checked):

| | Precision | Recall | Macro-F1 | Confusion matrix | Sessions | False events (continuing) |
|---|---|---|---|---|---|---|
| bin1 FP32 (p ≥ 0.70) | 0.359 | 0.636 | 0.722 | [[14, 8], [25, 1125]] | 11/15 | 9, all in the 170 s hand-held ordinary-activity recording |
| bin1 INT8 | 0.341 | 0.636 | 0.715 | [[14, 8], [27, 1123]] | 11/15 | 9 |
| **bin2 FP32 = INT8** (p ≥ 0.80) | **1.000** | 0.591 | **0.869** | [[13, 9], [0, 1150]] | 11/15 | **0** |

**Long feasibility audio** (13.4 min, evaluation only, the same files for both runs):
- `bin1`: 11 of 12 melodies detected, 0 false events.
- **`bin2`: 9 of 12 detected (all 3 misses in the 21:11 pocket session), 0 false events.** Highest p(lock) outside
  the melodies is 0.10, against 0.19 for `bin1`.

So `bin2` is more conservative: it removes the false alarms, at the cost of pocket recall.

**FP32 vs INT8:**
- **Size:** 393,920 B vs **108,944 B** (−72.3 %).
- **Accuracy:** identical confusion matrices and sessions. Agreement with Keras 1.000; INT8 max |Δp| 0.021.
- **Host latency (development PC, not the phone):** model only 0.70 vs 0.41 ms (median); with preprocessing 1.97 vs
  1.68 ms.
- **Pixel 7a:** not measured for `bin2` (nothing was installed). The architecture is the same as `bin1` (3.09 vs
  1.77 ms on the phone), but `bin2`'s phone latency is not claimed until measured.

**Limitations:**
- The test set is one occasion, one door and one phone.
- 15 positive recordings give wide confidence intervals: recall 0.59 rests on 22 windows.
- Pocket recall is weak.
- There are still no unlock-melody negatives.
- 8.3 min of test negative audio is too little for a false-alarm rate.

**Not production-ready.**

## Final combined training (2026-12-07): Door 1 / Pixel + Door 2 / iPhone, E0 vs E3

**MONITORING MODEL (approved by the user 2026-12-07): E0 INT8.**
- **Export:** `export_android.py --run final_combined_20261207/E0 --variant int8 --approve-production`.
- **Files:** `android/app/src/main/assets/models/heardelock.tflite` (108,944 B, byte-identical to the evaluated
  model) and `model_metadata.json`.
- **Decision rule:** p(lock) ≥ 0.50 in 1 window, frozen from development data.
- **Final test:** 11/11 lock recordings, 3 false lock events in 33.5 min.
- **Installed:** on the Pixel 2026-12-07 15:37:25.

**Pixel 7a benchmark of E0** (2026-12-07 15:59:10; existing `ExperimentBenchmarkTest`):
- **Setup:** debug build `com.heardelock.debug`, installed alongside production. 2 threads, 20 warm-up runs, 300
  timed runs per model.
- **Inputs:** 200 identical final-test windows (18 lock, 182 not_lock) from `ml/src/export/export_benchmark.py`.
- **Source:** `ml/models/final_combined_20261207/E0/device_benchmark_pixel7a.json`.

| | FP32 (393,920 B) | INT8 (108,944 B; the monitoring model) |
|---|---|---|
| Inference, median / p95 | 3.04 / 3.26 ms | **1.76 / 1.87 ms** (−42 %) |
| Log-mel preprocessing, median / p95 | 4.53 / 4.65 ms | 4.47 / 4.60 ms |
| Total, median / p95 | 7.60 / 7.85 ms | **6.25 / 6.48 ms** |
| Confusion matrix on the 200 windows | [[18, 0], [1, 181]] | [[18, 0], [1, 181]] |
| On-device p(lock) vs Python | max difference 5e-7 | max difference 5e-7 |

FP32 and INT8 make the same decision on all 200 windows (max |Δp| 0.012). At one window every 0.5 s, INT8 uses about
1.3 % of the real-time budget.

**Update (2026-12-07): the extra 0.6 gate has been REMOVED from the app.** The model metadata's rule (E0: p(lock) ≥ 0.50
in 1 window) is now the only decision rule. The deployed result is therefore the "without gate" result: INT8 11/11
lock recordings, 3 false lock events in 33.5 min. Both rules give the same INT8 result on the final test.

**Deployed decision path before the removal, re-evaluated** (2026-12-07; `ml/src/evaluation/evaluate_gate.py`; result
`evaluation_gate_0.6.json`):
- **The rule on the phone:** the event state machine also requires the lock event's confidence at emission to be
  ≥ 0.6 (`EventStateMachine.Config.minConfidence`). With K = 1 that is the first window ≥ 0.50; a rejected run is not
  rescued by later windows.
- **Re-evaluation on the same final-test sessions:**
  - **INT8 (installed):** unchanged. 11/11 lock recordings, 3 false lock events in 33.5 min, median delay 0.53 s.
  - **FP32:** 11/11, 2 false events. The iPhone-background event at 0.59 is rejected.
- **Margins:** lock events fire at confidence ≥ 0.996, so the gate cannot cost a lock detection here. The INT8 false
  events are at 0.836, 0.648 and 0.602, two of them close to the gate.
- **Status:** these sessions were already used; this re-evaluates the frozen model under the deployed rule, not a new
  independent test.

**Known limits** (also stored in the model metadata): no independent Door 2 validation; no hand-held locks in the
final test; the false-alarm rate is far above the proposal's goal of at most 1 per day.

**Code and outputs:**
- `ml/src/dataset/import_iphone.py`: iPhone import.
- `ml/src/experiments/final_combined.py`: training and evaluation.
- `ml/models/final_combined_20261207/` (git-ignored): `report.md`, `results.json`, the models, and
  `bin2_on_final_test.json`.

**Nothing is installed for monitoring.** MODEL NOT AVAILABLE stays.

### Combined dataset (originals unchanged)
| Source | Device / door | Eligible recordings | lock | not_lock | Audio |
|---|---|---|---|---|---|
| Pixel export `heardelock_dataset_20261207_134029` (142 rows; the 11 earlier exclusions applied) | Pixel 7a / Door 1 | 131 | 39 | 92 | lock 276 s, not_lock about 47 min |
| iPhone `door-audio-2026-12-07` + `hand-pocket-audio-2026-12-07`, resampled 22.05 → 16 kHz (polyphase), split into pieces ≤ 180 s | iPhone / Door 2 (12:48 background: door not verified) | 33 | 10 | 23 | lock 154 s, not_lock 21 min |

**Notes on the iPhone data:**
- **Skipped:** the 10 iPhone "in hand"/"in pocket" files contain no lock melody from either door. They have a
  ≈ 2375 Hz double beep, so their content is unidentified and they need the user's description.
- **Mapping:** "opening the door" (keypad beeps + unlock melody) → `door_open` / subtype keypad, i.e. not_lock.
  "door sounds" → other. Background → not_lock.
- **Door 2 lock intervals:** from the tone rule, checked against the three-note sequence; not drawn by hand.

**Device levels** (not normalised away):

| | Background (median) | Lock melody | Peak |
|---|---|---|---|
| Pixel | −68.9 dBFS | −70.3 dBFS | −34 dBFS |
| iPhone | −44.7 dBFS | −38.2 dBFS | −12 dBFS |

The iPhone is about 24–32 dB louder.

### Protocol
- **Sessions:** collection occasions per device.
- **Final test:** only sessions never used before: Pixel 10:42–11:06 (8 lock pocket, 2 × 180 s background), Pixel
  12:50–13:27 (3 lock pocket, 2 keypad, 1 hand 136 s, 5 × 180 s background), and the iPhone 12:48 background
  (9.8 min). There is no hand lock and no Door 2 lock recording in the final test.
- **Development:** the Pixel sessions 02:22 … 23:22–23:54 and the Door 2 iPhone session.
- **Selection:** leave-one-session-out with identical folds and seeds for both configurations. The epoch and decision
  rule are frozen first; then each configuration is retrained on all development data and evaluated once.
- **Augmentation sources:** background for mixing comes from development sessions only.
- **The only difference between E0 and E3 is real-background mixing.**
- **After use:** the final-test sessions are now marked as used in `evaluation_history.json`.

### Results
| | E0 (26 epochs, p ≥ 0.50) | E3 (18 epochs, p ≥ 0.95) | bin2 (frozen, p ≥ 0.80; context only) |
|---|---|---|---|
| **Final test: lock recordings** (Pixel / Door 1, all pocket) | **11/11** | **11/11** | 8/11 |
| Final test: window precision / recall / F1 | 0.783 / 1.000 / 0.878 | 0.367 / 1.000 / 0.537 | 1.000 / 0.444 / 0.615 |
| Final test: confusion matrix | [[18, 0], [5, 4250]] | [[18, 0], [31, 4224]] | [[8, 10], [0, 4255]] |
| Final test: false lock events in 33.5 min of negative audio | **3** (5.4/h): 2 Pixel background, 1 iPhone background | **10** (17.9/h): 7 in the 136 s hand recording 13:13:08, 3 Pixel background | **0** |
| Final test: keypad (2 recordings, 39 windows) | 0 false positives | 0 false positives | 0 false positives |
| Final test: detection delay, median | 0.53 s | 0.53 s | 0.55 s |
| Development (LOSO): lock recordings, Door 1 / Pixel | 18/28 (pocket 8/14, hand 10/14), 8 false events in 11.5 min | 22/28 (pocket 8/14, hand 14/14), 2 false events | – |
| Development (LOSO): Door 2 / iPhone fold (model trained without Door 2) | 0/10 | 0/10 | 0/10 (earlier) |
| FP32 / INT8 size; INT8 decision agreement | 393,920 / 108,944 B; 1.000 | 393,920 / 108,944 B; 0.999 (max Δp 0.14) | 393,920 / 108,944 B |

### Findings and limitations
- **E3 is not the better model on independent data.** It finds the same 11/11 lock recordings as E0 but produces
  3× the false lock events. In the 13:13:08 hand recording, repeated tones at 2.0–2.4 kHz (no lock melody) drive E3
  to p ≈ 1.0 for about 50 s; E0 stays below 0.2. E3 was better only in leave-one-session-out on development data.
- **False alarms are the safety-critical error here** ("lock sound detected" when the door did not lock).
  - E0: 3 events in 33.5 min.
  - bin2: 0 events, but it misses 3/11.
  - None reaches the proposal's ≤ 1 false alert per day.
- **Door 2 lock detection is NOT validated.**
  - All Door 2 lock audio comes from one iPhone session, and it was used for training.
  - Models trained without it detect 0/10.
  - There is no Pixel recording of Door 2.
- **Gaps in the final test:** no hand-held lock recordings, a single door, and 11 positives.
- **Pixel 7a latency:** not measured for these models; nothing was installed. The architecture is identical to bin2
  (INT8 1.77 ms on the phone).

### Controlled experiments (2026-12-07): volume, background mixing, normalisation; leave-one-session-out

**EXPERIMENTAL; no model is selected or exported.**
- **Code:** `ml/src/experiments/loso.py`.
- **Results:** `ml/models/exp_loso_20261207/` (git-ignored), including `report.md` with every table and
  `false_events_summary.json`.

**Setup:**
- **Factors:** each configuration changes one factor of the `bin2` recipe. The four-block CNN, the data
  (110 recordings, Door 1) and the seeds stay the same.
- **Folds:** one per collection session, 5 in all.
  - occ0 has no lock recording and only measures false positives.
  - occ3 has only 2 lock and 2 not_lock recordings.
  - occ4 (23:22–23:54) is **design-informed**: these methods were designed after studying its errors.
- **Selection:** epoch and threshold are chosen on the pooled out-of-fold predictions they are reported on. The
  numbers are optimistic; the comparison is the point.
- **Augmentation sources:** background for mixing always comes from training sessions. Background mixing is applied
  equally to not_lock windows, so loud background is never a cue for "lock".
- **Stress tests:** use only the held-out session's own windows and background.

| Config | Change | Pocket rec. | Hand rec. | Precision / recall (window) | Macro-F1 | CM [[TP,FN],[FP,TN]] | Real false lock events* |
|---|---|---|---|---|---|---|---|
| E0 | `bin2` recipe (±6 dB, global normalisation) | 8/14 | 14/14 | 1.000 / 0.647 | 0.891 | [[22, 12], [0, 1489]] | 0 |
| E1 | ±12 dB gain | 8/14 | 14/14 | 0.880 / 0.647 | 0.870 | [[22, 12], [3, 1486]] | 2 |
| E2 | ±20 dB gain | 8/14 | 14/14 | 0.880 / 0.647 | 0.870 | [[22, 12], [3, 1486]] | 2 |
| **E3** | **real background at 5/10/15/20 dB** | **13/14** | 14/14 | 0.906 / **0.853** | **0.938** | [[29, 5], [3, 1486]] | 3 (2 recordings) |
| E4 | per-window level normalisation | 8/14 | 14/14 | 1.000 / 0.647 | 0.891 | [[22, 12], [0, 1489]] | 0 |
| E5 | per-band normalisation | 10/14 | 14/14 | 0.889 / 0.706 | 0.891 | [[24, 10], [3, 1486]] | 3 (keypad / unlock) |
| E6 | ±20 dB + background | 13/14 | 14/14 | 0.848 / 0.824 | 0.916 | [[28, 6], [5, 1484]] | 4 |
| E7 | ±20 dB + background + per-window | 8/14 | 14/14 | 0.957 / 0.647 | 0.884 | [[22, 12], [1, 1488]] | 1 |

\* In 11.5 min of negative audio, excluding two old door_close clips that end with the real lock melody's onset. These
are counts; 11.5 min is far too little for a per-hour rate.

**Findings:**
- **Real-background mixing (E3) is the only change that recovers the weak pocket melodies.** It detects 13/14 pocket
  recordings against 8/14 and is better at every stress ratio: pocket windows at 5/10/15/20 dB 8/7/11/12 of 19,
  against 6/6/6/6.
- **E3's cost** is 3 false events in two ordinary hand recordings (23:39:51, and the 170 s TV/music recording
  23:50:06).
- **Gain augmentation alone (E1, E2) does not help pocket recall**, but it removes the baseline's collapse when audio
  is 20 dB louder (false-positive windows 74/506 → 3/506).
- **Per-window normalisation (E4, E7) does not help pocket recall,** and it cancels the background-mixing gain when
  combined (E7). Quiet audio (−20 dB) also gets worse, probably because of the log floor.
- **Per-band normalisation (E5)** recovers 2 pocket recordings but raises false events on keypad / unlock melodies.
- **Every configuration is perfect without the design-informed occ4 fold.** All differences come from occ4, so the
  evidence is weak and biased in favour of the new methods.
- **Model cost:** the size is unchanged. INT8 is 108,944–109,472 B and agrees with Keras on 100 % of predictions. The
  normalisation layers convert to INT8 without problems.

**Conclusion:** E3 is the most promising candidate for the next independent test. It is not adopted. A NEW collection
session must decide it, before any model is retrained for production. Monitoring keeps MODEL NOT AVAILABLE.

### Investigation (2026-12-07): bin2 pocket misses, keypad / unlock audit, Door 2

Diagnosis only: nothing was retrained or tuned, and no threshold, annotation or model changed. **The 23:22–23:54 occasion is now marked
as a USED evaluation set** (`ml/dataset/raw/evaluation_history.json`). It is development data from now on, and the next
final test must be a new occasion.

**Pocket misses (23:35:34, 23:43:39, 23:46:14, 23:52:21):** the complete locking melody is present in all four.
- **Same melody:** same notes (≈ 2612 → 2090/4179 → 3507 Hz) and same timing as the detected recordings.
- **Weaker melody:** much lower melody-to-background ratio, middle note 5–13 dB and last note 16–20 dB, against
  15–25 and 27–38 dB in most detected ones.
- **Louder background:** −56 to −61 dBFS, against −72 to −76 dBFS for every development pocket lock recording.
- **Best p(lock):** at any window offset 0.05–0.72, so the 0.5 s grid is not the main cause.
- **The door thud** before the melody raises p in 2 of the 4 (0.05 → 0.41 and 0.12 → 0.41), a mild reliance on context.

**Level sensitivity:** Door 1 lock recordings that score 1.0 fall to 0.01–0.09 when turned up by 26 dB, and
level-matching the missed recordings down makes them worse. Training gain augmentation is only ±6 dB, with fixed
input normalisation.

**Development data:** only 5 pocket lock recordings (4 lock windows; the 20:04:01 window was dropped), all 3 s clips,
all with quiet backgrounds, from 2 occasions. Cross-validation grouped by recording reached 1.000 against a held-out
recall of 0.59: it shares occasions between folds and has 2–3 positives per fold, so it is optimistic.

**Keypad and unlock melody** (Door 1, eligible, checked by eye on spectrograms):
- **12 recordings with keypad beeps** (2656 Hz). **11 of them also contain the electronic unlock melody**: an
  alternating ≈ 4062/4344 Hz figure with half-frequency partials, about 0.6–0.8 s after the bolt click.
- 12:49:17 ends before its unlock melody. No unlock-only recording was confirmed.
- 5 of the 11 are confirmed by an automatic detector that is 9/10 with 0 false on Door 2. The other 6 are faint and
  confirmed by eye.
- **Split:** 4 keypad / 3 unlock in the earlier occasions, 8 / 8 in 23:22–23:54. **By position (unlock):** pocket 6,
  hand 5.
- The `negative_subtype` field holds a single value. Two recordings carry keypad content without a keypad subtype:
  20:03:16 (door_open) and 23:53:30 (unspecified). A multi-value content tag would need a new sidecar file; not applied.

**Door 2 audio** (`door-audio-2026-12-07.zip`):
- **Recorder:** an iPhone at 22.05 kHz, 25 dB louder than the Pixel, no app metadata and no position.
- **Content:** 10 lock, 10 opening (keypad 2437 Hz + unlock 4031/4312 Hz), 5 door sounds, 3 background (9 min).
- **Melody:** the lock melody has the same three-note figure (2590 → 4168 → 3473 Hz), 0.3–1.0 % lower than Door 1's,
  with a different ratio per note, so the lock itself is tuned differently.
- **Frozen bin2 (p ≥ 0.80):** 0 of 10 Door 2 locks (max p 0.003), 0 false events in 18 negatives (1,598 windows).
  Level-matching does not help (max 0.047). The cross-door result is confounded by the different device.
- **Melody intervals** come from the tone rule only (a proxy, not reviewed).

## 1. Data (`bin1`; export `heardelock_dataset_20261206_200728`, Pixel 7a, one door)

| | Recordings | Audio | Hand / pocket |
|---|---|---|---|
| `lock` (verified melody) | 11 (13 recorded; 2 excluded: no locking melody in the audio) | 33 s | 6 / 5 |
| `not_lock` | 59 | 177 s | 21 / 38 |

- **Negative sources** (metadata only): door_open 12, door_close 11, keypad 2 (tone-audit annotation),
  unspecified 34. There are **no recordings of the unlock melody** as a separate negative.
- **Recording length:** every recording is 3 s, from the old fixed-length collection. The new 1–180 s collection
  was not yet used.
- **Collection occasions:** 3. Recording times more than 30 min apart start a new occasion; the app's session ID
  is per app run.
  - occ0: 02:22, 9 `not_lock`.
  - occ1: 12:31–12:50, 8 `lock` + 43 `not_lock`.
  - occ2: 20:01–20:05, 3 `lock` + 7 `not_lock`.
- **Melody annotations:** all 11 lock intervals were proposed by the tone rule `auto_tone_v1` (0.36–0.57 s long)
  and reviewed. Three `door_close` clips end with the first notes of the lock melody; those regions are
  **ambiguous** and their windows are never used as negatives.
- **Windows** (1 s every 0.5 s; windows that straddle the melody are dropped):

  | | lock | not_lock | ambiguous (dropped) |
  |---|---|---|---|
  | Development | 8 | 272 | 20 |
  | Test | 3 | 40 | 7 |

  Training used 879 windows after augmentation, 65 of them lock (`config.json`).

## 2. Model selection (development set only; `cv_report.md`)

- **Development set:** occasions occ0 and occ1, 60 recordings.
- **Folds:** 5-fold cross-validation, stratified and **grouped by recording**.
- **Per candidate:** trained for 40 epochs. The number of epochs is the one with the best mean validation
  macro-F1.

| Candidate | Parameters | Epochs | CV macro-F1 (mean) | Per fold |
|---|---|---|---|---|
| linear (logistic regression on per-band max/mean) | 258 | 39 | 0.710 | 0.56 / 0.70 / 0.82 / 0.74 / 0.73 |
| cnn_small (3 conv blocks, global max pooling) | 6,122 | 27 | 0.944 | 1.00 / 0.90 / 1.00 / 1.00 / 0.82 |
| **cnn** (4 conv blocks; selected) | 98,130 | 20 | **1.000** | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |

- **Decision rule:** chosen on the out-of-fold complete-session replay of the development set, as the best
  event-level F1. The result is **p(lock) ≥ 0.70 in 1 window**. With it, all 8 development lock recordings were
  detected, and none of the 52 development negatives (including both keypad clips) had a false event,
  out-of-fold.
- **Caveat:** each validation fold contains only 1–2 lock recordings (1–2 lock windows). A CV score of 1.000 is
  therefore **not** a precise estimate.

## 3. Held-out test (occasion occ2: 3 `lock` + 7 `not_lock` recordings, never used for selection)

Window level (`evaluation_fp32.json`, `evaluation_int8.json`):

| Metric | FP32 | INT8 |
|---|---|---|
| Accuracy | 1.000 | 1.000 |
| Precision (lock) | 1.000 | 1.000 |
| Recall (lock) | 1.000 | 1.000 |
| F1 (lock) | 1.000 | 1.000 |
| Macro-F1 | 1.000 | 1.000 |
| Confusion matrix, rows = true (lock, not_lock) | [[3, 0], [0, 40]] | [[3, 0], [0, 40]] |
| False positives / false negatives | 0 / 0 | 0 / 0 |
| False positives on door_close / door_open / unspecified windows | 0/5, 0/5, 0/25 | same |

Complete sessions (stop after lock, 180 s timeout):

| Result | FP32 and INT8 (identical) |
|---|---|
| Lock recordings detected | **3/3**, with 0 missed, 0 false early and 0 late events |
| Detection delay from the annotated melody start | median 0.38 s, range 0.25–0.50 s (includes waiting for the 1 s window) |
| Negative recordings with a false lock event | 0/7 |
| False alarms per hour | 0 events in 21 s of negative audio: **not a reliable rate** |
| By phone position | pocket 3/3 detected; the test occasion had no hand-held lock recording |
| Keypad and unlock-melody recordings in the test set | none, so not measured on held-out data |

**These perfect scores rest on 3 positive windows.** They show that the pipeline works end to end. They do not
show the true recall or precision.

## 4. Long continuous audio (evaluation only; `long_audio_keras.json`, `long_audio_int8.json`)

The model was also run over the two feasibility-experiment recordings, 2026-12-05 21:11 and 22:27. These are
real, continuous pocket audio: 804 s of walking, standing, keypad entry, unlock melodies, door chimes, interior
doors and 12 lock melodies. The replay covers every window, with no stopping, and counts every de-duplicated
event.

These recordings were **never used for training**. Their melody reference comes from the `auto_tone_v1` tone rule,
so it is a proxy, not a manual annotation.

| | FP32 | INT8 |
|---|---|---|
| Reference lock melodies detected | 11/12 | 11/12 |
| Delay after the melody start | 0.32–1.29 s | same |
| False lock events in 13.4 min | **0** | **0** |
| Highest p(lock) outside the melodies | 0.19 | 0.19 |

- **The miss** (21:11 session, 124.6 s): a short two-note group (2625 + 3500 Hz, 0.3 s) that lies outside the
  experiment's protocol cycles. The model gave it p(lock) 0.49.
- **Rate bound:** 0 false events in 13.4 min gives a 95 % upper bound of about 13 per hour. This is still far from
  the proposal's ≤ 1 false alert per day.

## 5. Optimisation: FP32 baseline vs INT8 post-training quantisation

INT8 is full-integer quantisation: int8 weights, activations, input and output. It was calibrated on 300 training
windows. Both models were evaluated on **identical** held-out inputs (`optimization_comparison.json`).

| Metric | FP32 | INT8 | Change |
|---|---|---|---|
| Model size | 393,920 B (384.7 KiB) | 108,944 B (106.4 KiB) | **−72.3 %** |
| Accuracy / precision / recall / F1 (held-out windows) | 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 | 0 (no measurable loss on 43 windows) |
| Confusion matrix | [[3, 0], [0, 40]] | [[3, 0], [0, 40]] | identical |
| Agreement with Keras (argmax) | 1.000 | 1.000 | max \|Δp\| 6e-8 / 0.004 |
| **Pixel 7a inference, median / p95** | **3.092 / 3.296 ms** | **1.774 / 1.887 ms** | **−42.6 % / −42.7 %** |
| Pixel 7a log-mel preprocessing, median / p95 | 4.535 / 4.672 ms | 4.538 / 4.633 ms | unchanged (same code) |
| Pixel 7a preprocessing + inference, median / p95 | 7.639 / 7.934 ms | 6.322 / 6.493 ms | −17.2 % / −18.2 % |
| Pixel 7a accuracy on the same 43 windows | 1.000 | 1.000 | on-device p(lock) equals Python to 4 decimals |
| Desktop (host) inference, median / p95 — **not the phone** | 0.307 / 0.396 ms | 0.185 / 0.235 ms | −39.8 % |

- **How the phone was measured:** `ExperimentBenchmarkTest` (instrumented test, same code as the app's *Run
  on-device benchmark* button), on the Pixel 7a with Android 17, 2026-12-06 21:57:46. It used LiteRT 1.4.0 with
  2 threads, 20 warm-up runs and 300 timed runs per model, on the 43 identical held-out windows.
  - "Inference" = input quantisation + interpreter run + dequantisation.
  - "Preprocessing" = 1 s log-mel.
  - Source: `ml/models/bin1/device_benchmark_pixel7a.json`.
- **Real-time budget:** at one window every 0.5 s, INT8 preprocessing plus inference (6.3 ms) uses about 1.3 % of
  the time budget.

## 6. Limitations

- **Very small, single-door, single-phone dataset:** 11 positive recordings and 3.5 min of audio in total. The
  held-out test has 3 positive windows, and every score has a wide confidence interval.
- **Hard negatives barely represented:** only 2 keypad clips (both in the development set), and no dedicated
  unlock-melody clips. The long-audio replay is the only evidence about keypad and unlock sounds, and its
  reference is a proxy.
- **No long negative recordings:** the 3-minute workflow is replayed on 3 s clips plus 13.4 min of feasibility
  audio. The false-alarm rate per hour is not established.
- **Automatic melody annotations:** proposed by the tone rule and reviewed, but not drawn by hand.
- **Artificial silence at the end of 12 pocket clips** (found 2026-12-06):
  - **What:** the last 0.06–0.36 s are exact zeros. Android silenced the old in-screen recorder after the screen
    turned off.
  - **Which clips:** 5 door_close, 3 door_open, 3 lock (1 development, 2 in the held-out occasion) and 1 other.
  - **Effect:** small but real. Only the last window of each clip is touched, and the melody windows are earlier in
    the clip.
  - **Status:** the evaluated run `bin1` still includes them. Collect now records in a microphone foreground service
    and rejects silenced captures.
- **Ambiguous windows dropped:** windows straddling a melody are excluded from training and window metrics. The
  session replay sees them all.
- **Doorway detector:** false triggers during ordinary daily activity are not fully established (see
  SENSOR_EVALUATION.md). They only start the microphone; they cannot create a lock event.

## 7. Further recordings needed (priority order)

1. **≥ 30 lock recordings,** at least 15 in hand and 15 in pocket, on ≥ 3 different occasions or days. Use the new
   Start/Stop recording and let the recording run 2–3 s past the melody, then confirm the interval in the review
   step.
2. **≥ 10 keypad-tone recordings and ≥ 10 unlock-melody recordings,** clearly audible, from outside and inside,
   in hand and pocket. Label them `not_lock` with the matching subtype.
3. **Several long `not_lock` recordings (60–180 s)** of ordinary activity near the door: walking, talking,
   kitchen, TV, interior doors. These are what allow a per-hour false-alarm rate.
4. **A few complete departure recordings (30–60 s):** walk out, close the door, and keep recording until the lock
   melody has played. Label them `lock` and annotate the melody; the windows before it become negatives
   automatically.
5. **Door-close clips that stop before the lock melody,** so they are clean negatives.

Then:
1. Re-run `annotate_lock`, review the proposed intervals, then validate, train, evaluate, quantise, and run
   `export_experiment`.
2. Rebuild the app and re-run the on-device benchmark.
3. Install a model for monitoring only after review, with
   `export_android.py --approve-production`.

## Earlier attempts (for the record)

- **4-class CNN runs `real1` and `real2`:** macro-F1 0.19 each. They collapsed to one class because early stopping
  relied on one tiny validation set.
- **Diagnostic logistic regression:** 0.60, from 5-fold grouped cross-validation.
- **What fixed it:** grouped cross-validation for epoch and model selection, a sliding-window grid matching the
  phone, annotated melody windows, and the binary task.
