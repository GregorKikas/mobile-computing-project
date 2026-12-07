# Test results

Date: 2026-12-06 (binary ML update). Device: Google Pixel 7a, Android 17 (API 37). Host: Windows 11, JDK 21.0.13, Python 3.12.5.

## Automated

| Suite | Command | Result |
|---|---|---|
| Android JVM unit tests | `gradlew testDebugUnitTest` | **108/108 passed + 5 opt-in skipped (113)** (2026-12-06 23:08, screen-off microphone fix: + `MicrophoneArchitectureTest` 4, `CollectControllerTest` 7, `CaptureIntegrityTest` 5, `EventStateMachineTest` +6 → 30; earlier 22:03: 86/86 + 5 opt-in skipped (91), binary ML: + `LockEventDetectorTest` 6, `CombinedCrossingDetectorTest` 4, `DatasetModelTest` 5, `ExperimentDataTest` 4; `SoundClassesTest` 6, `EventStateMachineTest` 24 rewritten; earlier 21:00: 63/63 + 5 opt-in) |
| — `RealSessionReplayTest` (opt-in) | `HEARDELOCK_SESSION=<dir>` | Real session 20261205_211122 (interior excluded, alternating): MAGNETOMETER (DOOR-FRAME CROSSING); E 4/4, 0 false, direction 4/4, median lead 6.4 s; analysis takes 5.7 s on the JVM |
| — `RealSessionReplayTest` (opt-in), session 2 | same | Real session 20261205_222713 (protocol v3, interior excluded, alternating): **SENSOR DETECTION NOT RELIABLE**; E fitted 7.0 µT 5/6, 3 false; as applied (8.5 µT) 4/6 (3/3 IN, 1/3 OUT), 1 false; matches the on-phone report |
| — `MicrophoneArchitectureTest` (new) | | 4 passed (static manifest/source checks):
- Monitoring, Collect and experiment services declare and use the `microphone` FGS type, and none is exported.
- No boot receiver and no `START_STICKY`.
- The Collect screen no longer captures audio itself: only the controller wiring calls `ClipRecorder.record`, and the Record tap starts the service.
- Monitoring opens `AudioRecord` in exactly one place (`startMic`), reached only from the state machine's `startMic` output.
- The monitoring service never opens the microphone itself, and keeps its Stop action and partial wake lock |
| — `CollectControllerTest` (new) | | 7 passed: request → countdown → one capture until Stop; second request refused; a silenced capture finishes but is not saveable; Stop during the countdown cancels without opening the microphone; < 1 s discarded; service refusal reported, nothing recorded; recorder error → failed; unknown labels refused |
| — `CaptureIntegrityTest` (new) | | 5 passed:
- Real room noise with ~52 ms of start-up zeros is OK.
- The gap pattern of the 22:29:43 recording (zeros 3.10–11.82 s) is detected from the samples alone.
- Android silencing reports are converted to seconds and block saving.
- Silencing still active at Stop is closed at the last frame.
- Zero-run edges: 99.9 ms is not a gap; leading zeros are allowed up to 0.25 s; a 125 ms trailing run is a gap |
| — `EventStateMachineTest` | | 30 passed: the 24 below, plus 6 for Android silencing:
- A silenced departure without a lock ends as *Verification unavailable*, never *not detected*; silencing alone neither stops the microphone nor logs a result.
- Silencing still active at the timeout is counted.
- A lock heard after unsilencing still counts.
- A silenced arrival is *Verification unavailable*.
- Silencing outside an episode is ignored and not carried into the next one.
- MODEL NOT AVAILABLE takes precedence.

Earlier 24 (binary): lock event without any door close ends the episode; not_lock and old labels never end it; a door-close signal never stops the mic early; low confidence ignored; 3-min timeout → *Lock sound not detected within the observation period* (alert); no model → *Verification unavailable*; cancelled trigger shortens the window; late confirmation restores 180 s; Wi-Fi context (leave → not verified, blip, arrival via Wi-Fi ends on the lock); inward crossing alone starts the mic (Wi-Fi null/true/false); outward crossing; inward without lock → *Arrival — no lock sound heard*; UNCERTAIN never IN; mic failure → verification unavailable; state display |
| — `ShadowModeTest` (new, uncommitted) | | 10 passed (synthetic + measured tone sets). Added 2026-12-06: a dip longer than 2.5 s is logged as discarded, not dropped; the lock rule accepts all 7 measured lock-melody tone sets and rejects the 18-note tune, a two-off-set-tone group and the keypad, and the report excludes such a row from an old log; notes are matched only since the previous note; partial audio is flagged; unnoted activations are counted; non-lock tone groups become diagnostic `TONE_GROUP` rows. Original 7: a shadow-only outward crossing becomes a HYPOTHETICAL extra activation; existing detector first → recorded, no extra; ordinary movement → 0 false, a crossing inside an ordinary period → counted false; UNCERTAIN logged; lead computed only against captured LOCK_MELODY rows ("NO ACOUSTIC REFERENCE" otherwise, "audio captured, no lock melody" when audio had none); CSV round trip; audio reference mapped to boottime within 50 ms, keypad-like 1563 + 2656 Hz group rejected, noise gives no melody |
| — `ShadowReplayTest` (opt-in) | `HEARDELOCK_SHADOW_SESSIONS` | Both real sessions through the shadow code path: production state-machine outputs identical with and without shadow (722 / 912); phone-style reports and offline truth in SENSOR_EVALUATION.md §8. The report now lists every MELODY tone group with the lock-rule verdict: all true lock melodies are accepted; E / F / E ∪ F results unchanged after the 2026-12-06 fixes |
| — `SensorLoggerReplayTest` (opt-in) | `HEARDELOCK_SENSORLOGGER=<dirs>` | Raw Sensor Logger recordings through E, F and the **production `CombinedCrossingDetector`** at 20 Hz: pocket 12/12, hand 6/6, all final directions correct, no duplicate mic onsets, no extra confirmations (SENSOR_EVALUATION.md §12) |
| — `ShadowLogReportTest` (opt-in) | `HEARDELOCK_SHADOW_LOG=<csv>` | Re-summarises a phone export with the current report code. `shadow_20261206_004855`: 20 noted crossings; E 0/10 OUT, 10/10 IN; F 8/10 OUT (8/8 direction), 5/10 IN (4 IN, 1 UNCERTAIN); 1 tune excluded as a lock reference (SENSOR_EVALUATION.md §9) |
| — `MagneticStepCrossingDetectorTest` (new, uncommitted) | | 7 passed (synthetic): shallow outward crossing (≈7 µT dip, missed by E) → OUT at decision time, no mic during the dip; inward → IN; ordinary movement (gait sway + drift + transient dips, dip without persistent change, slow ramp, sit-down with weak rebound) → nothing; noise SD 0.8 µT ×5 seeds → OUT, noise alone → nothing; small persistent change → UNCERTAIN, never IN; candidates independent of decision thresholds; scoring measures lead from mic start and merges false activations |
| — `StepCrossingValidationTest` (opt-in) | `HEARDELOCK_CAL` / `HEARDELOCK_VAL` | Real sessions, calibration → validation (SENSOR_EVALUATION.md §7): primary fold E ∪ F 5/6, dir 5/5, 1 false on the independent session; reverse fold 4/4, dir 4/4, 1 false |
| — `DoorTriggerPipelineTest` (new) | | 4 passed (synthetic \|B\|, no Wi-Fi input): magnetometer samples → `MagneticFrameDetector` → `DoorTriggerMapper` → `EventStateMachine`; OUT and IN both start the mic at the dip onset (before the direction is known) and end on the lock sound; a step inside the ±1 µT dead band → UNCERTAIN → departure; dead-band edges |
| — `AudioPipelineTest` | | 5 passed: **Kotlin/Python log-mel max diff 9.5e-7**; onset-gate parity; WAV round trip; **every window on the 0.5 s grid** (0, 0.5, 1.0, 1.5 s for 2.5 s of audio); MODEL NOT AVAILABLE returns null; ring-buffer bounds |
| — `SoundClassesTest` | | 6 passed: classes `lock, not_lock`; Kotlin = `features.py` (classes, 0.5 s hop, 180 s); original-label mapping and negative subtypes = `labels.py`; old 4/5-class and reordered models refused; decision rule read from metadata; unknown labels counted, never relabelled |
| — `LockEventDetectorTest` (new) | | 6 passed: **42 shared Python cases** (session.py) reproduced exactly; window grid = Python; consecutive positives = one event; 2-consecutive rule; `LockMelodyLocator` finds the lock melody and ignores keypad tones; spectrogram/waveform helpers |
| — `CombinedCrossingDetectorTest` (new) | | 4 passed (synthetic, 20 Hz): shallow outward crossing missed by the dip detector is added once by the level-change detector (OUT, ~3-4 s after the dip); deep inward crossing reported once by the dip detector (IN, mic at the dip); walking → nothing; frozen parameters 3 / 3 / 11 / 0.5 |
| — `DatasetModelTest` (new) | | 5 passed: original → binary mapping and default subtypes; later annotations win without changing labels; statistics (counts, durations, subtypes, positions); new-recording rules (labels, 1-180 s, subtype only for not_lock, melody inside the recording); JSON round trip incl. old rows |
| — `ExperimentDataTest` (new) | | 4 passed: evaluation JSON parsing (incl. the real export when present); binary metrics; latency stats; benchmark JSON round trip; test-window binary parsing |
| — `DoorDetectorTest` | | 5 passed (synthetic signals; logic only): quiet → no trigger; onset latency < 1 s; open → confirm → close; refractory; magnetic excursion; feasibility analysis + A–D replay + trace CSV round trip |
| — `AutoFeasibilityTest` | | 6 passed (incl. door-frame direction OUT / IN / UNCERTAIN and tone groups); earlier 4 (synthetic): audio-clock fit recovers offset and rate, and flags the fallback; acoustic shapes (impact, melody, nothing in noise); full synthetic experiment → 5/5 opens, closes and lock melodies within 60 ms, cues and footsteps rejected, barometer 5/5 with 0 false → BAROMETER; no audible references → INCONCLUSIVE / not reliable |
| Android instrumented, **on the Pixel 7a** | `gradlew connectedDebugAndroidTest` | **3/3 passed** (2026-12-06 21:57; 2-output fixture + experiment benchmark). Release APK reinstalled as an update; firstInstallTime unchanged (2026-12-05 21:49:31); 71 dataset recordings still present |
| — `ModelInferenceTest.int8InferenceMatchesPython` | | LiteRT int8 output = Python TFLite within ±0.01/class with the **2-output** test fixture |
| — `ExperimentBenchmarkTest.fp32VersusInt8OnThisPhone` (new) | | FP32 vs INT8 on 43 identical held-out windows, 20 warm-up + 300 runs: inference median 3.092 vs **1.774 ms** (p95 3.296 vs 1.887); preprocessing 4.54 ms both; total 7.639 vs 6.322 ms; on-device accuracy 43/43 both; p(lock) = Python to 4 decimals |
| — `appWithoutModelReportsNotAvailable` | | passed |
| Python | `pytest -q tests` | **25/25 passed** (2026-12-06 22:03): binary mapping, non-destructive loading, annotations/exclusions/unknown labels, window grid vs Android vectors, window labels (lock / boundary / background), negative cap, occasion split without leakage, unannotated lock clips not used, lock-event rule (dedup, stop, timeout), session outcomes and false alarms/h, lock-event parity vectors current, 3 candidates with 2 outputs, **INT8 conversion + inference**, window metrics, export refusals (synthetic, class order, no approval), synthetic dataset → windows, validator durations 1-180 s + bad files; plus 5 feature/parity tests |
| ML real-data runs `real1`, `real2` (2026-12-06, 70 clips, clip-level split flagged OPTIMISTIC) | train → evaluate | **Not usable**: test macro-F1 0.19 for both (all `other`; then lock predicted as door_close). Not quantised or exported. Diagnostic logistic-regression baseline, 5-fold CV grouped by clip: macro-F1 0.60 |
| ML real-data run `bin1` (binary, 2026-12-06) | annotate → train (grouped CV) → evaluate → quantise → long-audio → export_experiment | CV: linear 0.710, cnn_small 0.944, **cnn 1.000** (selected); held-out occasion: 3/3 lock windows, 40/40 not_lock, sessions 3/3 detected, 0/7 false; FP32 = INT8; INT8 −72.3 % size; long feasibility audio 11/12 melodies, 0 false events in 13.4 min (MODEL_EVALUATION.md) |
| Python `pytest` after the iPhone import (2026-12-07) | `pytest -q tests` | **31/31 passed** (+1: the iPhone import resamples 22.05 → 16 kHz keeping pitch and level, splits recordings > 180 s into non-overlapping pieces, and skips unidentified folders) |
| Python `pytest` after the confidence-gate replay (2026-12-07) | `pytest -q tests` | **32/32 passed**. +1: the replay gate matches the phone (event rejected at 0.55 is not rescued by a later 0.99 window in the same run; refractory starts from the rejected event; default unchanged). `lock_event_vectors.json` regenerated byte-identical |
| Android JVM unit tests after removing the 0.6 gate (2026-12-07 16:40) | `gradlew testDebugUnitTest` | **111 passed + 5 opt-in skipped**. `EventStateMachineTest` 30: `lowConfidenceLockEventsAreIgnored` replaced by `everyConfirmedLockEventIsAcceptedTheModelMetadataAloneDefinesTheRule` (a lock event at 0.51 ends the episode with *Lock sound detected*) |
| E0 with the deployed 0.6 gate (2026-12-07) | `python -m src.evaluation.evaluate_gate --run final_combined_20261207/E0 --min-confidence 0.6` | INT8: 11/11 lock, 3 false events in 33.5 min (unchanged); FP32: 11/11, 2 false events |
| Android JVM unit tests after the Experiments update (2026-12-07 16:18) | `gradlew testDebugUnitTest` | **111 passed + 5 opt-in skipped**. `ExperimentDataTest` 7 (+3):
- the final_combined evaluation parses (no CV table, no PC latency, false lock events);
- the benchmark run / subset / agreement round trip works, and an untagged older result is recognisable;
- the packaged benchmark belongs to the packaged evaluation run, and the full evaluation is larger than the 200-window subset |
| Android instrumented **E0 benchmark on the Pixel 7a** (2026-12-07 15:59) | `adb shell am instrument -w -e class com.heardelock.ExperimentBenchmarkTest com.heardelock.debug.test/androidx.test.runner.AndroidJUnitRunner` | **1/1 passed**. E0 FP32 vs INT8 on 200 identical final-test windows: inference median 3.04 vs **1.76 ms** (p95 3.26 vs 1.87), preprocessing 4.53 / 4.47 ms, total 7.60 vs **6.25 ms**; identical confusion matrices [[18, 0], [1, 181]]; on-device p(lock) equals Python to 5e-7. The debug and test APKs (`com.heardelock.debug`, `.debug.test`) are installed alongside production, which was never touched |
| Final combined training E0 vs E3 (2026-12-07) | `python -m src.experiments.final_combined --config E0/E3` then `--report` | Final test (new sessions): E0 11/11 lock, 3 false events in 33.5 min; E3 11/11 lock, 10 false events; bin2 8/11, 0 false events (MODEL_EVALUATION.md, "Final combined training") |
| Python `pytest` after the experiment options (2026-12-07) | `pytest -q tests` | **30/30 passed**: the 25 earlier tests plus 5 new. The new tests check that augmentation defaults are unchanged (bin1/bin2 reproducible), that peak-limited gain never clips, the exact background-mixing ratio, that the mixed-copy count only applies when enabled, that per-window / per-band normalisation is gain-invariant while global is not, and that an already-used evaluation session is refused as the final test |
| ML controlled experiments E0–E7 (leave-one-session-out, 2026-12-07) | `python -m src.experiments.loso --config <E*>` then `--report` | See MODEL_EVALUATION.md, "Controlled experiments". E3 (real background mixing) detects pocket 13/14 vs baseline 8/14, with 3 vs 0 real false events in 11.5 min of negative audio; all differences come from the design-informed session; nothing selected or exported |
| ML real-data run `bin2` (binary, 2026-12-07) | train (grouped CV, test = occasion 23:22–23:54) → evaluate → quantise → compare_runs → long-audio → export_experiment | CV: linear 0.827, small CNN 0.948, four-block CNN 1.000 (selected); rule p ≥ 0.80.

Held-out: 22 lock / 1,150 not_lock windows → precision 1.000, recall 0.591, macro-F1 0.869, FP32 = INT8; sessions 11/15 (pocket 5/9), 0/21 false.

`bin1` on identical inputs: precision 0.359, 25 false-positive windows, 9 false events. Long audio 9/12, 0 false (`bin1` 11/12, 0 false).

After the export: `ExperimentDataTest` 4/4 (parses the `bin2` `evaluation.json`), pytest 25/25 (MODEL_EVALUATION.md) |
| ML pipeline smoke run (SYNTHETIC data, test fixture only) | make_synthetic_smoke → train → quantise → make_instrumented_fixture | Runs end to end; both exports **REFUSE** synthetic runs |

## Physical device tests (performed on the Pixel 7a)

| Test | Result |
|---|---|
| Install + launch | ✅ no crash |
| 16 KB page-size check (Android 17) | ❌ with TFLite 2.16.1 → ✅ after switching to LiteRT 1.4.0 + graphics-path 1.0.1 |
| Sensor availability | ✅ pressure (ICP20100), magnetometer (MMC56X3X), step detector |
| Permission dialogs on Start Monitoring | ✅ |
| Arm monitoring: FGS type | ✅ `isForeground=true types=0x88` (microphone + location) |
| Armed state shows microphone OFF | ✅ |
| Microphone start **with the app in the background** (via the notification action) | ✅ AudioRecord active, `silenced:false`, source UNPROCESSED, 16 kHz mono |
| Notification reflects actual recording + reason | ✅ "Microphone RECORDING — Reason: Manual arrival monitoring" |
| Screen off / Doze | ✅ pressure + magnetometer (50 ms) and step listeners still registered after 60 s; recording continued |
| 3-minute hard timeout | ✅ recording 19:12:38 → 19:15:38 |
| Event persisted in Room | ✅ `ARRIVAL_NOT_VERIFIED` ("unlock melody may have played before the microphone started") |

## Automatic experiment on the device
| Test | Result |
|---|---|
| New Door-sensor screen renders on the Pixel 7a; Start is disabled until consent is ticked | ✅ (screenshot) |
| Running the experiment (microphone FGS, vibration cues, screen off, analysis) | ⏳ Not run: the user must start a recording on their own phone (an automated start was blocked) |

## Not yet tested (requires the user)

| Test | Why pending |
|---|---|
| Door-sensor feasibility experiment at the real entrance (5 cycles) | Needs a person at the door |
| Barometer/magnetometer false activations per hour, detection latency on real traces | Depends on the experiment |
| Collect recording with the screen off / phone locked using the new foreground service (expect no silencing, no exact-zero gaps) | Build not installed yet; the user starts recordings |
| Armed monitoring episode with the screen off: confirm no "ANDROID SILENCED" log line | Needs a real crossing with the new build |
| Real Wi-Fi departure/arrival transitions and reconnection delay | Needs leaving/returning home |
| Real lock/unlock classification, alerts, macro-F1, false alarms/h | No real recordings or trained model yet |
| Battery drain (armed vs. always-on listening) | Not measured |
