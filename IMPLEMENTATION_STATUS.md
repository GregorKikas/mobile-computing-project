# Implementation status

Last updated: 2026-12-07 · branch `feature/android-app` · magnetometer-only door sensor (combined crossing detector), optional step context, E0 INT8 monitoring model, Debug tab only in the DEBUG build and the UI redesign. Latest release build installed on the Pixel 7a 2026-12-07 20:03:32; live monitoring test by the user afterwards worked (user-reported).

Legend:
- ✅ done and verified
- 🟡 implemented, not yet verified physically / partially done
- ⏳ blocked on user action (recording / door experiment)
- ❌ not done

## Android app

| Feature | Status | Evidence / note |
|---|---|---|
| Project builds (JDK 21, AGP 8.12.3, Gradle 8.13, Kotlin 2.0.21, compileSdk 36, minSdk 34) | ✅ | `assembleDebug` and `assembleRelease` succeed |
| Installs and launches on the Pixel 7a (Android 17) | ✅ | screenshots; no crash in logcat |
| 16 KB page-size compatibility | ✅ | LiteRT 1.4.0 + graphics-path 1.0.1; Android 17 warning gone |
| Runtime permission flow | ✅ | location, microphone, notifications and activity dialogs shown and granted on the phone |
| Start/Stop monitoring, `microphone\|location` FGS | ✅ | `dumpsys`: `isForeground=true types=0x88` |
| Armed ≠ recording ≠ classifier shown separately (UI and notification) | ✅ | Home showed ARMED / mic off; the notification switched to "Microphone RECORDING — Reason: …" |
| Microphone started **from the background** by the armed FGS | ✅ | `dumpsys audio`: `pack:com.heardelock … silenced:false` after a notification action with the app in the background |
| Screen-off operation (Doze) | ✅ | sensors stayed registered at 50 ms; recording continued; 3-min timeout fired on time |
| **Microphone with the phone locked / screen off** (see "Microphone capture architecture" below): Collect records inside `CollectRecordingService` (microphone FGS started from the visible Record tap, before the countdown); monitoring keeps capturing only from its armed `MonitoringService`; Android silencing is detected (`isClientSilenced` callback + exact-zero scan) and reported | ✅ code + tests · ✅ installed on the Pixel 7a 2026-12-06 23:16:48 (update; data verified) · 🟡 screen-off recording not yet tested physically (user) | `MicrophoneArchitectureTest` 4, `CollectControllerTest` 7, `CaptureIntegrityTest` 5, `EventStateMachineTest` +6. Incident 2026-12-06 22:22–22:37: 10 of 14 Collect recordings contain 2.8–177 s of Android-inserted exact zeros (screen off, no FGS); the zero-run rule flags exactly those 10 and none of the 4 screen-on recordings |
| 3-minute hard microphone timeout | ✅ | rec 19:12:38 → stop 19:15:38 (physical test) |
| Event history persisted (Room) | ✅ | `ARRIVAL_NOT_VERIFIED` row read back from the phone's DB |
| Home, Door sensor, Collect, **Experiments**, History, Settings screens (+ Debug in the DEBUG build only since 2026-12-07) | 🟡 | All compile; Home, Collect and Experiments verified on the phone (Experiments shows the real evaluation and the Pixel benchmark) |
| **Automatic door-sensor experiment** (no markers; vibration-cued timed stages; ExperimentService microphone FGS + wake lock; pressure, magnetometer, accelerometer, steps, Wi-Fi + calibration audio in private storage) | ✅ | Run twice at the real door by the user (sessions 21:11 and 22:27), exported with audio and analysed on the phone and offline |
| Audio↔sensor synchronisation (AudioRecord.getTimestamp BOOTTIME, least-squares fit, fallback flagged) | ✅/🟡 | Fit unit-tested; on-device sync quality is shown in the report |
| Acoustic reference detector (energy, flux, tonality, duration, timing; confidences; UNKNOWN; cue masking) | ✅/🟡 | Synthetic experiment: 5/5 open, close and lock recovered within 60 ms; real-door accuracy unknown |
| Automatic analysis: per-cycle table, A–E comparison (default and fitted thresholds), recall, false/h, latency, variability, direction accuracy, uncertain cycles, recommendation + Apply | ✅ | `AutoFeasibilityTest` (6 tests); `RealSessionReplayTest` reproduces the on-phone reports of both real sessions |
| Privacy: consent, recording banner + notification, delete audio/session, export with or without audio, git-ignored pull folder, separate from the CNN dataset | ✅ | |
| Magnetometer + motion gate in live monitoring (configuration D) | 🟡 | Implemented; enabled only if recommended |
| **Production crossing detector = dip detector ∪ level-change detector** (`CombinedCrossingDetector`, strategy MAGNETIC_FRAME, thresholds frozen: dip 8.5 µT / +1.29 µT and 3 / 3 / 11 / 0.5 µT; no Wi-Fi filtering) | ✅ accepted 2026-12-06 | Raw Sensor Logger replay through the production class at 20 Hz: 18/18 crossings, all directions correct, no duplicates (pocket 12/12, hand 6/6); shadow tests 40/44. **False triggers during ordinary daily activity not fully established** |
| **Inward crossing starts the microphone and listens for the lock sound** (no Wi-Fi or manual step needed; unlock sound not required; uncertain direction → departure, never IN) | ✅/🟡 | `DoorTriggerPipelineTest` (detector → mapper → state machine, OUT/IN/UNCERTAIN, no Wi-Fi input) + `EventStateMachineTest`; real sessions: mic on 6.1–6.7 s before the auto-lock on all 5 inward crossings (replay). Not yet tested live |
| Narrowband tone detector for pocket audio (`ToneDetector`: lock melody, keypad) | ✅ | Real audio: all 6 lock melodies found (2.6 + 3.5 kHz signature); keypad only on arrivals |
| Real feasibility experiment 1 (pocket, 5 cycles) | ✅ analysed | Barometer rejected; magnetometer door-frame crossing recommended (SENSOR_EVALUATION.md §5) |
| **Shadow mode (opt-in, experimental)**: F runs next to the production trigger and only logs: existing vs shadow vs hypothetical combined activations, candidates with direction, dip, rebound, step, score and whether the existing detector fired; ordinary-activity periods; lock-melody references only from audio the production microphone captured (in memory; 2.6 + 3.5 kHz signature); local CSV log, report and ZIP export; orange banner, notification text and a Stop action; shadow-only thresholds (default 3 / 3 / 11 / 0.5 µT) | 🟡 **uncommitted**, installed on the Pixel 7a (off by default) | `ShadowModeTest` (10) + opt-in `ShadowReplayTest` / `ShadowLogReportTest`; production outputs identical with and without shadow. **One-hour shadow test done (2026-12-06):** 20 noted crossings, E 10/20 (0/10 OUT), F 13/20 (8/10 OUT, 0 false in 0.73 h ordinary), E ∪ F 18/20, 2 false (E's) (SENSOR_EVALUATION.md §9). Report/logging fixes after the test (stricter lock-melody rule, discarded dips, partial audio, note attribution, tone-group diagnostics) are built but **not yet installed** (phone not connected). **Second shadow test (2026-12-06 12:51, two trips out of the building):** 24 home-door crossings (12 OUT / 12 IN after reconciling the notes); E 0/12 OUT, 12/12 IN; F 10/12 OUT; E ∪ F 22/24; 0 false at home (≈ 6.5 min only); 7 building-door activations; Wi-Fi came back 13–21 s after the IN crossing (SENSOR_EVALUATION.md §10). Known shadow-logging bug: the last microphone window is not analysed when monitoring stops (not fixed). **Long everyday shadow run pending** ⏳ |
| Level-change detector F (`MagneticStepCrossingDetector`) | ✅ part of production | Frozen parameters `CombinedCrossingDetector.FROZEN_STEP_PARAMS` |
| Real feasibility experiment 2 (pocket, protocol v3, 6 cycles) | ✅ analysed | Barometer rejected again; door-frame crossing misses weak outward dips → **NOT RELIABLE** for departures with a dip-only rule; the level step is the next candidate feature (SENSOR_EVALUATION.md §5) |
| Session import (ZIP) and analysis options (exclude interior, alternating) | ✅ | Used on the phone: session 1 restored and applied before experiment 2 |
| Legacy manual-marker traces / magnetometer segment calibration | — | Still readable; removed from the UI |
| Barometer rule-based detector (onset → mic, confirm, closing, closed, hysteresis) | ❌ removed 2026-12-07 | Rejected in both feasibility experiments (SENSOR_EVALUATION.md §2/§5, results kept); code, sampling and UI removed from the app (recoverable from git ≤ 2b0e401) |
| Home Wi-Fi context (no scans, UNKNOWN_SSID handling, RSSI, timestamps) | 🟡 | Implemented; departure/arrival via real Wi-Fi changes not tested |
| Step detector (optional CONTEXT only) | ✅ restored 2026-12-07 (built 18:24; first installed with the 18:33 release build at 18:41:47) | Removed in the morning cleanup, restored at the user's request as context only. `StepContext` (pure, `StepContextTest` 3): registered only while monitoring is armed (and during the calibration experiment), only with `ACTIVITY_RECOGNITION`; shown as "Motion (context only)" on Home, "Walking (context only)" in Debug, the shadow log's activity column, `walking_context` in event context JSON and a "Steps (context)" column in the calibration report. Never a trigger, gate, direction or E0/lock input: `SensorArchitectureTest.stepContextNeverReachesTheProductionChain`, `ShadowModeTest.stepsOnlyChangeTheActivityContext`, `AutoFeasibilityTest.stepContextHasNoEffectOnTheCalibration`; real-session replay identical apart from the Steps column. Missing sensor / denied permission → "no step context", monitoring unchanged |
| ~~Four sound classes~~ → **binary `lock` / `not_lock`** (2026-12-06): non-destructive mapping lock→lock, door_open/door_close/other/unlock→not_lock; negative subtypes are metadata only; models with another class order refused in the app and both exports | ✅ | `SoundClassesTest` (Kotlin ↔ Python classes, mapping, window grid), `DatasetModelTest`, pytest binary-mapping tests |
| **Final combined training (Door 1 Pixel + Door 2 iPhone), E0 vs E3** (2026-12-07; `src/dataset/import_iphone.py`, `src/experiments/final_combined.py`) | ✅ trained, evaluated, exported (FP32/INT8, git-ignored) · NOT installed | 164 eligible recordings (Pixel 131, iPhone 33); final test on new sessions.

E0: 11/11 lock, 3 false events in 33.5 min. E3: 11/11, 10 false events (7 in one hand recording with tones at 2.0–2.4 kHz). bin2 (context): 8/11, 0 false events.

E3 is not better on independent data. Door 2 lock detection is not validated (one iPhone session, used for training).

10 iPhone "in hand/in pocket" files have unidentified content and are skipped. MODEL_EVALUATION.md |
| **Controlled LOSO experiments E0–E7** (2026-12-07; `ml/src/experiments/loso.py`, results `ml/models/exp_loso_20261207/`) | ✅ run · EXPERIMENTAL, nothing selected | Leave-one-session-out on Door 1 (5 sessions; occ4 flagged design-informed).

Real-background mixing at melody-to-background ratios 5/10/15/20 dB (E3): pocket 13/14 (baseline 8/14), window recall 0.853 vs 0.647, macro-F1 0.938 vs 0.891, but 3 real false events vs 0.

Gain ±12/±20 dB: no pocket gain, but robust to +20 dB input. Per-window normalisation: no gain. Per-band: keypad false events.

All differences come from the design-informed session; a NEW session must decide.

New guard: `train.py` refuses a test set from `evaluation_history.json`. New options in `prepare.py` / `model.py` keep bin1/bin2 defaults |
| **Investigation 2026-12-07** (no training or tuning): bin2 pocket misses, keypad / unlock audit, Door 2 | ✅ analysed | Pocket misses: complete melody present, but weak (lower melody-to-background ratio) over louder backgrounds; the model is level-sensitive (±6 dB gain augmentation); development has only 5 quiet pocket lock clips (4 windows).

Keypad audit: 12 recordings with keypad beeps, 11 with the unlock melody (included in keypad recordings; no standalone recordings needed).

Occasion 23:22–23:54 marked USED (`ml/dataset/raw/evaluation_history.json`).

Door 2 (iPhone recordings): the production detector fires 0 times (no frame dips in iOS's calibrated field); the lock melody has the same figure, 0.3–1 % lower; frozen bin2 detects 0/10 Door 2 locks with 0 false. That is cross-door AND cross-device; it needs Pixel recordings via Collect. MODEL_EVALUATION.md and SENSOR_EVALUATION.md §14 |
| **Run `bin2`** (2026-12-07; test = whole occasion 23:22–23:54, never used for selection, threshold or calibration) | ✅ trained and evaluated · EXPERIMENTAL only | CV: linear 0.827, small CNN 0.948, **four-block CNN 1.000** (selected, 17 epochs); rule p(lock) ≥ 0.80, K = 1.

Held-out, FP32 = INT8: precision 1.000, recall 0.591, macro-F1 0.869, CM [[13, 9], [0, 1150]]; sessions 11/15 (pocket 5/9), 0/21 false.

Versus `bin1` on the same inputs: `bin1` has 25 false-positive windows (0.359 precision) and 9 false events; `bin2` has 0. Long audio: `bin2` 9/12 vs `bin1` 11/12, both with 0 false events.

INT8 108,944 B (−72.3 %). Exported to the git-ignored experiment assets (previous `bin1` assets saved in `data/experiment_assets_bin1_snapshot_20261207_002728/`); no monitoring model; Pixel latency not measured (nothing installed) |
| **Dataset audit for the next run** (`heardelock_dataset_20261206_235403`, exported 23:54, 121 recordings: 85 earlier + 36 new from 23:22–23:54, recorded with the screen-off fix) | ✅ audited 2026-12-07 · not trained | All 121 WAVs valid (16 kHz mono 16-bit, no clipping); the 36 new recordings are continuous (only ~52 ms start-up zeros), pocket included. Sidecars (originals unchanged):
- `exclusions_20261206_235403.json`: 1 lock clip without a melody + the 10 Android-silenced 22:22–22:37 recordings.
- `exclusions_review_20261206_235403.json`: the 23:41:04 lock clip, whose interval ends 0.52 s after the last tone (pending review).
- `annotations_quality_20261206_235403.json`: exact-zero tails of 17 older pocket clips → ambiguous windows.

Eligible: 109 recordings (27 lock: 14 hand / 13 pocket; 82 not_lock), 859 s, 5 occasions; 32 lock / 1475 not_lock / 87 ambiguous windows; every eligible lock clip has an interval (13 of 15 new match the tone detector exactly). Still no unlock-melody negatives; 11.5 min of negative audio. `ml/dataset/raw/reports/dataset_20261206_235403/` (git-ignored) |
| **Real dataset** (`heardelock_dataset_20261206_200728`: 72 recordings → 11 verified lock + 59 not_lock after 2 exclusions; 3 occasions, 1 door, all 3 s) | ✅ validated · 🟡 small | MODEL_EVALUATION.md §1; tone audit: only 2 keypad and no unlock-melody negatives |
| Data collection: `lock` / `not_lock` + negative subtype, Start/Stop recording 1–180 s **in a microphone foreground service (screen off / locked allowed; notification Stop action; recordings Android silenced cannot be saved)**, review step (waveform, spectrogram, proposed melody interval to confirm/adjust), later annotation of existing lock clips (annotations.json, metadata never rewritten), counts/durations/subtype distribution, delete with confirmation, ZIP with annotations | 🟡 | Used by the user 2026-12-06 22:22–22:37 with the previous build: 10 of 14 recordings have artificial silence (kept unchanged on the phone, not excluded yet, user decision ⏳); FGS build installed 23:16:48; `DatasetModelTest` (rules, mapping, stats, JSON) |
| Audio pipeline: every 1 s window on the 0.5 s grid of the microphone episode → log-mel → LiteRT → `LockEventDetector` (p(lock) ≥ T in K windows, merged, 5 s refractory); no audio stored while monitoring | ✅ (logic) / 🟡 (live) | Window grid + event rule parity with Python (`LockEventDetectorTest`, 42 shared cases); `AudioPipelineTest`; not yet run live with a monitoring model (none installed) |
| LiteRT inference (int8 / fp32, 2 outputs) | ✅ | `ModelInferenceTest` on the Pixel 7a (2-output fixture); experiment models: on-device p(lock) = Python to 4 decimals |
| MODEL NOT AVAILABLE behaviour | ✅ | Shown on device; `classify()` returns null; nothing simulated (still the case for builds without a monitoring model) |
| **Redundant 0.6 confidence gate removed** (2026-12-07; `EventStateMachine`) | ✅ built and INSTALLED 2026-12-07 16:42:56 (backup `data/phone_backup_20261207_164236/`, 156 files verified and identical after the install; Home: E0 INT8 loaded, DISARMED) | The model metadata (`LockEventDetector`, E0: p ≥ 0.50, K = 1) alone defines the lock rule; every confirmed lock event is accepted.

E0 final-test result unchanged (INT8 11/11, 3 false events). `EventStateMachineTest` 30 (low-confidence test replaced by "every confirmed lock event is accepted"); JVM 111 + 5 opt-in; Python 32/32 |
| **Production UI/UX redesign** (2026-12-07 ~20:00) | ✅ built (release 19:58) · ✅ INSTALLED on the Pixel 7a 2026-12-07 20:03:32 (in-place, sha256 301aac48…; rollback APK of the pre-redesign 19:21 build pulled from the phone: `data/rollback_apk_pre_redesign/` (sha256 3a0c4d5c…, SHA256SUMS); backup `data/phone_backup_20261207_200243/`, 156 files verified, identical after the install and after verification; first install unchanged). Verified on the phone in dark and light mode: all six destinations, E0 loaded, calibrated 8.5/+1.29, fixed 3/3/11/0.5, historical report label, shadow fields editable, melody review (cancelled), Hand/Pocket toggle (restored to Pocket), Experiments A–F incl. a C classification, 39 history events with details, Settings intact; DISARMED, no service, mic unused since 17:02:13, only the magnetometer registered, no crash. Not exercised on the phone during this verification: a calibration run / Apply, a new recording. **Live monitoring test run by the user after this install: worked** (user-reported 2026-12-07; no log details recorded here) | Design system: `Theme.kt` (deep-teal light/dark schemes, status colours, typography, shapes), `Components.kt` (AppCard, SectionCard, ExpandableCard, StatusRow, StatusPill, InfoNote, MetricTile, PrimaryButton, SecondaryButton, ChoiceChips, ListRow, LineChart…), `Charts.kt`, `Icons.kt` (vector icons, no new dependency), `LiveCrossing.kt` (shared live magnetic view for Door sensor and Experiments A). Navigation: bottom bar Home, Door sensor, Collect, Experiments, History; Settings top-right; Debug only in the DEBUG build (top-bar icon). All screens rebuilt on the components; shadow logging moved to Door sensor → Advanced sensor testing ("Compare sensor settings"); everyday wording simplified (Experiments keep technical terms). New safety confirmations for Clear history and Reset calibration. No change to detection, thresholds, model, audio, monitoring, services or database. JVM 136 (+5 skipped), pytest 32 |
| **Debug tab only in the DEBUG build** (2026-12-07 19:21) | ✅ built (debug + release 19:21) · ✅ release INSTALLED 2026-12-07 19:22:46 (in-place, sha256 3a0c4d5c…; backup `data/phone_backup_20261207_192217/`, 156 files verified and identical after the install; first install unchanged; verified on the phone: tab row Home, Door sensor, Collect, Experiments, History, Settings, no Debug; all six open; E0 loaded; 8.5/+1.29 calibrated; DISARMED, no service, no crash) | `AppTabs.visible(BuildConfig.DEBUG)`: release (`com.heardelock`, DEBUG = false) shows Home, Door sensor, Collect, Experiments, History, Settings; DEBUG build (`com.heardelock.debug`) also shows Debug (before Settings). Selected tab saved by name (`AppTabs.restore`), Home's calibration prompt still opens position 1 = Door sensor in both. DebugScreen.kt kept (release is not minified, so its code is still packaged but unreachable). No other screen, monitoring, model or threshold change. `AppTabsTest` 4; JVM 135 (+5 skipped) in both debug and release unit-test variants |
| **UI text clean-up** (2026-12-07 19:07) | ✅ built (debug + release 19:06) · ✅ release INSTALLED 2026-12-07 19:10:26 (in-place, sha256 e232eba7…; backup `data/phone_backup_20261207_190932/`, 156 files verified and identical after the install; first install unchanged; verified on the phone: new texts, F bar graphs, calibrated 8.5/+1.29, E0 loaded, DISARMED, no service, no crash) | Removed: "not used for lock detection" (Settings, Physical activity), "(context only)" (Home, Motion), "not used for detection" (Door sensor, Step detector), the Door sensor intro texts and the text under Last applied, the red subset warning in Experiments F. F renamed "F. On-device model benchmark"; its Model size and Total rows replaced by FP32/INT8 bar graphs (Total = median). False-alarm note now "33.5 min of negative audio": `export_experiment_final.py` text changed and assets re-exported (only evaluation.json's two note strings differ; models and benchmark files byte-identical). No logic change. JVM 131 (+5 skipped), pytest 32 |
| **Pre-release checks: calibration values, wording, historical reports** (2026-12-07 18:33) | ✅ built (debug + release 18:33) · ✅ release INSTALLED 2026-12-07 18:41:47 (in-place `install -r`, sha256 1e66ef23…; backup `data/phone_backup_20261207_184037/`, 156 files, checksums phone = PC, all 156 identical after the install; first install unchanged; no DEBUG/test package installed or removed). Verified on the phone: Home E0 INT8 loaded (106 KiB), DISARMED, no service, mic off, dip detector calibrated 8.5 µT / +1.29 µT, level change fixed 3/3/11/0.5, Motion (context only); Settings same values, Hand/Pocket only, 142 clips; Door sensor magnetometer-only interface, "Last applied … session_20261205_211122"; Experiments D/E/F = E0, no bin1/bin2; only the magnetometer registered (Collect, 5 Hz); no crash | Dip-detector values: code defaults 8.0 µT / +1.80 µT (`MagneticFrameDetector.Params`); phone's saved settings (private prefs `frameDip`/`frameDir`/`frameCalibrated`, NOT readable over ADB: `run-as: package not debuggable`) displayed by the installed 17:30:36 build as "calibrated: dip ≥ 8.5 µT, direction step +1.29 µT" — these are what monitoring uses; source = the v3 analysis of session 20261205_211122 (interior stage excluded, alternating), reproduced offline today: fitted 8.5 µT / +1.29 µT, E 4/4, 0 false, recommended. Session 20261205_222713's recommendation 7.0 µT / +0.21 µT was NOT reliable (E 5/6, 3 false) and never applied (only stored in that session's summary.json). Level change fixed 3/3/11/0.5 µT. Wording: detector event texts now say "magnetic doorway crossing" (string literals and KDoc only; code identical apart from strings/comments); older stored texts reworded at display only (`Wording`); older saved calibration reports labelled HISTORICAL research data. Result card distinguishes calibratable dip values from the fixed level change; Apply disabled unless the existing criteria are met. Tests: JVM 131 (+5 opt-in skipped) incl. `WordingTest` 4; pytest 32 |
| **Magnetometer-only app: barometer, step detector and Bag removed; Door sensor tab focused on the combined detector** (2026-12-07; the step detector was later restored as optional context only, see the Step detector row) | ✅ built (debug + release 17:59) · **NOT installed** | Removed: barometer sampling (monitoring 20 Hz, Collect 5 Hz, calibration experiment), step-detector sampling, accelerometer sampling in the calibration experiment, `ACTIVITY_RECOGNITION`, barometer/step `uses-feature`, Barometer/Motion/Walking/Pressure rows and charts (Home, Debug, Door sensor), the barometer and |B|-deviation strategies, legacy settings (baro*, mag*, motion gate), research classes `BarometerDoorDetector`, `PressureFeatures`, `FeasibilityAnalyzer`, `ReplayEvaluator`; Bag chips (Collect, Settings). Door sensor tab: live |B|, current thresholds (dip detector calibrated/default, level-change FIXED), calibration experiment with E (dip), F (level change, fixed) and E+F (production) scores, per-cycle dip/step/rebound and ordinary-movement maxima; Apply writes only the fitted dip/direction thresholds and is disabled when nothing is recommended. Unchanged: detector classes, frozen thresholds, state machine, lock rule, audio pipeline, services, notifications, Wi-Fi, E0 (APK model sha256 2acaf27e…, 108,944 B). Stored prefs untouched (frameDip/frameDir/frameCalibrated read as before; a stored "bag" or legacy strategy maps to pocket / combined detector without rewriting). Verified: JVM 121 (+5 opt-in skipped) incl. `SensorArchitectureTest` 3, `PhonePositionTest` 2, rewritten `AutoFeasibilityTest`; pytest 32; real-session replay of 20261205_222713 gives the same dip fit as the phone's 2026-12-05 summary (7.0 µT / +0.21 µT, E 5/6, 3 false, not reliable) |
| **Production door-sensor strategy is the default; rejected strategies not selectable** (2026-12-07; `SensorStrategy.DEFAULT` / `SELECTABLE` / `forMonitoring`, Settings shows the dip and level-change thresholds) | ✅ built and INSTALLED 2026-12-07 17:30:36 (release APK built 17:22, sha256 1a2d51f402de5331…; in-place `adb install -r`; backup `data/phone_backup_20261207_173007/`, 156 files, checksums phone = PC, all 156 identical after the install; first-install time unchanged) | A fresh install and any stored legacy value (Barometer, Magnetometer deviation, Wi-Fi only) run MAGNETIC_FRAME; only that chip is offered. Verified on the phone after the install: Settings "Dip detector calibrated: dip ≥ 8.5 µT, direction step +1.29 µT", "Level-change detector fixed: dip 3, step 3, rebound 11, margin 0.5 µT", phone position and strategy as before; Home: E0 INT8 loaded (106 KiB), DISARMED, no foreground service, microphone off; Experiments D/E/F = E0, no bin1/bin2; 142 clips; no crash. Event logic unchanged (no source change since the 16:42:56 build besides settings). `SensorStrategyDefaultTest` 3. Known leftover: the Home hint "Run the door-sensor feasibility test first" still keys on the legacy barometer/magnetometer calibration (not the dip calibration) and is shown although the dip detector is calibrated |
| **E0 re-evaluated with the deployed 0.6 confidence gate** (2026-12-07; `src/evaluation/evaluate_gate.py`; replay `min_confidence` matches the phone) | ✅ | Final-test sessions, INT8 (installed): unchanged, 11/11 lock, 3 false lock events in 33.5 min, delay 0.53 s.

Lock events at confidence ≥ 0.996; false events at 0.836 / 0.648 / 0.602. FP32 would drop to 2 false events (one at 0.59).

Monitoring logic unchanged |
| **Experiments tab shows E0** (2026-12-07; `ml/src/export/export_experiment_final.py`) | ✅ built and installed | D = E0 full final test: CM [[18, 0], [5, 4250]], 11/11 lock, P 0.783 / R 1.000, 3 false lock events in 33.5 min, delay 0.53 s.

New section F = measured Pixel 7a benchmark from the packaged file, labelled as a 200-window latency subset (its confusion matrix is not shown).

A benchmark saved on the phone is shown only if it measured the same run, so the stale bin1 result is hidden.

`bin2` assets saved in `data/experiment_assets_bin2_snapshot_20261207_161709/`. Release APK 78 → 47 MB.

**Installed 2026-12-07 16:23:05** (in-place update; backup `data/phone_backup_20261207_162242/`, 156 files verified and identical after the install; first install unchanged). Verified on the phone: D shows the E0 full final test, F shows the Pixel benchmark labelled as a subset, no bin1/bin2 text; Home shows E0 INT8 loaded, DISARMED |
| **Monitoring model: E0 INT8** (final combined training; approved by the user 2026-12-07) | ✅ packaged and INSTALLED on the Pixel 7a 2026-12-07 15:37:25 (in-place update; backup `data/phone_backup_20261207_153655/`, 156 files verified; first-install time unchanged; all 156 files identical after the install; the app shows "Loaded: heardelock_cnn_final_combined_20261207_E0_int8 (INT8, 106 KiB)", DISARMED, microphone off) · ✅ Pixel benchmark 15:59: INT8 inference 1.76 ms median (FP32 3.04), total 6.25 ms; p(lock) equals Python to 5e-7 (debug build `com.heardelock.debug` alongside production) · first live monitoring session 15:44–15:51 by the user (History: 3 × Lock sound detected, 1 × Departure not verified; ground truth not yet reviewed) | `assets/models/heardelock.tflite` (108,944 B) + metadata (decision p ≥ 0.50, K = 1; limitations). Final test 11/11 lock, 3 false events in 33.5 min. JVM tests 108/108 (+5 opt-in), debug and release build. Next: on-device benchmark, live crossings |
| Event state machine (binary): lock event ends the episode; door close never stops the mic; results Lock sound detected / Lock sound not detected within the observation period / Arrival — no lock sound heard / Verification unavailable; late crossing confirmation restores the 3-min window | ✅ | `EventStateMachineTest` 30 (incl. Android silencing → *Verification unavailable*, never *not detected*) + `DoorTriggerPipelineTest` 4 |
| Alerts ("Lock sound not detected within the observation period", high priority) | 🟡 | Notification code done; not triggered physically (needs a monitoring model + a real door) |
| On-device benchmark: Debug 1000-run (monitoring model) and **Experiments → FP32 vs INT8** (identical held-out windows, warm-up 20, 300 runs, preprocessing / inference / total) | ✅ | Pixel 7a 2026-12-06 21:57: INT8 inference 1.77 ms vs FP32 3.09 ms median (MODEL_EVALUATION.md §5) |

## Microphone capture architecture (screen off / phone locked)

Android 9+ silences (zero-fills) microphone capture by an app that is not in the foreground and has no microphone
foreground service (FGS). Android 14+ also requires the microphone FGS to be **started while the app is visible**. A
background-started service cannot get microphone access. HearDeLock therefore uses two different patterns:

| | Collect recording | Armed monitoring |
|---|---|---|
| Service | `CollectRecordingService` (type `microphone`) | `MonitoringService` (type `microphone\|location`) |
| Started by | the visible **Record** tap, before the countdown | the visible **Start Monitoring** tap |
| Lifetime | one recording: until Stop (app or notification), cancel or 180 s; then it stops itself | hours: until **Stop monitoring** (app or notification); `START_NOT_STICKY`, no boot receiver, so never re-armed from the background |
| Microphone | on for the whole Start-to-Stop period (one `AudioRecord`, opened once) | **off while armed**; `AudioRecord` is opened inside the running service only when `EventStateMachine` asks for it (door crossing or manual arrival), and closed after the lock event or the 3-minute timeout. The service stays armed afterwards |
| Wake lock | partial, 180 s + 30 s | partial, 12 h (sensor delivery with the screen off; existing behaviour, unchanged) |
| Audio stored | yes (the user's recording, after review) | never |
| If Android silences the capture anyway | review shows "Android SILENCED the microphone for X s"; Save is disabled | logged ("ANDROID SILENCED THE MICROPHONE"), Home shows it, and the episode can only end as *Lock sound detected* (lock heard in real audio) or *Verification unavailable*, never as *not detected* |

Silencing is detected two ways:
- **Android's report:** `AudioRecord.registerAudioRecordingCallback` with `AudioRecordingConfiguration.isClientSilenced()`
  (`AudioRecorder`, `SilenceTracker`).
- **The audio itself:** a scan for runs of exact-zero samples of 100 ms or more (`DigitalSilence`). The microphone's
  ~52 ms of start-up zeros is allowed.

Physical verification evidence:
- **Monitoring:** earlier, `dumpsys audio` showed the armed service capturing with the app in the background,
  `silenced:false`.
- **Collect:** the screen-off fix must still be checked on the phone after installing the new build.

## Machine learning

| Item | Status | Note |
|---|---|---|
| Python 3.12 venv, pinned requirements | ✅ | TF 2.20.0, NumPy 2.2.6, scikit-learn 1.9.1 |
| Binary labels, annotations, exclusions (non-destructive) | ✅ | `dataset/labels.py`; pytest |
| Automatic melody proposals (`annotate_lock`, reviewed) | ✅ | 11/11 lock recordings; 3 door_close ambiguous regions |
| Window grid + labels (lock / not_lock / ambiguous, no padding, capped negatives) | ✅ | `training/windows.py`; pytest |
| Model selection: 3 candidates, recording-grouped 5-fold CV, epochs by CV, decision rule by session replay | ✅ | run `bin1`: selected 4-block CNN (CV macro-F1 1.000; linear 0.710, small CNN 0.944) |
| Held-out evaluation (window + complete session, by subtype/position) | ✅ | 3/3 lock, 0/7 false; tiny test set |
| Long-audio replay (evaluation only) | ✅ | 804 s feasibility audio: 11/12 melodies, 0 false events |
| FP32 vs INT8 (full-integer PTQ, identical inputs) | ✅ | −72.3 % size, no measurable accuracy loss, Pixel inference −42.6 % |
| Experiment export (Experiments screen only) | ✅ | `android/app/experiment-assets/` (git-ignored) |
| **Monitoring model installed** | ✅ E0 INT8 (approved by the user 2026-12-07) | Earlier models (`bin1`, `bin2`) were not approved (dataset too small). E0 comes from the final combined training; see "Monitoring model: E0 INT8" in the Android table. Without a model the app still shows MODEL NOT AVAILABLE |

## Incident (2026-12-05 21:49)
A connected-test run uninstalled the app at the end, which **deleted the on-phone calibration session, settings and
permissions**. All results were preserved in the user's exported ZIPs. Fix: `gradle.properties` now sets
`android.injected.androidTest.leaveApksInstalledAfterRun=true` (verified: the install time is unchanged after a test run),
CLAUDE.md has a device-data-safety section, and the app can import exported sessions.

## Required user actions (in order)

0. ~~Install the new build~~ done 2026-12-06 23:16:48. Backup first: `data/phone_backup_20261206_231555/`, 97 files and
   checksums. After install: first-install time unchanged, all 97 files identical, 85 recordings listed, monitoring
   DISARMED, MODEL NOT AVAILABLE. Next: the user's screen-off Collect test, then decide about the 10 Collect recordings from
   22:22–22:37 that contain artificial silence (keep, delete in the app, or exclude non-destructively via an exclusion
   file). Re-record them; pocket recordings may now be made with the screen off.
1. ~~**Collect tab**: more `lock` and `not_lock` recordings, then *Export*~~ done; used by the final combined training
   (2026-12-07).
2. ~~Claude re-runs annotation review, training, evaluation, INT8 and the Pixel benchmark~~ done (E0, 2026-12-07).
3. ~~Approve a monitoring model (`export_android.py --approve-production`)~~ done: E0 INT8 approved and installed
   2026-12-07.
4. Live departures/arrivals while monitoring: a live test run with the 20:03 build worked (user-reported, 2026-12-07).
   **Still open:** a long everyday run to measure the false-trigger rate of the doorway detector and of the lock-sound
   model (only ~0.8 h of marked ordinary activity and 33.5 min of negative audio so far).
