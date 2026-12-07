# CLAUDE.md — working notes for this repository

## Ground rules (from the project owner)
- Work on `feature/android-app`. Keep `version-0-1` and `main` unchanged.
- **Never commit or push without explicit approval.** Never modify or delete `docs/MobileComputing_Proposal.pdf`.
- Never fabricate data or results. Mark smoke or synthetic outputs clearly. The app must show MODEL NOT AVAILABLE
  rather than fake predictions, and say "lock sound detected", never "door locked".
- Keep `IMPLEMENTATION_STATUS.md` current.

## Environment (Windows 11)
- JDK 21: `C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot` (user `JAVA_HOME`). Java 11 is still first
  on PATH, so always set `JAVA_HOME` in the shell before running `gradlew`.
- Android SDK: `%LOCALAPPDATA%\Android\Sdk` (`android/local.properties`, git-ignored).
- Pinned toolchain: Gradle 8.13, AGP 8.12.3, Kotlin 2.0.21, KSP 2.0.21-1.0.28, compileSdk 36, minSdk 34. Do not
  upgrade to AGP 9 or Gradle 9.
- LiteRT `com.google.ai.edge.litert:litert:1.4.0` (16 KB-aligned). TFLite 2.16.1 triggered an Android 17 warning.
- Python: `ml/.venv` (Python 3.12; TF 2.20). Run modules from `ml/`: `.venv/Scripts/python -m src.<...>`.
- Phone: Pixel 7a, serial `34071JEHN14042`, Android 17. Git Bash needs `MSYS_NO_PATHCONV=1` for `/sdcard` paths.
- If `gradlew clean` fails with a locked file, run `gradlew --stop` first.

## Commands
```bash
cd android && ./gradlew testDebugUnitTest assembleDebug assembleRelease
ANDROID_SERIAL=34071JEHN14042 ./gradlew connectedDebugAndroidTest   # gradle.properties keeps the app installed afterwards
cd ml && .venv/Scripts/python -m pytest -q tests
```

## Device data safety
- **Never uninstall the app on the user's phone** (`adb uninstall`, `pm clear`, or connected tests without
  `android.injected.androidTest.leaveApksInstalledAfterRun=true`): it deletes calibration sessions, dataset clips and
  settings. On 2026-12-05 a connected-test run wiped one session; it was recovered from the user's exported ZIP.
- Ask the user to **export** (ZIP) before any operation that could touch app data.
- Do not start microphone recordings on the user's phone through UI automation; the user starts experiments.

## Invariants
- The feature spec lives in `audio/AudioConfig.kt` and `ml/src/preprocessing/features.py`. Change both, then run
  `make_parity_vectors` and both test suites.
- Class order: `lock, not_lock` (binary since 2026-12-06: "does the window contain the locking melody?").
  `AudioConfig.CLASS_LABELS` / `ORIGINAL_LABELS` and `features.py` / `dataset/labels.py` must match (checked by
  `SoundClassesTest`). Original labels (door_open, door_close, other, unlock) are mapped at load time, never rewritten.
- Window grid (1 s every 0.5 s) and the lock-event rule live in `AudioEventProcessor`/`LockEventDetector` and
  `training/windows.py`/`evaluation/session.py`; after changing either side run `make_lock_event_vectors` and both suites.
- The apartment-door crossing detector (`CombinedCrossingDetector`, dip + level change) is frozen: do not change its
  thresholds or add Wi-Fi filtering unless an integration test shows a functional problem.
- Magnetometer is the only door sensor (since 2026-12-07): no barometer or accelerometer sampling. The step detector is
  OPTIONAL CONTEXT only (`StepContext`: Home/Debug/shadow/History display, calibration-report column); it must never reach
  the detector, state machine, microphone, E0 or the lock rule, and monitoring must work without it (`SensorArchitectureTest`). The Door sensor calibration fits only the dip detector's dip/direction thresholds and
  applies them only on Apply; the level-change thresholds (3/3/11/0.5 µT) are fixed. New recordings offer Hand/Pocket
  only; old metadata (e.g. "bag") is never rewritten.
- Evaluation models live in `android/app/experiment-assets/` (git-ignored; contains the user's audio windows) and
  are used only by the Experiments screen. Installing a monitoring model needs `export_android.py --approve-production`
  and the user's approval.
- `EventStateMachine` is pure Kotlin and fully unit-tested; extend the tests whenever transitions change.
- The lock decision rule (p(lock) ≥ T in K windows) comes ONLY from the model metadata via `LockEventDetector`. Never add
  a second confidence threshold in `EventStateMachine` (the old 0.6 `minConfidence` was removed on 2026-12-07).
- Microphone with the screen off: every capture runs inside a `microphone` foreground service started from a visible
  tap. Collect uses `CollectRecordingService` (per recording); monitoring uses `MonitoringService`, armed with the mic
  off, and opens `AudioRecord` only from `startMic` after a state-machine trigger. Never record in a screen
  coroutine, never start a mic FGS from the background, and keep `MicrophoneArchitectureTest` passing. Android
  silencing (`isClientSilenced` / exact-zero runs) must block Collect saves and turn a monitoring "not detected" into
  "Verification unavailable".
- The test-only model fixture lives in `src/androidTest/assets`; never copy it to `src/main/assets`.
- Debug builds use the application id `com.heardelock.debug` (label "HearDeLock DEBUG"), so instrumented tests and
  benchmarks install ALONGSIDE the production app `com.heardelock`. They never replace it or touch its data. Check
  with `aapt2 dump badging` before installing anything. `android/app/benchmark-assets/` (git-ignored,
  debug-only; `ml/src/export/export_benchmark.py`) overrides the Experiments assets for the on-device benchmark.
- Experiments tab assets = E0 (`export_experiment_final.py`): the full final evaluation plus the measured Pixel benchmark
  (a 200-window latency subset, never shown as accuracy). Re-export them whenever the monitoring model changes.
- Monitoring model: E0 INT8 (`final_combined_20261207/E0`), exported with `export_android.py --approve-production`
  after the user's approval on 2026-12-07.
- `export_android.py` refuses synthetic runs; keep it that way.
