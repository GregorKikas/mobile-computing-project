# HearDeLock

**Sound-based door-lock reminder via context-triggered smartphone sensing.** This is the Mobile Computing project
by Gregor Ludvig Kikas and Andrii Olkhovych; the original proposal is [docs/MobileComputing_Proposal.pdf](docs/MobileComputing_Proposal.pdf).

The app does not record continuously. Instead:
1. The magnetometer (20 Hz) detects an apartment-door crossing and its direction (IN/OUT): the **combined magnetic
   doorway-crossing detector**, made of a dip detector and a level-change detector. It is the only door sensor (no
   barometer or accelerometer since 2026-12-07). The optional step detector adds walking context to the Home, Debug (DEBUG build only),
   shadow-log and History views only; it never triggers, suppresses or changes a detection.
   - It is the default on a fresh installation and the only door-sensor option.
   - The dip detector's dip and direction thresholds are calibrated per door on the Door sensor tab (applied only
     when you press Apply); the level-change thresholds are fixed (3 / 3 / 11 / 0.5 µT) and not calibrated.
   - The barometer and the older magnetometer mode were evaluated and rejected (SENSOR_EVALUATION.md) and removed
     from the app.
   - Home Wi-Fi provides home-presence context for departure and arrival handling, never a filter.
2. Only then does the app switch on the microphone, for at most 3 minutes, with a visible foreground service.
3. Every 1 s audio window, every 0.5 s, goes through log-mel features and an on-device LiteRT model that answers one
   question: **lock melody or not** (`lock` / `not_lock`). Door sounds, keypad tones and unlock melodies are all
   `not_lock`.
4. A lock event ends the recording: **Lock sound detected**. The event rule comes from the model's metadata
   (p(lock) ≥ 0.50 in 1 window for E0); there is no second threshold. Otherwise, at the 3-minute timeout, the app
   reports **Lock sound not detected within the observation period** (departure, high-priority alert) or **Arrival —
   no lock sound heard**. With no model, no microphone, or a microphone silenced by Android, it reports
   **Verification unavailable**.

**Deployed model: E0.**
- **What it is:** a four-block CNN, full-integer INT8, 108,944 bytes (`android/app/src/main/assets/models/`).
- **Training data:** Door 1 / Pixel 7a and Door 2 / iPhone recordings. Epoch count and threshold were chosen by
  leave-one-session-out on development data and frozen before the final test.
- **Final test** (new Door 1 / Pixel sessions): 11/11 lock recordings detected; window precision 0.783, recall
  1.000; confusion matrix [[18, 0], [5, 4250]]; 3 false lock events in 33.5 min of negative audio; median delay
  0.53 s.
- **Pixel 7a latency:** INT8 1.76 ms inference (FP32 3.04 ms), 6.25 ms including log-mel preprocessing.
- **Limitations:** Door 2 lock detection is not independently validated, and the false-alarm rate is far above the
  proposal's goal of ≤ 1 per day (MODEL_EVALUATION.md).

**Magnetometer thresholds:**
- **Level-change detector:** fixed at dip 3, step 3, rebound 11, margin 0.5 µT, the same on every phone.
- **Dip detector:** calibrated on the developer's Pixel at Door 1 (8.5 µT / +1.29 µT). On a fresh installation it
  starts at the code defaults (8.0 µT / +1.8 µT) and Home shows "not calibrated". Calibrate it on the Door sensor
  tab.
- **Other doors:** both detectors are tested only at Door 1 with a Pixel 7a (SENSOR_EVALUATION.md).

> Hearing the locking melody does **not** prove that the bolt engaged. The app never claims the door is
> physically locked.

## Repository layout

```
docs/                      original proposal (unchanged)
android/                   Android Studio project (Kotlin, Compose, Material 3, Room, LiteRT)
  app/src/main/java/com/heardelock/
    audio/    AudioRecorder, LogMelProcessor, AudioEventProcessor (0.5 s window grid), LockEventDetector,
              LockMelodyLocator, AudioViz, ClipRecorder (1–180 s), WavIO
    ml/       SoundClassifier (LiteRT int8/fp32, decision rule from metadata, MODEL NOT AVAILABLE when absent)
    sensors/  CombinedCrossingDetector (production), dip / level-change detectors, magnetometer calibration experiment
    experiment/ evaluation-result parsing, session replay, on-device FP32/INT8 benchmark
    shadow/   shadow-mode logging (comparisons only)
    context/  WifiMonitor (connected network only, no scans)
    events/   EventStateMachine (departure/arrival logic, pure Kotlin)
    service/  MonitoringService (microphone|location FGS), MonitoringEngine, status store
    data/     Room event history, settings, dataset repository (WAV + metadata + ZIP export)
    ui/       design system (Theme, Components, Charts, Icons) + Home, Door sensor, Collect, Experiments, History (bottom bar), Settings (top-bar icon); Debug only in the DEBUG build (AppTabs)
  app/src/test/            JVM unit tests (state machine, detectors, lock events, parity, dataset, experiment data)
  app/src/androidTest/     on-device LiteRT inference test (test-only fixture) and FP32/INT8 benchmark
  app/src/main/assets/models/  the monitoring model (E0 INT8) + metadata (export_android.py --approve-production)
  app/experiment-assets/   GIT-IGNORED: E0 FP32/INT8 + full final evaluation + Pixel benchmark + benchmark windows
                           for the Experiments tab (export_experiment_final.py)
ml/                        Python 3.12 pipeline: labels/annotation, validation, training with grouped CV,
                           session evaluation, INT8 quantisation, export
*.md                       documentation (see below)
```

## Build and install

Requirements: **JDK 21** (Temurin, `JAVA_HOME` set), Android SDK platform 36, Gradle 8.13 (wrapper),
AGP 8.12.3 and Kotlin 2.0.21.

```powershell
cd android
.\gradlew.bat assembleDebug          # app\build\outputs\apk\debug\app-debug.apk
.\gradlew.bat assembleRelease        # app\build\outputs\apk\release\app-release.apk (debug-signed, installable)
.\gradlew.bat testDebugUnitTest      # JVM unit tests
.\gradlew.bat installDebug           # install on the connected phone (USB debugging on)
.\gradlew.bat connectedDebugAndroidTest   # on-device inference test
```

In Android Studio, open the **`android/`** folder and set *Settings → Build Tools → Gradle → Gradle JDK* to the
Temurin 21 installation.

To install without Gradle:
`adb install -r android\app\build\outputs\apk\release\app-release.apk`

ML pipeline: see [ml/README.md](ml/README.md).

## University requirements: where to see them

| Requirement | In the app | Evidence |
|---|---|---|
| 1. Data sensing and collection | **Home** (monitoring: magnetometer crossing → microphone), **Collect** (lock / not_lock recordings, 1–180 s, screen-off capable, melody annotation, ZIP export), History; Door sensor tab = sensor feasibility / calibration experiment | DATA_COLLECTION_GUIDE.md, SENSOR_EVALUATION.md |
| 2. ML data processing | log-mel on the 0.5 s grid, E0 INT8 LiteRT inference, lock-event rule from the model metadata; **Experiments → B / C** | MODEL_DEVELOPMENT.md |
| 3. Model optimisation | Post-training quantisation: FP32 baseline vs full-integer INT8 (−72 % size) | MODEL_EVALUATION.md |
| 4. Visualisation | **Experiments**: A magnetic field + crossings (live), B waveform + spectrogram, C p(lock) timeline + events, D confusion matrix + metrics (full final test), E FP32 vs INT8, F Pixel 7a benchmark | — |
| 5. Accuracy and latency before/after | **E**: FP32 = INT8 accuracy on the full final test; **F**: Pixel 7a latency, 3.04 → 1.76 ms inference, 7.60 → 6.25 ms total | MODEL_EVALUATION.md |

## Documentation

| File | Content |
|---|---|
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | What is done, partial, or unverified |
| [DEMO_GUIDE.md](DEMO_GUIDE.md) | Step-by-step demonstration |
| [TEST_RESULTS.md](TEST_RESULTS.md) | Unit, instrumented and physical-device test results |
| [SENSOR_EVALUATION.md](SENSOR_EVALUATION.md) | Barometer/magnetometer feasibility method, criteria, results |
| [DATA_COLLECTION_GUIDE.md](DATA_COLLECTION_GUIDE.md) | How to record and export the audio dataset |
| [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md) | Feature spec, binary labels, windows, model selection, INT8, Android contract |
| [MODEL_EVALUATION.md](MODEL_EVALUATION.md) | Measured results: CV, held-out, sessions, long audio, FP32 vs INT8, Pixel 7a latency, limitations |
| [BUILD_PLAN.md](BUILD_PLAN.md) | Delivery plan and milestones |
| [CLAUDE.md](CLAUDE.md) | Working notes for AI-assisted development |

## Permissions and why

| Permission | Why |
|---|---|
| `RECORD_AUDIO` | Triggered listening and data collection |
| `FOREGROUND_SERVICE` (+ `_MICROPHONE`, `_LOCATION`) | Android 14+ typed foreground services, started only from a visible user action: armed monitoring (microphone off until a crossing) and each Collect recording (so capture is not silenced with the screen off or the phone locked; see IMPLEMENTATION_STATUS.md "Microphone capture architecture") |
| `POST_NOTIFICATIONS` | Monitoring notification and alerts |
| `ACCESS_FINE_LOCATION` / `ACCESS_COARSE_LOCATION` | Android hides the connected Wi-Fi name without location permission |
| `ACCESS_WIFI_STATE`, `ACCESS_NETWORK_STATE` | Connected-network state (no scanning) |
| `WAKE_LOCK` | Keeps magnetometer delivery alive with the screen off while armed, and a Collect recording running until Stop |
| `VIBRATE` | Vibration cues of the pocket-based door-sensor calibration experiment |
| `ACTIVITY_RECOGNITION` | Optional: step detector for walking context only (not used for lock detection; monitoring works without it) |
