# HearDeLock

**Sound-based door-lock reminder via context-triggered smartphone sensing.** This is the Mobile Computing project
by Gregor Ludvig Kikas and Andrii Olkhovych; the original proposal is [docs/MobileComputing_Proposal.pdf](docs/MobileComputing_Proposal.pdf).

The app does not record continuously. Instead:
1. The magnetometer detects an apartment-door crossing and its direction (IN/OUT). The production detector is the
   union of a dip detector and a level-change detector, both with frozen thresholds; the barometer remains
   available as an alternative strategy. Home Wi-Fi is context only, never a filter.
2. Only then does the app switch on the microphone, for at most 3 minutes, with a visible foreground service.
3. Every 1 s audio window, every 0.5 s, goes through log-mel features and an on-device LiteRT model that answers one
   question: **lock melody or not** (`lock` / `not_lock`). Door sounds, keypad tones and unlock melodies are all
   `not_lock`.
4. A lock event (p(lock) ≥ T in K consecutive windows) ends the recording: **Lock sound detected**. Otherwise, at the
   timeout, the app reports **Lock sound not detected within the observation period**. With no model or no
   microphone, it reports **Verification unavailable**.

The binary model is trained and evaluated (FP32 and INT8; MODEL_EVALUATION.md). It is packaged for the
**Experiments** screen only. Monitoring keeps showing **MODEL NOT AVAILABLE** until a model is approved for normal
use.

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
    sensors/  CombinedCrossingDetector (production), dip / level-change detectors, barometer, feasibility experiment
    experiment/ evaluation-result parsing, session replay, on-device FP32/INT8 benchmark
    shadow/   shadow-mode logging (comparisons only)
    context/  WifiMonitor (connected network only, no scans)
    events/   EventStateMachine (departure/arrival logic, pure Kotlin)
    service/  MonitoringService (microphone|location FGS), MonitoringEngine, status store
    data/     Room event history, settings, dataset repository (WAV + metadata + ZIP export)
    ui/       Home, Door sensor, Collect, Experiments, History, Debug, Settings
  app/src/test/            JVM unit tests (state machine, detectors, lock events, parity, dataset, experiment data)
  app/src/androidTest/     on-device LiteRT inference test (test-only fixture) and FP32/INT8 benchmark
  app/experiment-assets/   GIT-IGNORED: evaluation models + results + held-out test windows (export_experiment.py)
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
| 1. Data sensing and collection | Home (monitoring), Door sensor, **Collect** (lock / not_lock recordings, 1–180 s, melody annotation), History | DATA_COLLECTION_GUIDE.md |
| 2. ML data processing | log-mel on the 0.5 s grid, binary LiteRT inference, lock-event rule; **Experiments → B / C** | MODEL_DEVELOPMENT.md |
| 3. Model optimisation | FP32 baseline vs full-integer INT8 (reproducible `quantize.py`) | MODEL_EVALUATION.md §5 |
| 4. Visualisation | **Experiments**: A magnetic field + crossings (live), B waveform + spectrogram, C p(lock) timeline + events, D confusion matrix + metrics, E FP32 vs INT8 | — |
| 5. Accuracy and latency before/after | identical held-out inputs; Pixel 7a benchmark (Experiments → E) | MODEL_EVALUATION.md §3–5 |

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
| `ACTIVITY_RECOGNITION` | Optional step detector |
| `WAKE_LOCK` | Keeps sensor delivery alive with the screen off while armed, and a Collect recording running until Stop |
