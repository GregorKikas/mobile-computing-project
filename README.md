# HearDeLock

**Sound-based door-lock reminder via context-triggered smartphone sensing.** This is the Mobile Computing project
by Gregor Ludvig Kikas and Andrii Olkhovych; the original proposal is [docs/MobileComputing_Proposal.pdf](docs/MobileComputing_Proposal.pdf).

The app does not record continuously. Instead:
1. Cheap sensors detect a likely door event. The barometer is primary, the magnetometer is the fallback, and home
   Wi-Fi provides departure/arrival context.
2. Only then does the app switch on the microphone.
3. An on-device int8 CNN classifies `lock / door_open / door_close / other`. Unlock melodies and keypad tones are
   negatives (`other`); only the lock sound decides an event.
4. When you leave, the app logs **LOCK SOUND DETECTED** or alerts **DOOR CLOSED — NO LOCK SOUND DETECTED**.

> Hearing the locking melody does **not** prove that the bolt engaged. The app never claims the door is
> physically locked.

## Repository layout

```
docs/                      original proposal (unchanged)
android/                   Android Studio project (Kotlin, Compose, Material 3, Room, LiteRT)
  app/src/main/java/com/heardelock/
    audio/    AudioRecorder, AudioBuffer, OnsetGate, LogMelProcessor, AudioEventProcessor, WavIO, ClipRecorder
    ml/       SoundClassifier (LiteRT int8/fp32, MODEL NOT AVAILABLE when absent)
    sensors/  Barometer/Magnetic detectors, feasibility experiment, trace format, analyser, A–D replay evaluator
    context/  WifiMonitor (connected network only, no scans)
    events/   EventStateMachine (departure/arrival logic, pure Kotlin)
    service/  MonitoringService (microphone|location FGS), MonitoringEngine, status store
    data/     Room event history, settings, dataset repository (WAV + metadata + ZIP export)
    ui/       Home, Door sensor, Collect, History, Debug, Settings
  app/src/test/            JVM unit tests (state machine, detectors, parity, WAV)
  app/src/androidTest/     on-device LiteRT inference test (test-only fixture model)
ml/                        Python 3.12 pipeline: validation, training, evaluation, int8 quantisation, export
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

## Documentation

| File | Content |
|---|---|
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | What is done, partial, or unverified |
| [DEMO_GUIDE.md](DEMO_GUIDE.md) | Step-by-step demonstration |
| [TEST_RESULTS.md](TEST_RESULTS.md) | Unit, instrumented and physical-device test results |
| [SENSOR_EVALUATION.md](SENSOR_EVALUATION.md) | Barometer/magnetometer feasibility method, criteria, results |
| [DATA_COLLECTION_GUIDE.md](DATA_COLLECTION_GUIDE.md) | How to record and export the audio dataset |
| [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md) | Feature spec, CNN, training, quantisation, Android contract |
| [MODEL_EVALUATION.md](MODEL_EVALUATION.md) | Model metrics (genuine measurements only) |
| [BUILD_PLAN.md](BUILD_PLAN.md) | Delivery plan and milestones |
| [CLAUDE.md](CLAUDE.md) | Working notes for AI-assisted development |

## Permissions and why

| Permission | Why |
|---|---|
| `RECORD_AUDIO` | Triggered listening and data collection |
| `FOREGROUND_SERVICE` (+ `_MICROPHONE`, `_LOCATION`) | Android 14+ typed foreground service; started only from a visible user action |
| `POST_NOTIFICATIONS` | Monitoring notification and alerts |
| `ACCESS_FINE_LOCATION` / `ACCESS_COARSE_LOCATION` | Android hides the connected Wi-Fi name without location permission |
| `ACCESS_WIFI_STATE`, `ACCESS_NETWORK_STATE` | Connected-network state (no scanning) |
| `ACTIVITY_RECOGNITION` | Optional step detector |
| `WAKE_LOCK` | Keeps sensor delivery alive with the screen off while armed |
