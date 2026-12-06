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
- Class order: `lock, door_open, door_close, other` (`unlock` removed 2026-12-06; unlock melodies and keypad tones are
  `other`). `AudioConfig.CLASS_LABELS` and `features.py CLASS_LABELS` must match (checked by `SoundClassesTest`).
  Legacy `unlock` clips are kept and never relabelled automatically.
- `EventStateMachine` is pure Kotlin and fully unit-tested; extend the tests whenever transitions change.
- The test-only model fixture lives in `src/androidTest/assets`; never copy it to `src/main/assets`.
- `export_android.py` refuses synthetic runs; keep it that way.
