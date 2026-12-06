# Implementation status

Last updated: 2026-12-05 · branch `feature/android-app` · the automatic feasibility experiment, door-frame trigger and inward-crossing lock monitoring are committed locally after `489eedc` (not pushed)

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
| 3-minute hard microphone timeout | ✅ | rec 19:12:38 → stop 19:15:38 (physical test) |
| Event history persisted (Room) | ✅ | `ARRIVAL_NOT_VERIFIED` row read back from the phone's DB |
| Home, Door sensor, Collect, History, Debug, Settings screens | 🟡 | All compile and Home was verified on device; the other screens were not driven on the phone (keyguard locked) |
| **Automatic door-sensor experiment** (no markers; vibration-cued timed stages; ExperimentService microphone FGS + wake lock; pressure, magnetometer, accelerometer, steps, Wi-Fi + calibration audio in private storage) | ✅ | Run twice at the real door by the user (sessions 21:11 and 22:27), exported with audio and analysed on the phone and offline |
| Audio↔sensor synchronisation (AudioRecord.getTimestamp BOOTTIME, least-squares fit, fallback flagged) | ✅/🟡 | Fit unit-tested; on-device sync quality is shown in the report |
| Acoustic reference detector (energy, flux, tonality, duration, timing; confidences; UNKNOWN; cue masking) | ✅/🟡 | Synthetic experiment: 5/5 open, close and lock recovered within 60 ms; real-door accuracy unknown |
| Automatic analysis: per-cycle table, A–E comparison (default and fitted thresholds), recall, false/h, latency, variability, direction accuracy, uncertain cycles, recommendation + Apply | ✅ | `AutoFeasibilityTest` (6 tests); `RealSessionReplayTest` reproduces the on-phone reports of both real sessions |
| Privacy: consent, recording banner + notification, delete audio/session, export with or without audio, git-ignored pull folder, separate from the CNN dataset | ✅ | |
| Magnetometer + motion gate in live monitoring (configuration D) | 🟡 | Implemented; enabled only if recommended |
| **Magnetometer door-frame crossing detector** (`MagneticFrameDetector`, configuration E, strategy MAGNETIC_FRAME; direction OUT / IN / UNCERTAIN with a ±1 µT dead band) | 🟡 | Session 1: 4/4, 0 false. **Session 2: 4/6 with the applied 8.5 µT (all 3 IN, only 1 of 3 OUT), 1 false; the app says NOT RELIABLE.** Inward crossings are reliable (5/5, 15.8–21.7 µT dips). Outward dips (4.8–10.4 µT) overlap ordinary walking (up to 9.5 µT). Not yet tested live. See SENSOR_EVALUATION.md §5 |
| **Inward crossing starts the microphone and listens for the lock sound** (no Wi-Fi or manual step needed; unlock sound not required; uncertain direction → departure, never IN) | ✅/🟡 | `DoorTriggerPipelineTest` (detector → mapper → state machine, OUT/IN/UNCERTAIN, no Wi-Fi input) + `EventStateMachineTest`; real sessions: mic on 6.1–6.7 s before the auto-lock on all 5 inward crossings (replay). Not yet tested live |
| Narrowband tone detector for pocket audio (`ToneDetector`: lock melody, keypad) | ✅ | Real audio: all 6 lock melodies found (2.6 + 3.5 kHz signature); keypad only on arrivals |
| Real feasibility experiment 1 (pocket, 5 cycles) | ✅ analysed | Barometer rejected; magnetometer door-frame crossing recommended (SENSOR_EVALUATION.md §5) |
| **Shadow mode (opt-in, experimental)**: F runs next to the production trigger and only logs: existing vs shadow vs hypothetical combined activations, candidates with direction, dip, rebound, step, score and whether the existing detector fired; ordinary-activity periods; lock-melody references only from audio the production microphone captured (in memory; 2.6 + 3.5 kHz signature); local CSV log, report and ZIP export; orange banner, notification text and a Stop action; shadow-only thresholds (default 3 / 3 / 11 / 0.5 µT) | 🟡 **uncommitted**, installed on the Pixel 7a (off by default) | `ShadowModeTest` (10) + opt-in `ShadowReplayTest` / `ShadowLogReportTest`; production outputs identical with and without shadow. **One-hour shadow test done (2026-12-06):** 20 noted crossings, E 10/20 (0/10 OUT), F 13/20 (8/10 OUT, 0 false in 0.73 h ordinary), E ∪ F 18/20, 2 false (E's) (SENSOR_EVALUATION.md §9). Report/logging fixes after the test (stricter lock-melody rule, discarded dips, partial audio, note attribution, tone-group diagnostics) are built but **not yet installed** (phone not connected). **Long everyday shadow run pending** ⏳ |
| **Experimental step-crossing detector F** (dip + persistent level change, mic at decision time; `MagneticStepCrossingDetector`, `CrossingEvaluation`) | 🟡 experimental, **uncommitted** | Offline only; not selectable, not used by monitoring, phone settings unchanged. Calibration→validation: E ∪ F met the criteria on the independent session in both folds (5/6, 1 false; 4/4, 1 false); F rescued a 7.4 µT outward crossing; outward lead 3.0–3.7 s from realistic confirmation. Only 5.9 min of negatives in total (SENSOR_EVALUATION.md §7) |
| Real feasibility experiment 2 (pocket, protocol v3, 6 cycles) | ✅ analysed | Barometer rejected again; door-frame crossing misses weak outward dips → **NOT RELIABLE** for departures with a dip-only rule; the level step is the next candidate feature (SENSOR_EVALUATION.md §5) |
| Session import (ZIP) and analysis options (exclude interior, alternating) | ✅ | Used on the phone: session 1 restored and applied before experiment 2 |
| Legacy manual-marker traces / magnetometer segment calibration | — | Still readable; removed from the UI |
| Barometer rule-based detector (onset → mic, confirm, closing, closed, hysteresis) | 🟡 | Unit-tested on synthetic signals; thresholds are placeholders until calibrated ⏳ |
| Home Wi-Fi context (no scans, UNKNOWN_SSID handling, RSSI, timestamps) | 🟡 | Implemented; departure/arrival via real Wi-Fi changes not tested |
| Step detector (supporting context only) | ✅/🟡 | Registered on the phone; "stationary" displayed; not used as a trigger |
| **Four sound classes** `lock, door_open, door_close, other` (`unlock` removed 2026-12-06: unlock melodies and keypad tones are `other`; legacy `unlock` clips kept unchanged, listed as legacy, excluded from training, never auto-relabelled; models with another class order refused in the app and by `export_android.py`; state machine ignores unlock) | 🟡 **uncommitted**, separate from shadow mode | `SoundClassesTest` (Kotlin ↔ Python class order, legacy counts, model refusal), `EventStateMachineTest`, pytest (legacy clips, 4 outputs, export refusal). Test fixture regenerated with 4 outputs; on-device `ModelInferenceTest` 2/2 (2026-12-06). Installed as an update: the Collect screen shows the 4 classes (targets 10/10/10/30) and the `other` hint; the 9 existing `other` clips have the same checksums; production trigger (door-frame 8.5 µT / +1.29 µT) and shadow settings (off, 3/3/11/0.5) unchanged. No `unlock` clips existed, so no migration was needed |
| Data collection (3 s / 16 kHz / mono / PCM16 WAV, labels, door, position, session, sensor metadata, counters, playback, delete, ZIP + JSON/CSV export) | 🟡 | WAV writer unit-tested (exact 48,000 samples, header verified); the recorder source was verified at 16 kHz mono on device; **a clip has not been recorded through the UI on the phone** ⏳ |
| Audio pipeline (onset gate, 1 s log-mel, classification per onset; no audio stored while monitoring) | ✅ | Kotlin/Python parity 9.5e-7; onset parity exact; processor unit test |
| LiteRT inference (int8 quantise/dequantise) | ✅ | `ModelInferenceTest` on the Pixel 7a: matches Python within ±0.01; 1.73 ms median |
| MODEL NOT AVAILABLE behaviour | ✅ | Shown on device; `classify()` returns null; nothing simulated |
| Event state machine (departure/arrival, both ending on the lock sound; 10 s lock window, 3-min timeout, not-verified states) | ✅ | 22 unit tests + 4 pipeline tests |
| Alerts ("Door closed — no lock sound detected") | 🟡 | Notification code done; not triggered physically (needs a model + a real door) |
| On-device 1000-run benchmark button | 🟡 | Implemented; enabled once a model is installed |

## Machine learning

| Item | Status | Note |
|---|---|---|
| Python 3.12 venv, pinned requirements | ✅ | TF 2.20.0, NumPy 2.2.6, scikit-learn 1.9.1 |
| Dataset validator | ✅ | pytest covers bad/short/stereo/corrupt/missing files |
| Grouped splits, class weights, augmentation, checkpointing, curves | ✅ | smoke-run |
| CNN (4 blocks, 98,517 params) | ✅ | |
| Evaluation (P/R/F1, macro-F1, confusion, FP analysis, FA/h with honesty guard) | ✅ | smoke-run |
| fp32 / dynamic / int8 quantisation + comparison | ✅ | smoke-run (int8 3.6× smaller) |
| Export to app assets (refuses synthetic) | ✅ | refusal verified |
| **Model trained on real recordings** | ⏳ | **No real clips yet** |
| **Real model integrated in the APK** | ⏳ | Depends on the above |

## Incident (2026-12-05 21:49)
A connected-test run uninstalled the app at the end, which **deleted the on-phone calibration session, settings and
permissions**. All results were preserved in the user's exported ZIPs. Fix: `gradle.properties` now sets
`android.injected.androidTest.leaveApksInstalledAfterRun=true` (verified: the install time is unchanged after a test run),
CLAUDE.md has a device-data-safety section, and the app can import exported sessions.

## Required user actions (in order)

1. ~~Door sensor experiment~~ done twice. Next: decide on the outward-crossing trigger (level-step feature, see
   SENSOR_EVALUATION.md §5), then a longer everyday recording to measure false triggers per hour, then live departures
   and arrivals while monitoring.
2. **Collect tab**: record the demo targets (lock 10, door_open 10, door_close 10, other 30 incl. ≥ 10 unlock-melody /
   keypad clips) in hand and pocket over ≥3 sessions, then *Export ZIP*.
3. Plug in the phone and tell Claude; it will pull the data, validate, train, quantise, export and rebuild the APK.
