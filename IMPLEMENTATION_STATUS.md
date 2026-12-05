# Implementation status

Last updated: 2026-12-05 · branch `feature/android-app` · **nothing committed yet** (awaiting approval)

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
| Barometer feasibility screen (live hPa, Δ, rate, std, crossings, graph, real sample rate, markers, guided protocol, CSV export, report) | 🟡 | Analysis logic unit-tested; **door experiment not yet run** ⏳ |
| Magnetometer fallback calibration | 🟡 | Logic implemented; not run at a real door ⏳ |
| Barometer rule-based detector (onset → mic, confirm, closing, closed, hysteresis) | 🟡 | Unit-tested on synthetic signals; thresholds are placeholders until calibrated ⏳ |
| Home Wi-Fi context (no scans, UNKNOWN_SSID handling, RSSI, timestamps) | 🟡 | Implemented; departure/arrival via real Wi-Fi changes not tested |
| Step detector (supporting context only) | ✅/🟡 | Registered on the phone; "stationary" displayed; not used as a trigger |
| Data collection (3 s / 16 kHz / mono / PCM16 WAV, labels, door, position, session, sensor metadata, counters, playback, delete, ZIP + JSON/CSV export) | 🟡 | WAV writer unit-tested (exact 48,000 samples, header verified); the recorder source was verified at 16 kHz mono on device; **a clip has not been recorded through the UI on the phone** ⏳ |
| Audio pipeline (onset gate, 1 s log-mel, classification per onset; no audio stored while monitoring) | ✅ | Kotlin/Python parity 9.5e-7; onset parity exact; processor unit test |
| LiteRT inference (int8 quantise/dequantise) | ✅ | `ModelInferenceTest` on the Pixel 7a: matches Python within ±0.01; 1.73 ms median |
| MODEL NOT AVAILABLE behaviour | ✅ | Shown on device; `classify()` returns null; nothing simulated |
| Event state machine (departure/arrival, 10 s lock window, 3-min timeout, not-verified states) | ✅ | 17 unit tests |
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

## Required user actions (in order)

1. **Door sensor tab → Start guided experiment** at the real entrance door (≈6–8 min). Then press *Apply
   recommended configuration*.
2. **Collect tab**: record the demo targets (10/10/10/10/20) in hand and pocket over ≥3 sessions, then *Export ZIP*.
3. Plug in the phone and tell Claude; it will pull the data, validate, train, quantise, export and rebuild the APK.
