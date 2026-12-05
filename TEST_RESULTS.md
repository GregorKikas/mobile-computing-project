# Test results

Date: 2026-12-05. Device: Google Pixel 7a, Android 17 (API 37). Host: Windows 11, JDK 21.0.13, Python 3.12.5.

## Automated

| Suite | Command | Result |
|---|---|---|
| Android JVM unit tests | `gradlew testDebugUnitTest` | **27/27 passed** |
| — `EventStateMachineTest` | | 17 passed: departure close→lock; no-lock alert at 10 s; late lock ignored; low confidence ignored; 3-min timeout; cancelled trigger; Wi-Fi-loss not verified; no flag after a lock; Wi-Fi arrival + unlock; arrival never invents an unlock; Wi-Fi blip; away-door = arrival; Wi-Fi never suppresses a trigger; manual arrival + sensor close; mic failure; state display timing |
| — `AudioPipelineTest` | | 5 passed: **Kotlin/Python log-mel max diff 9.5e-7**; onset-gate parity; exact 3 s WAV round trip; one window per onset; MODEL NOT AVAILABLE returns null; ring-buffer bounds |
| — `DoorDetectorTest` | | 5 passed (synthetic signals; logic only): quiet → no trigger; onset latency < 1 s; open → confirm → close; refractory; magnetic excursion; feasibility analysis + A–D replay + trace CSV round trip |
| Android instrumented, **on the Pixel 7a** | `gradlew connectedDebugAndroidTest` | **2/2 passed** |
| — `ModelInferenceTest.int8InferenceMatchesPython` | | LiteRT int8 output = Python TFLite within ±0.01/class; **latency median 1.72 ms, p95 1.78 ms** (200 runs; earlier run 1.73/1.84 ms) |
| — `appWithoutModelReportsNotAvailable` | | passed |
| Python | `pytest -q tests` | **8/8 passed** (feature shapes, silence, librosa filterbank cross-check, tone band, parity vectors current, synthetic dataset → windows, model size, validator catches bad files) |
| ML pipeline smoke run (SYNTHETIC data) | validate → train → evaluate → quantise → evaluate int8 → export | Runs end to end; int8 3.6× smaller than fp32; **export correctly REFUSED** for synthetic data. The metrics are not results. |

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

## Not yet tested (requires the user)

| Test | Why pending |
|---|---|
| Door-sensor feasibility experiment at the real entrance (5 cycles) | Needs a person at the door |
| Barometer/magnetometer false activations per hour, detection latency on real traces | Depends on the experiment |
| Recording clips through the Collect UI on the phone; ZIP export | Phone keyguard locked during automated testing |
| Real Wi-Fi departure/arrival transitions and reconnection delay | Needs leaving/returning home |
| Real lock/unlock classification, alerts, macro-F1, false alarms/h | No real recordings or trained model yet |
| Battery drain (armed vs. always-on listening) | Not measured |
