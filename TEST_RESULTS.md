# Test results

Date: 2026-12-05. Device: Google Pixel 7a, Android 17 (API 37). Host: Windows 11, JDK 21.0.13, Python 3.12.5.

## Automated

| Suite | Command | Result |
|---|---|---|
| Android JVM unit tests | `gradlew testDebugUnitTest` | **42/42 passed + 1 opt-in skipped** (2026-12-05 22:56; added inward-crossing / uncertain-direction tests and the detector → state-machine pipeline test) |
| — `RealSessionReplayTest` (opt-in) | `HEARDELOCK_SESSION=<dir>` | Real session 20261205_211122 (interior excluded, alternating): MAGNETOMETER (DOOR-FRAME CROSSING); E 4/4, 0 false, direction 4/4, median lead 6.4 s; analysis takes 5.7 s on the JVM |
| — `RealSessionReplayTest` (opt-in), session 2 | same | Real session 20261205_222713 (protocol v3, interior excluded, alternating): **SENSOR DETECTION NOT RELIABLE**; E fitted 7.0 µT 5/6, 3 false; as applied (8.5 µT) 4/6 (3/3 IN, 1/3 OUT), 1 false; matches the on-phone report |
| — `EventStateMachineTest` | | 22 passed: departure close→lock; no-lock alert at 10 s; late lock ignored; low confidence ignored; 3-min timeout; cancelled trigger; Wi-Fi-loss not verified; no flag after a lock; Wi-Fi arrival + unlock; arrival never invents an unlock; Wi-Fi blip; away-door = arrival; Wi-Fi never suppresses a trigger; manual arrival + sensor close; mic failure; state display timing; **inward crossing alone (Wi-Fi unknown / on / off) starts the mic and logs the lock sound; outward crossing → lock; inward crossing without lock → no-lock alert / "no lock sound heard" (never unlock-based); UNCERTAIN direction never becomes an arrival; direction-less detector keeps the onset guess** |
| — `DoorTriggerPipelineTest` (new) | | 4 passed (synthetic \|B\|, no Wi-Fi input): magnetometer samples → `MagneticFrameDetector` → `DoorTriggerMapper` → `EventStateMachine`; OUT and IN both start the mic at the dip onset (before the direction is known) and end on the lock sound; a step inside the ±1 µT dead band → UNCERTAIN → departure; dead-band edges |
| — `AudioPipelineTest` | | 5 passed: **Kotlin/Python log-mel max diff 9.5e-7**; onset-gate parity; exact 3 s WAV round trip; one window per onset; MODEL NOT AVAILABLE returns null; ring-buffer bounds |
| — `DoorDetectorTest` | | 5 passed (synthetic signals; logic only): quiet → no trigger; onset latency < 1 s; open → confirm → close; refractory; magnetic excursion; feasibility analysis + A–D replay + trace CSV round trip |
| — `AutoFeasibilityTest` | | 6 passed (incl. door-frame direction OUT / IN / UNCERTAIN and tone groups); earlier 4 (synthetic): audio-clock fit recovers offset and rate, and flags the fallback; acoustic shapes (impact, melody, nothing in noise); full synthetic experiment → 5/5 opens, closes and lock melodies within 60 ms, cues and footsteps rejected, barometer 5/5 with 0 false → BAROMETER; no audible references → INCONCLUSIVE / not reliable |
| Android instrumented, **on the Pixel 7a** | `gradlew connectedDebugAndroidTest` | **2/2 passed** (latest rerun 2026-12-05 22:56; app data kept: firstInstallTime unchanged) |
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
| Recording clips through the Collect UI on the phone; ZIP export | Phone keyguard locked during automated testing |
| Real Wi-Fi departure/arrival transitions and reconnection delay | Needs leaving/returning home |
| Real lock/unlock classification, alerts, macro-F1, false alarms/h | No real recordings or trained model yet |
| Battery drain (armed vs. always-on listening) | Not measured |
