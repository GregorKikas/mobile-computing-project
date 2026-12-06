# Test results

Date: 2026-12-05. Device: Google Pixel 7a, Android 17 (API 37). Host: Windows 11, JDK 21.0.13, Python 3.12.5.

## Automated

| Suite | Command | Result |
|---|---|---|
| Android JVM unit tests | `gradlew testDebugUnitTest` | **63/63 passed + 4 opt-in skipped** (2026-12-06 12:19, four-class change: + `SoundClassesTest`, updated arrival test. 01:01: 59/59 + 4 opt-in, after the phone shadow test; the 2 shadow opt-in tests ran on real data and passed. 2026-12-05 23:44: 56/56 + 3 opt-in, adds shadow mode; earlier 22:56: added inward-crossing / uncertain-direction tests and the detector → state-machine pipeline test) |
| — `RealSessionReplayTest` (opt-in) | `HEARDELOCK_SESSION=<dir>` | Real session 20261205_211122 (interior excluded, alternating): MAGNETOMETER (DOOR-FRAME CROSSING); E 4/4, 0 false, direction 4/4, median lead 6.4 s; analysis takes 5.7 s on the JVM |
| — `RealSessionReplayTest` (opt-in), session 2 | same | Real session 20261205_222713 (protocol v3, interior excluded, alternating): **SENSOR DETECTION NOT RELIABLE**; E fitted 7.0 µT 5/6, 3 false; as applied (8.5 µT) 4/6 (3/3 IN, 1/3 OUT), 1 false; matches the on-phone report |
| — `EventStateMachineTest` | | 22 passed: departure close→lock; no-lock alert at 10 s; late lock ignored; low confidence ignored; 3-min timeout; cancelled trigger; Wi-Fi-loss not verified; no flag after a lock; Wi-Fi arrival ends on the lock sound while `other` and a legacy `unlock` label are ignored (2026-12-06, replaces "Wi-Fi arrival + unlock"); arrival without a lock sound is not verified; Wi-Fi blip; away-door = arrival; Wi-Fi never suppresses a trigger; manual arrival + sensor close; mic failure; state display timing; **inward crossing alone (Wi-Fi unknown / on / off) starts the mic and logs the lock sound; outward crossing → lock; inward crossing without lock → no-lock alert / "no lock sound heard" (never unlock-based); UNCERTAIN direction never becomes an arrival; direction-less detector keeps the onset guess** |
| — `ShadowModeTest` (new, uncommitted) | | 10 passed (synthetic + measured tone sets). Added 2026-12-06: a dip longer than 2.5 s is logged as discarded, not dropped; the lock rule accepts all 7 measured lock-melody tone sets and rejects the 18-note tune, a two-off-set-tone group and the keypad, and the report excludes such a row from an old log; notes are matched only since the previous note; partial audio is flagged; unnoted activations are counted; non-lock tone groups become diagnostic `TONE_GROUP` rows. Original 7: a shadow-only outward crossing becomes a HYPOTHETICAL extra activation; existing detector first → recorded, no extra; ordinary movement → 0 false, a crossing inside an ordinary period → counted false; UNCERTAIN logged; lead computed only against captured LOCK_MELODY rows ("NO ACOUSTIC REFERENCE" otherwise, "audio captured, no lock melody" when audio had none); CSV round trip; audio reference mapped to boottime within 50 ms, keypad-like 1563 + 2656 Hz group rejected, noise gives no melody |
| — `ShadowReplayTest` (opt-in) | `HEARDELOCK_SHADOW_SESSIONS` | Both real sessions through the shadow code path: production state-machine outputs identical with and without shadow (722 / 912); phone-style reports and offline truth in SENSOR_EVALUATION.md §8. The report now lists every MELODY tone group with the lock-rule verdict: all true lock melodies are accepted; E / F / E ∪ F results unchanged after the 2026-12-06 fixes |
| — `ShadowLogReportTest` (opt-in) | `HEARDELOCK_SHADOW_LOG=<csv>` | Re-summarises a phone export with the current report code. `shadow_20261206_004855`: 20 noted crossings; E 0/10 OUT, 10/10 IN; F 8/10 OUT (8/8 direction), 5/10 IN (4 IN, 1 UNCERTAIN); 1 tune excluded as a lock reference (SENSOR_EVALUATION.md §9) |
| — `MagneticStepCrossingDetectorTest` (new, uncommitted) | | 7 passed (synthetic): shallow outward crossing (≈7 µT dip, missed by E) → OUT at decision time, no mic during the dip; inward → IN; ordinary movement (gait sway + drift + transient dips, dip without persistent change, slow ramp, sit-down with weak rebound) → nothing; noise SD 0.8 µT ×5 seeds → OUT, noise alone → nothing; small persistent change → UNCERTAIN, never IN; candidates independent of decision thresholds; scoring measures lead from mic start and merges false activations |
| — `StepCrossingValidationTest` (opt-in) | `HEARDELOCK_CAL` / `HEARDELOCK_VAL` | Real sessions, calibration → validation (SENSOR_EVALUATION.md §7): primary fold E ∪ F 5/6, dir 5/5, 1 false on the independent session; reverse fold 4/4, dir 4/4, 1 false |
| — `DoorTriggerPipelineTest` (new) | | 4 passed (synthetic \|B\|, no Wi-Fi input): magnetometer samples → `MagneticFrameDetector` → `DoorTriggerMapper` → `EventStateMachine`; OUT and IN both start the mic at the dip onset (before the direction is known) and end on the lock sound; a step inside the ±1 µT dead band → UNCERTAIN → departure; dead-band edges |
| — `AudioPipelineTest` | | 5 passed: **Kotlin/Python log-mel max diff 9.5e-7**; onset-gate parity; exact 3 s WAV round trip; one window per onset; MODEL NOT AVAILABLE returns null; ring-buffer bounds |
| — `SoundClassesTest` (new, uncommitted) | | 4 passed: classes are `lock, door_open, door_close, other`; Kotlin order equals `features.py`; models with another class order (old 5-class, or reordered) are refused; legacy `unlock` clips are counted separately, not relabelled |
| — `DoorDetectorTest` | | 5 passed (synthetic signals; logic only): quiet → no trigger; onset latency < 1 s; open → confirm → close; refractory; magnetic excursion; feasibility analysis + A–D replay + trace CSV round trip |
| — `AutoFeasibilityTest` | | 6 passed (incl. door-frame direction OUT / IN / UNCERTAIN and tone groups); earlier 4 (synthetic): audio-clock fit recovers offset and rate, and flags the fallback; acoustic shapes (impact, melody, nothing in noise); full synthetic experiment → 5/5 opens, closes and lock melodies within 60 ms, cues and footsteps rejected, barometer 5/5 with 0 false → BAROMETER; no audible references → INCONCLUSIVE / not reliable |
| Android instrumented, **on the Pixel 7a** | `gradlew connectedDebugAndroidTest` | **2/2 passed with the 4-output fixture** (2026-12-06 12:27). The release APK was reinstalled as an update; firstInstallTime unchanged, and the 9 dataset clips and stored settings were verified unchanged. Earlier 2/2 with the 5-output fixture (2026-12-05 23:44; app data kept: firstInstallTime unchanged, release APK reinstalled as an update) |
| — `ModelInferenceTest.int8InferenceMatchesPython` | | LiteRT int8 output = Python TFLite within ±0.01/class (4 classes); **latency median 1.75 ms, p95 1.80 ms** (200 runs, 2026-12-06; 5-class runs 1.72/1.78 and 1.73/1.84 ms) |
| — `appWithoutModelReportsNotAvailable` | | passed |
| Python | `pytest -q tests` | **11/11 passed** (2026-12-06: + four classes without unlock, legacy `unlock` clips reported/excluded/not relabelled, export refuses an old 5-class run; earlier 8/8) (feature shapes, silence, librosa filterbank cross-check, tone band, parity vectors current, synthetic dataset → windows, model size, validator catches bad files) |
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
