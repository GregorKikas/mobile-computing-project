# Sensor evaluation (door-event trigger)

Status: **first real experiment analysed (2026-12-05). The barometer is rejected for this door. The magnetometer
door-frame crossing detects 4/4 strict cycles with 0 false and correct direction on a small sample (see §5).**
No reliable-accuracy claim.

## 1. Architecture decision

| Signal | Role | Implementation |
|---|---|---|
| Barometer `TYPE_PRESSURE` | **Primary** departure trigger, if feasibility passes | `sensors/BarometerDoorDetector.kt` (rule-based) |
| Magnetometer `TYPE_MAGNETIC_FIELD` | **Fallback**, user-calibrated | `sensors/MagneticDoorDetector.kt`, `MagneticCalibration.kt` |
| Home Wi-Fi (connected network only) | Departure/arrival **context**; arrival trigger on reconnection | `context/WifiMonitor.kt` |
| Step detector | Supporting context only; never starts the microphone | `service/MonitoringEngine.kt` |
| Wi-Fi RSSI fingerprinting | Not implemented (not mandatory) | — |

There is no ML model for the sensors. All sensor timing uses `SensorEvent.timestamp` (elapsed-realtime ns), and
the actual delivery rate is measured from those timestamps and shown in the UI.

## 2. Barometer detector

The features follow Wu, Pathak & Mohapatra (UbiComp 2015), requested at ~20 Hz:
- 3 s sliding window, with window features updated every 0.5 s
- rate of change: least-squares slope over 0.5 s
- change relative to a slow EMA baseline (τ = 10 s, **frozen during an event**)
- rolling standard deviation
- mean-crossing count

The detector's states:

1. `IDLE` → **`POSSIBLE_DOOR_OPENING`** when |rate| ≥ 0.06 hPa/s **or** |Δ| ≥ 0.05 hPa. **The microphone starts
   here, at onset**, not after the door has fully opened.
2. → `DOOR_OPENING_CONFIRMED` within 3 s if std ≥ 0.015 hPa **and** there is further evidence: peak |Δ| ≥ the onset
   threshold, ≥3 strong-rate samples, or a deviation that persists across 2 window updates.
3. Otherwise `DOOR_OPENING_CANCELLED`. The state machine then shortens the listening window to 15 s, unless a door
   sound was heard.
4. → `DOOR_CLOSING` on a new transient ≥1.5 s after the opening.
5. → `DOOR_CLOSED` after 2 s of quiet. The release thresholds are half the trigger thresholds, which gives
   hysteresis.
6. A 5 s refractory period follows, and a 45 s cap applies to the whole event.

The default thresholds are **placeholders**. The feasibility analysis recommends user-specific values
(*Apply recommended configuration*).

## 3. Automatic feasibility experiment (app: *Door sensor* tab) — no manual markers

The phone stays in its normal pocket position throughout. **Nothing is pressed during the experiment.**

| Stage | Duration | What you do | Cue |
|---|---|---|---|
| Get ready | 15 s | Pocket the phone, walk to the entrance | — |
| Baseline | 45 s | Stand near the entrance | 1 long buzz |
| Entrance door ×5 | 125 s | At each double buzz: open the entrance door, close it normally (let it lock) | 2 short buzzes per cycle (every 25 s) |
| Walking | 60 s | Walk around the home | 1 long buzz |
| Standing & sitting | 60 s | Stand, sit, get up | 1 long buzz |
| Interior doors ×3 | 60 s | At each double buzz: open and close an interior door | 2 short buzzes per cycle (every 20 s) |
| End | — | Analysis runs automatically | 3 buzzes |

It is started by an explicit tap, with a consent checkbox and a confirmation dialog. It runs in a separate
**`ExperimentService`** (a microphone foreground service with a partial wake lock), so it keeps working with the
screen off. The notification reads "Calibration experiment — RECORDING audio + sensors" and has a *Stop* action.
Monitoring and the experiment cannot run at the same time.

### Recorded data (one synchronised timeline, `trace.csv`)

| Kind | Content |
|---|---|
| `P` | pressure (hPa) at ~20 Hz (requested 50 ms; the real rate is measured from timestamps) |
| `M` | magnetic x, y, z, \|B\| (µT) |
| `AC` | accelerometer x, y, z, \|a\| |
| `S` | step-detector events |
| `W` | Wi-Fi connected/home/RSSI at each change; no scanning |
| `PH` / `CUE` | stage starts and vibration cues (stage and cycle number) |
| `AT` | audio clock pairs (audio frame ↔ boottime ns) |
| `AE` | acoustic reference events (type, confidence, duration, stage, cycle), added after analysis |

**Calibration audio** (`audio.wav`, 16 kHz mono PCM16) is used only for this experiment. It is kept in **private
app storage** (`/data/data/com.heardelock/files/calibration/session_*`), never uploaded and never part of the CNN
dataset. It can be deleted per session. The derived features (Δp, rate, std, crossings) are recomputed in the
analysis from the raw samples.

### Synchronisation
- Sensor rows use `SensorEvent.timestamp`; cues, stages and Wi-Fi use `SystemClock.elapsedRealtimeNanos()`. Both
  are **CLOCK_BOOTTIME**.
- Audio is mapped onto the same clock with `AudioRecord.getTimestamp(…, TIMEBASE_BOOTTIME)`. That timestamp gives
  the HAL capture time of a known frame, so it already accounts for AudioRecord buffering and read latency.
- Pairs are logged every 250 ms and fitted by least squares (sample → ns), which also absorbs drift between the
  audio clock and the system clock. The report shows the fit residual and the effective sample rate.
- If `getTimestamp` is unavailable, the fallback uses read-completion time and is flagged in the report, because it
  lags by the buffer latency.

## 4. Acoustic-proxy references and analysis

**This is acoustic-proxy validation, not independently verified physical ground truth.**

> **v3 (current), after the first real session:**
> - The strict reference is the **lock melody**, found by the narrowband `ToneDetector` (1.5–4.6 kHz, whitened,
>   notes grouped into MELODY / KEYPAD / BEEP); the broadband detector below only adds an auxiliary DOOR_CLOSE.
> - Sensor triggers are scored by **lead time**: detected if the trigger falls 1–20 s before the lock melody.
> - Configuration **E** (magnetometer door-frame crossing) was added. Its dip threshold is fitted by a grid search,
>   taking the middle of the best tied range.
> - Door activity heard outside the door stages is excluded from the negatives.
> - Stages can be excluded on request.
>
> The v2 description below is kept for reference.

### Acoustic detector (`AcousticReferenceDetector`, no CNN)
- The same energy + spectral-flux onset gate as the phone pipeline starts each segment. A segment lasts while the
  sound stays ≥6 dB above the noise floor, and splits when the sound changes between noise-like and tonal.
- Per-segment features: rise above the floor, attack time, duration, tonal fraction (spectral flatness < 0.1),
  distinct held pitches, and low-band ratio.
- Shape classes:

| Shape | Rule |
|---|---|
| MELODY | ≥40 % tonal, ≥2 pitches, 0.25–6 s |
| IMPACT | attack ≤60 ms, rise ≥15 dB, ≤1 s |
| TRANSIENT | rise ≥8 dB |
| OTHER | sustained >2.5 s |
| UNKNOWN | anything else |

### Semantics from the experiment structure (`AutoFeasibilityAnalyzer.label`)
Within each cued cycle window:

| Label | Rule |
|---|---|
| DOOR_CLOSE | the strongest IMPACT |
| DOOR_OPEN | the strongest transient 1–15 s before the close |
| LOCK_SOUND | a melody ≤10 s after the close |
| UNLOCK_SOUND | a melody ≤10 s before the opening |

Sounds overlapping a vibration cue are discarded. Sounds in baseline, walking or standing are **OTHER**. Ambiguous
sounds are **UNKNOWN**. No label is invented.

**Strict references:** entrance cycles whose DOOR_CLOSE confidence is ≥0.7. Uncertain cycles are excluded and
listed separately. Fewer than 3 strict references makes the result **INCONCLUSIVE**.

### Per-cycle comparison
For every cycle the report gives:
- acoustic open, close and lock times with confidences
- the first barometer trigger and the first magnetometer trigger
- pressure 6–2 s before the event vs 2–6 s after the close
- peak pressure rate
- magnetic change
- steps and accelerometer SD (motion context)
- Wi-Fi state
- latency relative to the confident opening sound, otherwise the closing sound

### Configuration comparison
Each configuration is replayed with the same detectors as monitoring, using both default and fitted thresholds.

| Config | Rule |
|---|---|
| A | barometer |
| B | magnetometer |
| C | barometer + home Wi-Fi. While connected at home this reduces to A; Wi-Fi only matters on real departures and arrivals |
| D | magnetometer + motion: a step within 10 s, or accelerometer SD > 0.6 m/s² in the prior 3 s |
| **E** | **magnetometer door-frame crossing** (`MagneticFrameDetector`): a V-shaped \|B\| dip ≥ threshold lasting 0.2–2.5 s; direction from the level step. Added in v3 from the real data. |

A trigger matches a strict cycle if it falls in [opening anchor − 3 s, close + 5 s]. The opening anchor is the
confident opening sound, otherwise the close − 12 s. Triggers in the negative stages (baseline, walking,
standing/sitting, interior doors) count as false activations; interior-door triggers are also reported separately.

The metrics are recall, missed events, false activations, false activations per hour (over the negative-stage
time), median latency and latency SD.

**Fitted thresholds:**
- Use the separating threshold √(e_k · negMax) from `FeasibilityAnalyzer` when the reference events separate from
  the negatives.
- Otherwise use 1.5 × the negative maximum.
- They are fitted on the same 5 cycles, so they are optimistic; this is stated in the report.

### Recommendation (`Apply Recommended Configuration`)
A configuration "meets the criteria" with ≥3 strict references, recall ≥80 % and ≤2 false activations
(interior doors included). The simplest one that passes is recommended, in this order: A, then B (if both pass,
the one with fewer false activations), then C, then D. If none passes, the result is **SENSOR DETECTION NOT
RELIABLE**, and the app falls back to Wi-Fi context with manual arrival. A or C stores the fitted barometer
thresholds; B or D stores the fitted magnetometer threshold, with D also enabling the motion gate. The original
preference for the barometer is not forced: the measurements decide.

### Outputs (per session)

| File | Location | Content |
|---|---|---|
| `trace.csv` | private storage | full synchronised timeline incl. `AE` rows |
| `acoustic_events.csv` | private storage | all acoustic segments with type, confidence, stage, cycle, shape |
| `report.md` | private storage | recommendation, sync quality, events, per-cycle table, A–D tables, feature separation |
| `summary.json` | private storage | recommendation and fitted thresholds |
| `audio.wav` | private storage | calibration audio (deletable) |

*Export (no audio)* or *Export + audio* writes `feasibility_<session>[_with_audio].zip` to
`Android/data/com.heardelock/files/exports/`.

### Legacy
The manual-marker trace format (K rows) and `MagneticCalibration` remain readable for older traces. The UI no longer
requires markers.

## 5. Results

### Device checks
| Item | Result |
|---|---|
| Sensors present on the Pixel 7a (Android 17) | Pressure ICP20100 ✓, magnetometer MMC56X3X ✓, step detector ✓ |
| Automatic experiment logic (synthetic test) | `AutoFeasibilityTest`: 5/5 references recovered within 60 ms; INCONCLUSIVE without audible references |

### Real experiment 1 — 2026-12-05 21:11, phone in pocket (session `20261205_211122`, audio not exported)

**The interior-door stage is excluded at the user's request** (it was not performed as specified). The analysis
below uses the vibration-cue cycle windows (each 25 s window contains one entrance cycle) plus the raw sensor data.
It is a feasibility check on 5 cycles, not an accuracy evaluation.

| Finding | Evidence |
|---|---|
| Sync OK | AudioRecord.getTimestamp (BOOTTIME), 1,179 pairs, residual 2.4 ms. Pressure 24.9 Hz, magnetometer 20.0 Hz. |
| **Acoustic references failed in the pocket** (0/5 confident door-close references → app verdict INCONCLUSIVE) | Pocket audio is dominated by energy below 400 Hz (low-band ratio ≈0.9) and every segment looked "tonal", so no IMPACT was found. The detector is tuned for open-air audio. |
| **Barometer: no usable entrance signature** | Largest 1-s pressure change per entrance cycle is 0.03–0.06 hPa with mixed sign. Inside-vs-after level differences are −0.021…+0.022 hPa (no consistent step). Walking reaches 0.077 hPa and **sitting 0.198 hPa** (pocket compression); the baseline is 0.009. |
| **Magnetometer: very repeatable door-zone levels** | \|B\| alternates between **35.6–36.8 µT** (inside spot, = baseline 35.5) and **42.3–43.2 µT** after cycles 1, 3 and 5. The transit shows transients of up to −18 µT. |
| Magnetometer levels are not unique in the home | Walking spans 34–48 µT (min 19.8, max 60.3), so a plain "deviation ≥ 8 µT" trigger gives false activations (3 in 3.6 min). |
| Calibrated two-level **transition** detector (inside level ↔ outside level within 6 s, ±1–1.5 µT) | **5/5 entrance cycles detected with alternating direction** (3× in→out, 2× out→in). **2 false transitions in 60 s of walking**, 0 in baseline and standing/sitting. The levels were fitted on the same data, so this is optimistic. |
| Wi-Fi | Connected throughout at −64 dBm on both sides of the door, so no door-scale information. |
| Motion | The accelerometer burst marks the door action 3–5 s (cycles 1, 3, 5) or 7–10 s (cycles 2, 4) after the cue. |

**Confirmed by the user:** cycles 1, 3 and 5 were stepping OUT; cycles 2 and 4 were coming back IN. After cycle 5 the
user came back in during the "walking" stage, which the audio confirms with keypad beeps, a tone and the lock melody at
188–198 s.

### Audio analysis (with the audio export)
In-pocket audio is muffled (most energy below 400 Hz), but the lock's electronic tones are narrowband and survive
at 19–33 dB above the whitened background:

| Sound | Signature (this door) | Occurs |
|---|---|---|
| **Lock melody** | tone group containing **≈2625 Hz + ≈3500 Hz** (sometimes 1875/2094/4188 Hz) | every crossing, 6.0–7.8 s after the door-frame crossing |
| Keypad code entry | ≥3 short beeps at ≈2656 Hz | arrivals only, 3.4–4.3 s **before** the inward crossing |
| Short ≈2375 Hz tone(s) | 1–3 notes | ≈3 s before each lock melody (meaning unknown; not used) |

The v2 broadband reference (spectral flatness over 0.1–8 kHz) failed because of the rumble. v3 uses the narrowband
`ToneDetector` with the lock melody as the reference.

### Door-frame signature (magnetometer)
Each crossing of the steel frame gives a sharp **V-shaped |B| dip of 9.3–24 µT lasting 0.5–1.9 s**, followed by a level
step whose sign gives the direction: **out +3.7…+6.6 µT, in −1.1…−3.4 µT**. No dip with that shape occurred during
baseline, walking or standing/sitting. Two dips of 8.3 and 9.9 µT in the negatives were rejected by the duration/shape
rule.

### App analysis v3 on this session (Kotlin, same code as on the phone; interior-door stage excluded at the user's request)
- **4 strict cycles.** Cycle 3's lock melody reached confidence 0.65 (two notes), so it was listed as uncertain and excluded.
- Negative activity: 2.1 min (the window around the out-of-protocol return is excluded).

| Config | Thresholds | Detected (mic on ≥1 s before lock) | False | Median / min lead | Direction | Meets criteria |
|---|---|---|---|---|---|---|
| A Barometer | default | 3/4 | 2 | 12.7 / 7.8 s | – | no |
| A Barometer | fitted (separation impossible → 2.7 hPa/s) | 0/4 | 0 | – | – | no |
| B Magnetometer deviation | default 8 µT | 3/4 | 1 | 6.4 / 6.1 s | – | no |
| **E Magnetometer door-frame crossing** | default 8 µT | **4/4** | **0** | 6.5 / 6.1 s | **4/4** | **yes** |
| **E Magnetometer door-frame crossing** | fitted 8.5 µT (grid 8–9 µT tie, middle), direction step +1.3 µT | **4/4** | **0** | 6.4 / 6.1 s | **4/4** | **yes** |

Cycle 3 (uncertain) was also caught by E: OUT, 7.5 s lead.

**Recommendation: MAGNETOMETER (DOOR-FRAME CROSSING).**

Caveats:
- Thresholds were fitted on the same 4 cycles, and there were only 2.1 min of negative activity, so the
  false-activation rate per hour is not yet meaningful.
- The thinnest margin is the shallowest outward dip (9.3 µT) against the 8.5 µT threshold.
- Arrival: the keypad and unlock sounds come about 4 s **before** the crossing, so the unlock sound cannot be captured
  by a door-sensor trigger (not required). The auto-lock melody after entering is captured (see §6).

**Next experiment (protocol v3):**
- 6 alternating cycles (3 out, 3 in), so you finish inside.
- Walking extended to 120 s.
- Export with audio.
- Then a longer everyday-activity recording is needed to measure false triggers per hour.

### Real experiment 2 — 2026-12-05 22:27, protocol v3, phone in pocket (session `20261205_222713`, exported with audio)
Run with the experiment-1 thresholds applied on the phone (door-frame dip 8.5 µT, direction +1.3 µT). Interior-door
stage excluded (same reason as experiment 1). Results are from the on-phone report and an identical offline replay
(`RealSessionReplayTest`, alternating directions).

- Sync: `getTimestamp(BOOTTIME)`, 1,502 pairs, residual 2.24 ms.
- **6 strict cycles** (3 out, 3 in), all with a confident lock melody (2620 + 3500 Hz). Negative activity 3.8 min.

| Cycle | Dir | Dip (µT) | Level step (µT) | Frame trigger lead before lock |
|---|---|---|---|---|
| 1 | OUT | 7.4 | +4.9 | 7.2 s (only below 8.5 µT) |
| 2 | IN | 18.9 | −5.7 | 6.1 s |
| 3 | OUT | **4.8** | +5.6 | missed at every threshold ≥ 5 µT |
| 4 | IN | 15.8 | −4.5 | 6.7 s |
| 5 | OUT | 9.0 | +5.4 | 7.1 s |
| 6 | IN | 19.7 | −5.7 | 6.5 s |

Dips during negative activity (walking, standing/sitting, baseline): 4.4, 4.8, 7.9, 7.9, 8.2, 8.7, 9.5 µT, which
**overlap the outward-crossing dips**.

| Config | Thresholds | Detected | False (3.8 min) | Direction | Meets criteria |
|---|---|---|---|---|---|
| A Barometer | default | 6/6 | 7 | – | no |
| B Magnetometer deviation | default 8 µT | 4/6 | 3 | – | no |
| E Door-frame | as applied (8.5 µT, +1.3 µT) | 4/6 (all 3 IN, 1 of 3 OUT) | 1 | 4/4 | no |
| E Door-frame | fitted 7.0 µT | 5/6 | 3 | 5/5 | no |

**Recommendation from the app: SENSOR DETECTION NOT RELIABLE.**

Interpretation (two sessions, 10 strict cycles):
- **Inward crossings are reliable:** 5/5 detected, dips 15.8–21.7 µT, microphone on 6.1–6.7 s before the auto-lock
  melody.
- **Outward crossings are not:** dips of 4.8–10.4 µT fall inside the range of ordinary walking. A single dip threshold
  cannot catch them without false triggers. The phone's orientation in the pocket probably differs between the two
  directions; this is not verified.
- **The level step is consistent** in both sessions (out +3.7…+5.7 µT, in −1.1…−5.7 µT), and every outward crossing
  shows it, including the 4.8 µT dip in cycle 3. A trigger that also uses the step (dip OR sustained level step while
  walking) is the next candidate. Its false-trigger rate on ordinary activity is unknown and must be measured before
  use.
- The direction rule now has a ±1.0 µT dead band around the threshold. Steps inside it are reported as `UNCERTAIN`,
  handled as a departure (fail-safe) and never assumed to be IN. All 10 calibration crossings fall outside the band.

## 6. Inward crossings (arrival): the microphone starts on the crossing, and the lock sound is the target

Requirement: an inward crossing must activate the microphone on its own and listen for the auto-lock sound after the
door closes. Unlock-sound detection is not needed. Wi-Fi reconnection and the manual button are **not**
prerequisites.

Implementation (verified by unit tests):
- Every `POSSIBLE_DOOR_OPENING` from the door-frame detector becomes `DoorOpeningOnset` (`DoorTriggerMapper`), which
  starts the microphone whatever the direction (the direction is only known ~2.5 s later).
- On `DOOR_OPENING_CONFIRMED`: OUT → departure, IN → arrival, UNCERTAIN → departure (fail-safe). The microphone stays
  on and the episode waits for the lock sound in either direction.
- Outcomes are the same for both directions:
  - lock sound → **Lock sound detected**;
  - door close then no lock within 10 s → **Door closed — no lock sound detected** (alert);
  - window ends without a lock sound → **Departure not verified** or **Arrival — no lock sound heard** (both are
    notified).
- Tests: `DoorTriggerPipelineTest` (synthetic |B| → detector → mapper → state machine, no Wi-Fi input, OUT, IN and
  UNCERTAIN) and `EventStateMachineTest` (inward crossing with Wi-Fi unknown, on, or off).

The keypad and unlock sounds come 4–6 s **before** the inward crossing, so they are not captured (not required).
Wi-Fi reconnection and *Monitor arrival* remain optional extra triggers. They also end on the lock sound, and the
unlock sound is only logged if heard. The Wi-Fi reconnection delay has not been measured.
