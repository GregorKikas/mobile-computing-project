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

## 7. Experimental: dip + persistent level change ("step-crossing", detector F) — offline only

**Status: experimental.** Not selectable in Settings, not used by monitoring; the phone's settings are unchanged.
Code: `MagneticStepCrossingDetector`, scoring `CrossingEvaluation`, opt-in harness `StepCrossingValidationTest`.

### Algorithm (causal)
- **Dip gate:** smoothed |B| falls ≥ `dipMinUt` below the median of the previous 3 s. It must recover half-way within
  0.2–2.5 s. **No microphone at this point.**
- **Decision:** 3 s after the dip ends, using samples 1–3 s after it:
  - **step** = post-dip median − pre-dip reference: the persistent change; its sign gives the direction;
  - **last** = the final 0.5 s, which must stay on the same side (persistence);
  - **rebound** = post-dip median − dip minimum: the V shape relative to the *new* level.
- **Crossing** if rebound ≥ `reboundMinUt` and |step| ≥ `stepMinUt` and the change persists.
- **Direction:** OUT if step ≥ `stepMinUt` + 0.5 µT, IN if step ≤ −(`stepMinUt` + 0.5 µT), otherwise UNCERTAIN, which is
  handled as a departure and never as IN.
- **Microphone start = the decision time.** Lead times for F are therefore realistic. For E (the current dip
  detector) the microphone starts at the real-time dip onset; its confirmation lead is reported separately.
- **E ∪ F** = either trigger starts the microphone, and F's direction is preferred when both fire.

### Protocol
- **Ground truth:** the analysis' own strict lock-melody cycles (acoustic proxy) and its negative activity
  (baseline, walking, standing/sitting, minus out-of-protocol door windows). Interior-door stage excluded.
- **Criteria** (same as the app): ≥ 80 % of cycles with the microphone on ≥ 1 s before the lock melody, ≤ 2 false
  activations. Triggers less than 15 s apart count as one activation.
- **Calibration grid:** dip 3–8 µT, step 1–5 µT, rebound 4–18 µT (1,485 configurations).
- **Selection rule, fixed in code before any validation run:** maximise E ∪ F detections, then minimise false
  activations, then maximise correct directions. Among ties take the lowest dip gate, then the middle of the step
  range, then the middle of the rebound range.
- **Honesty note:** the idea came from looking at session 2 (the user and Claude both saw its level steps before this
  work). Thresholds are fitted only on the calibration session of each fold.

### Results

**Primary fold: calibrate on `20261205_211122` (session 1), validate on `20261205_222713` (session 2).**
E fixed at the phone's values (8.5 µT, +1.3 µT; fitted on session 1). Frozen F: dip 3.0 µT, step ≥ 3.0 µT,
rebound ≥ 14 µT.

| Config | Calibration, session 1 (in-sample) | **Validation, session 2 (independent)** |
|---|---|---|
| E current dip detector | 4/4, dir 4/4, 0 false, mic lead median 6.4 s (min 6.1) | 4/6, dir 4/4, 1 false (3.8 min), mic lead median 6.6 s (min 6.0) |
| F step-crossing | 2/4 (both OUT), 0 false, lead 3.0–3.7 s | 3/6 (2 OUT + 1 IN), dir 3/3, 0 false, lead 2.2–3.7 s |
| **E ∪ F** | 4/4, dir 4/4, 0 false | **5/6, dir 5/5, 1 false, mic lead median 6.3 s (min 3.7) — meets criteria** |

- F rescued outward cycle 1 (7.4 µT dip, which E misses): microphone on 3.7 s before the lock melody.
- Outward cycle 3 (4.9 µT dip) was still missed: its rebound (12.5 µT) is below the frozen 14 µT.
- The 1 false activation is E's, at 390.3 s. That is 0.2 s before the interior-door stage cue, so the user was
  probably already moving to the interior door; it still counts.
- Session 1 is a weak calibration set: E already detects all its cycles, so 1,080 configurations tied. Across all
  of them, validation E ∪ F detected 4–6/6 with 1 false and met the criteria in 606 of 1,080.

**Reverse fold: calibrate on session 2, validate on session 1.** E at its defaults (8.0 µT, +1.8 µT), because
8.5/+1.3 was fitted on session 1. Frozen F: dip 3.0, step ≥ 3.0, rebound ≥ 8 µT.

| Config | Calibration, session 2 (in-sample) | **Validation, session 1 (independent)** |
|---|---|---|
| E (default 8.0 µT) | 4/6, 3 false | 4/4, dir 4/4, 0 false |
| F step-crossing | 6/6, dir 6/6, 0 false, lead 1.8–3.7 s | 2/4 (both OUT), 1 false (standing/sitting at 298.2 s, rebound 8.9 µT) |
| **E ∪ F** | 6/6, 3 false | **4/4, dir 4/4, 1 false (2.1 min) — meets criteria** |

### What separates crossings from ordinary movement (all candidates, both sessions)

| | Persistent step | Rebound |
|---|---|---|
| Outward crossings (6) | **+6.2 … +7.9 µT** | **12.5 … 17.3 µT** |
| Inward crossings | −1.0 (session 1) … −5.6 µT (session 2) | 11.5 … 16.9 µT |
| Baseline / walking / standing-sitting | ≤ +3.6 µT | ≤ 8.9 µT |
| Interior-door stage (excluded; done incorrectly) | ≤ +2.0 µT | 10.3 … 11.5 µT |

### Conclusions
- **Outward crossings:** the persistent rise plus the rebound separates all 6 from ordinary movement, including the
  shallow-dip ones. The margins are modest: step 3.6 → 6.2 µT, rebound 8.9 → 12.5 µT.
- **Inward crossings:** the step is inconsistent (−1.0 µT in session 1), but inward dips are deep, so E already
  catches them about 6 s before the auto-lock. F is mainly useful for **departures**.
- **F's realistic lead:** 3.0–3.7 s for outward crossings (≥ 1 s needed; the measured microphone start latency is far
  smaller). That is less margin than E's onset-based 6 s.
- **Not established:** a false-trigger rate. There are only 5.9 min of negative activity in total, and interior doors
  and other everyday doors are untested.
- **Recommendation:** worth a phone test as **E ∪ F in shadow / opt-in mode**, not as a default. Thresholds for that
  test would need a post-hoc choice from both sessions (for example rebound ≈ 11 µT, between 8.9 and 12.5), which the
  phone test itself must then validate.

## 8. Shadow mode (experimental, opt-in) — live logging of detector F next to the production trigger

**Guarantee:** shadow mode only writes log rows.
- `ShadowMonitor` receives copies of the magnetometer and step samples and of the production detector's events. It has
  no reference to the microphone, the event state machine or the production settings.
- The engine wraps every shadow call so that a shadow failure cannot affect monitoring.
- The opt-in replay compares the production state-machine outputs with and without shadow attached: identical in
  both real sessions (722 and 912 outputs).

**Settings:**
- Off by default. Separate preference keys (`shadow*`), never applied to the production trigger.
- Provisional thresholds: dip gate 3 µT, persistent step ≥ 3 µT, direction margin 0.5 µT, **rebound ≥ 11 µT**, chosen
  between the largest ordinary-movement rebound (8.9 µT) and the smallest crossing rebound (11.5 µT) seen in the two
  sessions. That choice is post hoc, so the phone test is its validation.

**Log** (`filesDir/shadow/shadow_log.csv`, exported as a ZIP with `shadow_report.md`; no audio):

| Row | Meaning |
|---|---|
| `EXISTING_TRIGGER` / `EXISTING_CONFIRMED` | The production detector fired. This really started the microphone. |
| `SHADOW_CROSSING` / `SHADOW_REJECTED` | The step detector's candidates, with direction (OUT / IN / UNCERTAIN), dip depth, rebound, persistent step, a margin score (0.5 = at the thresholds; not a probability), whether the existing detector also fired, and activity (steps in the last 10 s, ordinary period). |
| `COMBINED_TRIGGER` | Hypothetical E ∪ F activation. Source E, or F = an extra activation the production trigger did not make. |
| `MIC_ON` / `MIC_OFF` | The production microphone. |
| `AUDIO_ANALYSED` / `LOCK_MELODY` | Lock-melody references, only from audio that the production microphone captured. That audio is kept in memory (≤ 200 s), analysed at the end of the episode with the tone detector and the AudioRecord boottime clock, then discarded. A reference must contain the door's 2.6 + 3.5 kHz signature: in the replay, a keypad sequence without it was otherwise mistaken for a lock melody. |
| `ORDINARY_START` / `ORDINARY_END` | User-marked ordinary activity. Every activation inside it counts as false. |
| `MANUAL_CROSSING` | Optional user note; approximate time, never used as a melody time. |

**Report:** leads are computed only against `LOCK_MELODY` rows. Every other trigger is labelled "lock melody
followed", "audio captured, no lock melody" or "NO ACOUSTIC REFERENCE (microphone off)".

### Offline replay through the shadow code path
`ShadowReplayTest`: production trigger at 8.5 µT / +1.3 µT, the real state machine without a sound model, and audio
only inside its microphone windows.

| Session | What the phone's shadow report would show | Offline truth (full experiment audio): E / F / E ∪ F |
|---|---|---|
| 20261205_211122 | 5 lock melodies in captured audio. Shadow fired before 2 of them (OUT, leads 3.3 and 3.7 s), together with E. 0 false in ordinary activity. | 4/4 · 2/4 (IN steps too small) · 4/4, 0 false |
| 20261205_222713 | 5 lock melodies in captured audio. The shadow-only crossing of cycle 3 (4.9 µT dip) got a real reference: lead 3.7 s, OUT. The shadow-only crossing of cycle 1 has **no acoustic reference** (microphone off). Ordinary activity: existing 1 false, shadow 0. | 4/6 · 6/6 · 6/6, 1 false (E's) |

Because the provisional thresholds were chosen with both sessions in view, these offline numbers are in-sample.

**Practical note:** without a sound model, a confirmed production trigger keeps the microphone on for 3 minutes.
Crossings inside such a window therefore get genuine acoustic references even when only the shadow detector fired.

## 9. Shadow test on the phone (2026-12-05 23:53 → 2026-12-06 00:48)

Export `shadow_20261206_004855.zip`, kept local and not in Git. Pixel 7a, production trigger E (MagneticFrameDetector)
at 8.5 µT / +1.3 µT. Shadow F used the provisional settings: dip 3, step 3, **rebound 11**, margin 0.5 µT. This is
the first test of rebound 11 on data that was not used to choose it.

**Ground truth.** The user noted each crossing with the *I just went OUT / I just came IN* buttons, giving 20 alternating
crossings (10 OUT, 10 IN) between 23:53 and 00:04. To make each note, the user took the phone out of the pocket and
then put it back. Each note is matched with what fired since the previous note. Note times are approximate; they
attribute crossings but are never used as melody times. After that came a user-marked ordinary-activity period of
0.73 h (00:04:39–00:48:44).

The user confirmed three things:
- the crossings strictly alternated OUT/IN and match the 20 notes;
- the lock locked after every crossing;
- the entrance door was not used at any time during the ordinary-activity period.

| Trigger | OUT (10) | IN (10) | All (20) | Direction (decisive) | False, ordinary period (0.73 h) |
|---|---|---|---|---|---|
| E existing (8.5 µT) | **0** | 10 | 10/20 | 10/10 | 2 (2.7/h), confirmed false; each an ≈ 18 s microphone window, no crossing confirmed |
| F shadow (rebound 11) | **8** | 5 (4 IN + 1 UNCERTAIN) | 13/20 | 12/12 | **0** |
| E ∪ F (hypothetical) | 8 | 10 | **18/20 (90 %)** | 18/18 | 2 (E's) |

F also made no activation outside the 20 crossings during the whole 0.93 h, including while the phone was taken out of
the pocket and put back.

**Departures.** E missed all 10 outward crossings on this day, so its outward dips stayed below 8.5 µT. F caught 8 of
the 10. Their features:

| Feature | F outward crossings (8) | Nearest non-crossing candidates |
|---|---|---|
| Dip | 5.9–8.3 µT | – |
| Rebound | 13.9–16.6 µT | ordinary period: 8.6 and 9.5 µT; crossing phase: 7.9 µT |
| Persistent step | +6.7…+10.1 µT | ordinary period: +3.9 and +4.7 µT |

The rebound threshold of 11 µT sits 2.9 µT below the weakest outward crossing and 1.5 µT above the strongest
negative.

**Outward misses.**
- The crossing before the 23:55:12 note left no candidate at all. The build used in the test discarded dips shorter
  than 0.2 s or longer than 2.5 s without logging them, so the cause cannot be known.
- The crossing before the 23:57:52 note left a weak candidate: dip 5.0 µT, step 0, rebound 5.0.
- Both crossings may have been affected by handling the phone, but the log holds no orientation data to check this.

**Arrivals.** E was 10/10 with the correct direction. F's rejected arrivals had rebounds of 9.2–10.3 µT or a step of
−1.9 µT. Its UNCERTAIN crossing coincided with E's IN. A combined trigger must therefore not let F's UNCERTAIN
override E's IN (the fail-safe DEPARTURE rule would otherwise mislabel it).

**Acoustic references.** These come only from captured audio. The production microphone captured three 3-minute
windows during the crossings and two ≈ 18 s windows during the ordinary period.

| Trigger | Lock melodies | Lead before the melody |
|---|---|---|
| F | 6 (4 IN, 2 OUT) | 2.2–3.4 s |
| E | 5 (IN) | 6.8–7.5 s |

Of the 15 crossings whose following 19 s were fully captured, only 7 have an accepted lock melody. The user confirmed
that the lock sounded after every crossing, so the **reference detector missed 8 of 15 lock melodies (recall 7/15)**.
The old build had a looser signature-only rule, so the stricter rule added afterwards did not cause these misses.

Likely cause, not verifiable because the audio is not stored: `ToneDetector` gives a melody of only two tones with
an SNR below 24 dB a confidence of 0.65, under the 0.7 threshold. Two observations fit:
- Session 20261205_211122 contains such a group (2625 + 3500 Hz, 0.65) that was rejected.
- These windows contained 12–24 other tone groups.

Consequences:
- "No lock melody detected" must not be read as "the door did not lock". The report now says so.
- Lead times rest on only 7 references.
- The new `TONE_GROUP` rows will show what the missed melodies look like in the next export.
- For the product: a narrowband tone rule is not reliable enough as a lock-sound detector with the phone in a pocket.
  The CNN must be trained on in-pocket lock melodies, including weak ones. Three crossings have no reference: two outward crossings at
23:53:30 and 00:01:45 because the microphone was off, and one (23:57:52) because no detector fired while the
microphone was off. Two inward crossings had only partial audio (0 and 9 s).

**Problems found in shadow logging and reporting (fixed after the test, shadow-only):**
1. **Melody rule too loose.** An 18-note tune heard at 00:17:48 during the ordinary period (1625…3813 Hz, 7
   frequencies) passed the 2.6 + 3.5 kHz signature check. The old report therefore showed an E false activation as
   "lock melody followed, lead 13.1 s". The user confirmed the door was not used at that time. A lock reference now also needs ≤ 6 notes and at most one frequency outside
   the lock's note set (2094 / 2625 / 3500 / 4188 Hz). Checked on every melody group of both feasibility sessions,
   every true lock melody is still accepted. The report re-checks melody rows of older logs and lists the excluded
   ones.
2. **Discarded dips not logged.** Dips that are too short or too long are now logged as `SHADOW_REJECTED`
   ("discarded before decision"). Replays of the two feasibility sessions log 3 and 7 such rows, all long dips.
3. **Audio coverage overstated.** "Audio captured, no lock melody" now requires audio for the whole 1–20 s after
   the trigger. Shorter coverage is reported as `PARTIAL audio (x of 19 s …)`.
4. **Notes matched to the wrong crossing.** Manual notes were matched to the last activation within 90 s, which for
   IN notes could be the previous OUT crossing. They are now matched only to what fired since the previous note. A
   per-direction summary table was added, plus a count of activations that no note followed within 90 s, for long
   everyday runs.
5. **Missing-melody cause invisible.** Other tone groups in captured audio are now logged as `TONE_GROUP`. These
   are diagnostic only and never used as references. They will show whether the 8 missed melodies were weak two-tone
   groups. The reference rule itself is unchanged until that data exists.

Re-summarised with the current report code (`ShadowLogReportTest`), the export gives the counts above. The excluded
tune is listed separately, so 7 accepted lock melodies remain.

**Conclusion.**
- E ∪ F met both criteria in this independent test: ≥ 80 % detected (18/20) and ≤ 2 false (2, both from the
  existing trigger).
- F alone repaired the departure gap: E detected 0/10 outward crossings, F 8/10.
- Limits:
  - Only one 0.73 h ordinary period. 0 false gives a 95 % upper bound of about 4 false activations per hour.
  - One phone, one door, one carrying position.
  - The test included handling the phone between crossings.
- Next step: a long everyday shadow run (several hours, with real departures and arrivals noted) to bound F's false
  rate. Only then should a combined trigger be built, as an opt-in strategy and not the default.

## 10. Second shadow test: two trips out of the building (2026-12-06 12:51–13:16)

Export `shadow_20261206_131652.zip`, kept local and not in Git; the log is cumulative, and this section uses only the
rows after 12:51:45. The production trigger E (door-frame, dip 8.5 µT, direction +1.29 µT) and the shadow detector
F (3 / 3 / 11 / 0.5 µT) were unchanged.

**Reconciling the notes.** There are 24 notes.
- 13:16:26 OUT is an **erroneous duplicate** of the IN crossing noted at 13:16:28; the user confirmed this, so the
  note is ignored.
- Between the notes "13:06:27 OUT" and "13:08:03 OUT", the sensor and audio evidence show an **IN crossing that was
  not noted**: keypad tones at 13:06:36, E onset at 13:06:42 confirmed as IN, and a lock melody at 13:06:51. It is
  counted as a crossing. A second OUT without an IN in between is impossible, and the user had no ordinary-activity
  period running.
- Result: **24 crossings at the home door, 12 OUT and 12 IN**, strictly alternating.

**Trips out of the building.** Wi-Fi times come from Android's own Wi-Fi log (`dumpsys wifi`), because the shadow log
does not record Wi-Fi.

| Trip | Home-door OUT | Wi-Fi lost | Building-door activations | Wi-Fi back (IP) | Home-door IN |
|---|---|---|---|---|---|
| 1 | 12:54:06 (F) | 12:55:00 | E 12:54:55, E 12:55:05, F OUT 12:55:15, E 12:56:13 | 12:57:04 | 12:56:51 (E) |
| 2 | 13:02:15 (F) | 13:03:09 | E 13:03:08, F OUT 13:03:18, E 13:04:15 | 13:05:13 | 13:04:52 (E) |

- Wi-Fi was lost **about 55 s after the home-door crossing**, at the building door. It came back **13 s and 21 s after
  the home-door IN crossing**, which is 6 s and 15 s after the lock melody. A Wi-Fi-triggered arrival would therefore
  start the microphone too late to hear the lock. This confirms that inward crossings must be detected by the
  magnetometer, as production already does.
- There was **no Wi-Fi drop** during the other 10 OUT/IN pairs, which stayed inside the building.
- The building-door activations are real crossings of another door, not of the home door.
  - Their magnetic reference level was 50.6–56.9 µT, against 38.1–40.5 µT at the home door. A level gate could
    separate the two doors on this data; this has not been tested.
  - 5 of the 7 happened while home Wi-Fi was disconnected. However, the home-door IN crossings of both trips also
    happened before Wi-Fi came back, so **Wi-Fi must not be used to suppress triggers**.
  - Only 2 of them started the real microphone (≈ 18 s each); the others came while it was already on.

**Detection at the home door:**

| Trigger | OUT (12) | IN (12) | All (24) | Direction | False at home (≈ 6.5 min between crossings) | Building-door activations |
|---|---|---|---|---|---|---|
| E existing | **0** | **12** | 12/24 | 12/12 | 0 | 5 |
| F shadow | **10** | 2 | 12/24 | 12/12 (0 UNCERTAIN) | 0 | 2 (OUT) |
| E ∪ F (hypothetical) | 10 | 12 | **22/24 (92 %)** | 22/22 | 0 | 5 after merging |

- **Both shadow tests together** (44 crossings): E detected 0/22 OUT and 22/22 IN, F 18/22 OUT, and E ∪ F 40/44
  (91 %), with every decisive direction correct.
- **At-home time is short.** No ordinary-activity period was marked. Time at home between crossings is estimated at
  ≈ 6.5 min (from 15 s after each IN to 10 s before the next OUT). Neither detector fired in that time, so this test
  adds almost nothing to the false-trigger estimate.
- **Missed OUT crossings:**
  - The OUT at ≈ 13:06:00 (lock melody 13:06:04) gave F a weak candidate: dip 3.6 µT, step +2.5, rebound 6.0.
  - The OUT before the 13:15:48 note produced only a dip of ≥ 7.1 µT lasting more than 2.5 s, which was discarded
    and is now logged as such. The user may have stopped in the doorway.
- **Margins are tighter than in the first test.** The weakest outward rebounds caught were 11.8, 12.6 and 12.7 µT,
  just above the 11 µT threshold; the first test's minimum was 13.9. Three outward dips were only 3.3–3.6 µT, close
  to the 3 µT gate. One non-crossing candidate on the way to the building door reached rebound 9.9 µT with
  step +5.9 µT.
- **F's arrivals:** 2/12. Rejected arrivals had steps of −1.6 to −3.0 µT or rebounds of 10.5–10.7 µT. E covers
  arrivals.

**Lock-melody references** (from captured audio only):
- **Coverage:** 18 of the 19 crossings whose audio was analysed have an accepted lock melody, against 7 of 15 in the
  first test.
- **The one miss (12:56:58):** a 7-note group (1656 + 2000 + 2625 + 3500 + 4188 Hz, confidence 0.95) was rejected
  only by the 6-note limit. A limit of 8 would accept it; this is noted, not changed.
- **Leads before the melody:** E 6.5–9.0 s (median 7.0 s, 9 IN crossings). F 3.2–4.2 s on OUT (median 3.45 s, 8
  crossings) and 1.9 / 3.6 s on IN.
- **No reference:** OUT crossings C1 and C7 (microphone off).
- **Logging bug:** the last three crossings (13:14:54–13:16:28) have no reference. `MonitoringEngine.stop()` stops
  the shadow monitor before the microphone, so the last microphone window is never analysed. This is shadow-only and
  not yet fixed: the fix is to stop the microphone and analyse its audio before stopping the monitor.
- **The 2.4 kHz chime:** a short ≈ 2375 Hz tone or melody (with 1.5–1.85 kHz) follows almost every crossing about
  1–3 s before the lock melody, in both directions. It is probably the lock's door-closed signal, not the unlock
  melody.

**Conclusion.**
- E ∪ F again met both criteria on the home door: 92 % detected, 0 false at home.
- F's departure detection held: 10/12 with the correct direction.
- Remaining issues:
  - The margins on shallow outward crossings are thin.
  - The building door triggers both detectors.
  - Real at-home negative time is still under one hour in total (0.73 h + ≈ 0.1 h).
- Still recommended before any production use: a long everyday run with real departures and arrivals.

## 11. Building entrance door (outermost door), 2026-12-06 19:57–20:00

Export `shadow_20261206_200015.zip` (local), rows after 19:57:42. The user crossed the building's outermost door and
made 5 notes: IN 19:58:06, OUT 19:58:47, IN 19:59:12, OUT 19:59:46, IN 20:00:05. The user's message mentions 3
crossings; the result below is the same either way.

| | Crossings caught |
|---|---|
| E existing | **0** (no activation at all) |
| F shadow | **0** (8 dips of 4.5–9.8 µT, all longer than 2.5 s and discarded) |
| E ∪ F | **0** |

- **Comparison with the earlier trips:** during the two trips of §10, E fired at the same door on all 4 crossings and
  F on the 2 outward ones. The user was walking briskly then (12–16 steps in 10 s). Here the user was slow or
  stationary (0–4 steps) and the dips lasted longer than 2.5 s.
- **Not caught consistently:** in total the combined trigger caught 4 of 9 building-door crossings, so this door is
  not detected reliably.
- **Why it can't be tuned yet:** shadow mode does not store the raw magnetometer signal, so a longer dip limit cannot
  be tested offline. A feasibility recording at that door would be needed.
- **It may not be wanted:** for a home-lock checker, building-door activations are unwanted microphone starts away
  from home, so not catching them is not necessarily a problem.

## 12. Raw magnetometer recordings of apartment-door crossings (Sensor Logger, 2026-12-06 11:42 pocket, 11:47 hand)

**Data.** `2026-12-06_11-42-28.zip` (pocket, 312 s) and `2026-12-06_11-47-47.zip` (hand, 133 s). Both are kept
local and not in Git.
- **Content:** calibrated and uncalibrated magnetometer at 100 Hz, plus an orientation quaternion. There are no
  annotations and no audio.
- **Replay:** `SensorLoggerReplayTest` (opt-in) feeds the calibrated magnetometer to the app's own detectors.
  - E: production settings, 8.5 µT / +1.29 µT.
  - F: shadow provisional settings, 3 / 3 / 11 / 0.5 µT.
  - Rate: 20 Hz, the rate the app actually receives (50 ms in the feasibility traces), and 100 Hz for comparison.

**Reference crossings,** read from the signal.
- **Signal:** |B| switches between ≈ 36–38 µT and ≈ 42–44 µT at every crossing, with a sharp dip.
  - Upward switches, with dips of 5–10 µT, are OUT, consistent with the shadow tests; downward switches, with dips of
    12–28 µT, are IN.
  - Both recordings start and end at the lower level, inside.
- **Count:** 12 alternating crossings in the pocket recording and 6 in the hand recording.
- **Independent direction check:** the heading from the orientation sensor before each crossing is about opposite
  for OUT and IN. In the pocket, OUT faced 216–256° and IN 81–125°, with one IN at 27°; in the hand, OUT 129–144°
  and IN 298–303°.
- **The stumble:** the user reported one stumble on an IN crossing. It is the pocket IN at 120.4 s, whose rotation
  rate was about twice that of every other crossing (95th percentile 278°/s against 87–170°/s, peak 533°/s).

**Results at 20 Hz (as on the phone):**

| Recording | E existing | F shadow | E ∪ F | Directions | Activations outside crossings |
|---|---|---|---|---|---|
| Pocket (12) | 6/12 (all 6 IN, 0/6 OUT) | **11/12** (6/6 OUT, 5/6 IN) | **12/12** | all correct | 0 |
| Hand (6) | 3/6 (3/3 IN, 0/3 OUT) | **5/6** (3/3 OUT, 2/3 IN) | **6/6** | all correct | 0 |

- **The stumble** (pocket IN at 120.4 s) was caught by both: E fired 0.5 s before the dip minimum with direction IN,
  and F decided IN at +3.7 s with rebound 18.6 µT.
- **Timing:** E fires 0.2–0.6 s before the dip minimum, on IN only. F decides 3.3–4.2 s after the dip minimum.
- **F's misses were both IN** (covered by E). The pocket IN at 71.4 s had a step of only −2.85 µT; the hand IN at
  117.3 s had a double dip, with step −13.0 µT and rebound 10.6 µT.
- **Margins in the hand are thin.** The 3 hand OUT crossings were caught with rebounds of only 11.2, 11.2 and
  11.9 µT, against the 11 µT threshold. At 100 Hz one fell to 10.9 µT and was rejected. Pocket OUT rebounds were
  12.4–15.0 µT.
- **No false-trigger information:** neither recording contains non-crossing candidates, since the user only turned
  around between crossings.

**Conclusion.**
- With the phone in the hand and in the pocket, including one stumble, the combined trigger caught all 18 crossings
  with correct directions. E alone again missed every OUT.
- F's rebound threshold of 11 µT is borderline for hand-held outward crossings. Lowering it would approach the
  strongest non-crossing candidates seen so far (9.5 µT at home, 9.9 µT in the corridor, §8–10).
- Any change to the threshold needs a long everyday recording with raw data to measure its false-trigger cost.

## 14. Door 2: Sensor Logger recordings (2026-12-06 15:11 pocket, 15:13 hand), replay only

**Recordings:** `2026-12-06_15-11-21.zip` (pocket, 124 s) and `2026-12-06_15-13-31.zip` (hand, 61 s).
- **Recorded on an iPhone 15 Pro, not the Pixel 7a.** The iOS calibrated magnetometer runs at 100 Hz.
- **The uncalibrated field reads 750–850 µT**, dominated by the phone's own magnets, so only the calibrated field is
  meaningful.
- **No annotations**, and the number and direction of crossings are not recorded.

**Signal:**
- **No door-frame dips:** |B| varies smoothly between 46 and 54 µT. There are no short dips deeper than 2.2 µT, against
  12 (pocket) and 5 (hand) dips deeper than 5 µT in the Door 1 Pixel recordings.
- **Continuous rotation:** the heading turns about 360° every 5–10 s, with no straight-walking stretches (Door 1 had
  13–23).
- **Not a constant sensor offset:** removing one does not remove the ≈ 6 µT swings.

**Replay of the frozen production `CombinedCrossingDetector`** (`SensorLoggerReplayTest`, 20 Hz and 100 Hz):
- **No crossing at all** in either recording: no event from the dip detector and none from the combined detector.
- The level-change detector logged 12 broad dips (≈ 5–6 µT, about every 10 s) in the pocket recording, each discarded
  as longer than 2.5 s. It logged nothing in the hand recording.

**Not established:** detection and direction accuracy. These need the true crossing count and directions. The
missing dip may come from Door 2's frame or from iOS's calibrated output; a Pixel recording at Door 2 would decide.
No thresholds were changed, and no everyday false-trigger rate can be drawn from these recordings.

## 13. Decision (2026-12-06): combined detector accepted for the apartment door

The user accepted the combined magnetometer detector for the apartment-door prototype, with both algorithms
unchanged:
- **Dip detector:** `MagneticFrameDetector`, calibrated 8.5 µT / +1.29 µT.
- **Level-change detector:** `MagneticStepCrossingDetector`, frozen at 3 / 3 / 11 / 0.5 µT.

It is the production detector `CombinedCrossingDetector` (strategy *Magnetometer door-frame crossing (dip + level
change)*). The merge rule is the evaluated "combined trigger" of §8–12:
- the dip detector's events pass through;
- the level-change detector adds a crossing only when the dip detector did not confirm it with a clear direction.

**Validation of the production class:** the raw Sensor Logger replay at 20 Hz gave 18/18 crossings, all directions
correct, no duplicate microphone starts (§12, `SensorLoggerReplayTest`).

**Not established:** the false-trigger rate during ordinary daily activity. Only 0.73 h plus about 0.1 h of marked
ordinary activity exists. A false crossing only starts the microphone; it cannot create a lock event. No Wi-Fi
filtering was added. No further sensor experiments are planned unless an integration test shows a functional
problem.
