# Sensor evaluation (door-event trigger)

Status: **method and tooling complete; the physical experiment at the real entrance door has NOT been run
yet.** No sensor accuracy is claimed. Fill in section 5 after the experiment.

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

## 3. Feasibility experiment (app: *Door sensor* tab)

The guided protocol records into one trace:
1. 45 s baseline
2. 5 entrance open/close cycles
3. 60 s walking
4. 60 s standing/sitting
5. 2–3 interior-door cycles

The trace contains raw pressure, the magnetic field (x, y, z, |B|), step events, Wi-Fi state, protocol phases and
manual markers. The markers are *Mark Entrance Opening*, *Mark Entrance Closing*, *Mark Normal Activity* and
*Interior door*. **The microphone is never used here.**

The trace is saved as CSV to `Android/data/com.heardelock/files/traces/` with an auto-generated `_report.md` next to
it. Pull it with `adb pull /sdcard/Android/data/com.heardelock/files/traces/`. For plots, run
`python -m src.sensors.analyze_trace <trace.csv>`.

### Decision criteria (`FeasibilityAnalyzer.kt`)

Each feature F (|rate|, |Δ|, 3 s std; |B| deviation for the magnetometer) is evaluated as follows:
- e_k is the k-th largest entrance-opening peak in [−2 s, +6 s] of the marker, with k = ⌈0.8·n⌉ (4 of 5).
- negMax is the largest F during baseline, walking, standing/sitting and interior doors, excluding
  [−5 s, +10 s] around entrance markers.
- **ratio** = e_k / negMax; **CV** = std/mean of the entrance peaks.

| Verdict | Rule |
|---|---|
| SUITABLE | n ≥ 3, ratio ≥ 1.5, CV ≤ 0.6 |
| MARGINAL | n ≥ 3, ratio ≥ 1.0 |
| UNSUITABLE | otherwise |
| INSUFFICIENT_DATA | n < 3 or no negative segments |

The recommended threshold is √(e_k · negMax). The report also lists:
- opening vs closing peaks
- recovery time after closing
- variability across trials
- detector onsets outside entrance windows, i.e. first false-event observations

**Five cycles are a feasibility check, not an accuracy evaluation.**

### Magnetometer fallback calibration (`MagneticCalibration.kt`)

Record segments in this order: door closed → opening → open → closing (≈5×), then away from the door. The
calibration computes:
- noise = pooled |B| std over the closed and away segments
- peak deviation per opening/closing segment
- **distinct** if the median peak ≥ max(4·noise, 3 µT)
- threshold = max(3·noise, 0.5·median peak); never a universal value
- a "near-door vs away" difference, reported as a possible arrival-approach cue

## 4. Configuration comparison (`ReplayEvaluator.kt`, run on the same trace)

| Config | Rule |
|---|---|
| A | Barometer onsets |
| B | Magnetometer onsets |
| C | Barometer + Wi-Fi: when Wi-Fi has been definitely disconnected for >3 min, only confirmed openings count. Wi-Fi never suppresses a clear event. |
| D | Magnetometer onsets with a step in [−10 s, +2 s] |

The metrics, computed against the `ENTRANCE_OPEN` markers (match window [−3 s, +5 s]), are:
- detected / missed
- false activations, including those caused by interior doors
- false activations per hour
- median detection latency
- microphone activation latency = detection latency + the measured `AudioRecord` start latency, which the app
  stores after each real trigger

## 5. Results

| Item | Result |
|---|---|
| Sensors present on the Pixel 7a (Android 17) | Pressure ICP20100 (InvenSense) ✓, magnetometer MMC56X3X (MEMSIC) ✓, step detector ✓ — verified via `dumpsys sensorservice` |
| Live barometer and magnetometer in the app | ✓ (e.g. 996.92 hPa, 40.1 µT while armed) |
| Entrance-door feasibility (5 cycles) | **NOT YET RUN — requires the user at the door** |
| Recommended strategy | Pending the experiment |
| A–D comparison | Pending the experiment |

The detector rules are unit-tested on synthetic signals (`DoorDetectorTest`). These tests check the logic only and
say nothing about real-world accuracy.

## 6. Arrival-detection limitations (separate from departure)

The keypad unlock melody usually plays **before** the door opens, so a barometer trigger at door opening is
normally too late to capture it. The arrival path therefore works as follows:
1. **Home Wi-Fi reconnection** after ≥60 s away starts a 3-minute arrival listening window. This is a candidate,
   not proof of being at the door.
2. A door-opening trigger while Wi-Fi is known to be disconnected is classed as an arrival.
3. *Monitor arrival* (in the app and the notification) is a manual fallback.

If no unlock sound is captured, the event is logged as **ARRIVAL NOT VERIFIED** with the note "the unlock melody may
have played before the microphone started". An unlock event is never invented. The Wi-Fi reconnection delay on
arrival has not been measured yet.
