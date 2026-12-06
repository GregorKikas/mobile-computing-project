# Build plan (deadline: end of 2026-12-06)

| # | Milestone | Status |
|---|---|---|
| P1 | Branch `feature/android-app`, JDK 21, Gradle project in `android/`, first APK | ✅ 2026-12-05 |
| P2 | Binary lock / not_lock audio collection (1–180 s, 16 kHz mono WAV, melody annotation, negative sources, ZIP) | ✅ built · ⏳ real recordings |
| P3 | Barometer feasibility screen + analysis + magnetometer fallback calibration | ✅ built · ⏳ door experiment |
| P4 | Foreground service, context engine, event state machine, history, debug | ✅ (verified on the Pixel 7a) |
| P5 | Python ML pipeline (validation, grouped training, evaluation, int8, export) | ✅ (smoke-run) |
| P6 | Train on real recordings, evaluate, quantise, integrate | ⏳ needs data |
| P7 | Final APK on the phone + demo guide | ✅ APK installed · ⏳ final model |

## Remaining schedule for 2026-12-06

1. **Morning (user, ~30 min):**
   - Door-sensor guided experiment (8 min), then *Apply recommended configuration*.
   - Optional: magnetometer segments.
2. **Morning (user, ~45–60 min):**
   - Record the demo dataset: ≥ 30 lock and ≥ 60 not_lock recordings (incl. ≥ 10 keypad and ≥ 10 unlock-melody clips; see MODEL_EVALUATION.md §7), in hand and pocket,
     over ≥3 sessions.
   - Export the ZIP.
3. **Midday (Claude, ~1 h):**
   - Pull the traces and the dataset, then validate.
   - Run training (grouped split), evaluation, int8 quantisation and export.
   - Rebuild and install the APK.
   - Fill in SENSOR_EVALUATION.md §5 and MODEL_EVALUATION.md.
4. **Afternoon (user + Claude):**
   - Real departure/arrival tests (≥3 each), threshold tuning and the demo rehearsal.
   - Commit after approval.

## Deliberately out of scope
Wi-Fi RSSI fingerprinting, a sensor-fusion ML model, the "Save door" walk-out, battery benchmarking, and
cross-door evaluation (needs a second door).
