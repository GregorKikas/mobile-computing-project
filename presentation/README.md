# HearDeLock presentation

- `dist/HearDeLock.html`: the deck (self-contained, works offline). Open in Chrome, press **F** for full screen; arrow keys, space or click step through the animations.
- `dist/HearDeLock.pdf`: static backup, every slide fully built.
- `SCRIPT.txt`: speaker script with `[click]` cues, speaker split, timings and likely questions.
- `src/deck.html`: source. Rebuild with `python3 build.py` (add `--render` for PNGs + PDF; needs Chromium).

Numbers come from `SENSOR_EVALUATION.md`, `MODEL_EVALUATION.md`, `TEST_RESULTS.md` and, for slides 14–15, the one-shot exploration in PR #1 (Exp 9–10, unpushed results) (`ml/reports/oneshot/REPORT.md`). The magnetometer trace, sensor streams and spectrogram are labelled sketches, not raw recordings.
