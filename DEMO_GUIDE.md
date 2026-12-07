# Demonstration guide

Device: Google Pixel 7a (Android 17). Install `android/app/build/outputs/apk/release/app-release.apk` **as an update**
(`-r` keeps all app data; never uninstall the app on the phone):

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r android\app\build\outputs\apk\release\app-release.apk
```

The build must include the experiment assets: run `ml/src/export/export_experiment.py` before building. They hold
the evaluated FP32 and INT8 models and their results. The Experiments screen uses them; monitoring does not.

## 0. Setup (once)
1. **Settings → Request permissions.** Allow precise location *while using the app*, the microphone and
   notifications. Physical activity is optional (walking context only).
2. **Settings → Home Wi-Fi → Use current network** (while at home). Wi-Fi is context only.
3. **Settings → Door sensor:** *Combined magnetic doorway-crossing detector (dip + level change)*, the only option.
   Check "Dip detector: calibrated" (dip and direction thresholds from the Door sensor tab) and "Level-change detector:
   fixed". Do not tap *Reset calibration*.

## 1. Requirement 1: sensing and collection
1. **Home → Start Monitoring.** Point out the separate states: Monitoring ARMED, foreground service running,
   **Microphone off**, door state BASELINE.
2. Walk out through the apartment door with the phone in your pocket:
   - the crossing (OUT) switches the microphone **ON** with a reason;
   - Android's green microphone indicator appears.
3. Walk back in: the IN crossing also starts the microphone, with no Wi-Fi or button needed.
4. **No monitoring model is installed**, so after at most 3 minutes History shows **Verification unavailable —
   MODEL NOT AVAILABLE**. No prediction is ever simulated.
5. **Collect tab:** choose `lock` or `not_lock` (with a negative source such as *keypad*), then **Record**, and
   **Stop** whenever you like (up to 180 s). Recording runs in a microphone foreground service, so you may lock the
   phone; stop it in the app or from the notification. In the review step:
   - the waveform and log-mel spectrogram are shown;
   - for `lock`, the proposed melody interval is shaded; confirm or adjust it, then save.

   The dataset card shows counts, durations and the negative-source distribution.

## 2. Requirements 2, 4 and 5: Experiments tab
1. **A. Sensor:** **Start live demo** shows the field strength. Walk through the door: the orange line is the
   onset and the green line the confirmed crossing, IN or OUT. The list shows which detector decided. No
   microphone is used.
2. **B. Audio:** pick a recording to see its waveform, its log-mel spectrogram (the model's input) and its expected
   label, with the melody shaded.
3. **C. Classification:** choose FP32 or INT8, then **Classify selected recording**. You see:
   - p(lock) for every 1 s window, the 0.70 threshold, and the lock event (red);
   - the delay from the melody start;
   - for a negative recording, "correct: no lock event".

   Without the experiment model, the screen shows **UNAVAILABLE**.
4. **D. Evaluation:**
   - the model-selection table (cross-validation);
   - held-out accuracy, precision, recall, F1 and macro-F1;
   - the confusion matrix and false positives per negative source;
   - complete-session results.
5. **E. Optimisation (requirement 3 + 5):** FP32 vs INT8 size (−72 %), accuracy, precision, recall and F1 on the same
   held-out windows, and both confusion matrices.
   - **Run on-device benchmark** measures Pixel 7a inference, preprocessing and total latency (median and p95,
     20 warm-up runs, 300 timed runs).
   - Desktop latency is labelled "NOT phone".

## 3. With the monitoring model (E0 INT8, approved 2026-12-07)
The build now contains the monitoring model E0 (lock event: p(lock) ≥ 0.50 in one window).

**Evidence:**
- **Door 1 / Pixel:** final test 11/11 pocket locks, 3 false lock events in 33.5 min of negative audio.
- **Door 2:** lock detection is not independently validated. Present it as experimental.

**Note:** the Experiments tab shows E0:
- **D:** the full final test.
- **E:** FP32 vs INT8.
- **F:** the measured Pixel 7a benchmark, on a separate 200-window latency subset that is not the accuracy result.

Then:
1. Leave and let the door auto-lock. The lock event stops the microphone, and History shows **Lock sound detected**
   with p(lock) and the number of windows.
2. Leave without the door locking. After 3 minutes, a high-priority alert reads **Lock sound not detected within the
   observation period**.
3. Come in (keypad, unlock melody): those sounds are `not_lock` and do not end the recording. The lock melody behind
   you gives *Lock sound detected*; otherwise you get *Arrival — no lock sound heard*.

## 4. Talking points
- **Sensing and recognition are separate:** the magnetometer decides when to listen and the crossing direction; the
  binary model only answers "lock melody or not".
- **Honest outputs:** it is a lock *sound*, never "door locked"; a `not_lock` result never claims the door is unlocked;
  there is *Verification unavailable* and MODEL NOT AVAILABLE; and the experimental model is kept away from
  monitoring.
- **Measured on this phone:** INT8 inference median 1.77 ms vs FP32 3.09 ms, and on-device p(lock) equals Python. On
  the held-out data both models are equally accurate, but there are only 3 positive test windows
  (MODEL_EVALUATION.md).
- **Screen off / locked:** both microphone uses run in microphone foreground services started from a visible tap.
  Monitoring is armed for hours with the microphone off and opens it only after a crossing. If Android ever silences
  the capture, the app says so: Collect refuses to save, and monitoring reports *Verification unavailable*.
- **Privacy:** no continuous recording; the microphone runs at most 3 minutes after a crossing, and nothing is stored
  during monitoring.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Home Wi-Fi "network name unknown" | Grant precise location and turn on Location services |
| Start Monitoring does nothing | Microphone permission denied → Settings → Open app settings |
| Experiments shows "No experiment results are packaged" | Run `export_experiment.py`, rebuild and reinstall with `install -r` |
| Collect button disabled | Stop monitoring first (the microphone is in use) |
