# Demonstration guide

Device: Google Pixel 7a (Android 17). Install `android/app/build/outputs/apk/release/app-release.apk`:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r android\app\build\outputs\apk\release\app-release.apk
```

## 0. Setup (once)
1. Open **HearDeLock → Settings → Request permissions**. Allow precise location *while using the app*,
   microphone, notifications and physical activity.
2. **Settings → Home Wi-Fi → Use current network** (while at home).
3. **Door sensor → Start guided experiment**. Follow the phases (baseline → 5 entrance cycles → walking →
   standing/sitting → interior doors), tapping the markers. When it finishes, read the report and press
   **Apply recommended configuration**. This selects the barometer, the magnetometer, or "Wi-Fi only", based on
   the evidence.

## 1. Show context-triggered sensing (no model needed)
1. **Home → Start Monitoring.** Point out: Monitoring ARMED · Foreground service running · **Microphone off** ·
   Door-event state BASELINE. The notification says "Armed — microphone off".
2. **Debug tab**: the live pressure graph, actual sample rate, detector state and Wi-Fi state.
3. Walk to the entrance and open the door. When the pressure onset fires, the microphone switches **ON** at the
   start of the opening. The Home and notification text show the reason ("Door-opening onset (barometer)"), and
   Android's green microphone indicator appears.
4. Without a model, the Debug log shows "Onset window analysed — MODEL NOT AVAILABLE". No fake predictions
   appear.
5. After 3 minutes at most, the microphone switches off, and History shows the outcome:
   "Door trigger — no door sound heard" or "Departure not verified".

## 2. With a trained model (after data collection)
1. Leave through the entrance door and let the lock auto-lock. History shows **Door closed → Lock sound detected**
   with confidence and class probabilities (tap the entry).
2. Close the door and keep the lock from locking (manual mode). After 10 s, a high-priority notification reads
   **"Door closed — no lock sound detected"**.
3. **Arrival:** come back so home Wi-Fi reconnects (or tap **Monitor arrival** in the notification) and type the
   code and come in. The app ignores the unlock melody and keypad tones (they are `other`) and logs **Door closed →
   Lock sound detected** when the door locks behind you, or **Arrival — no lock sound heard**.
4. **Debug → Run 1000-inference benchmark** shows the on-device median and p95 latency.

## 3. Talking points
- **Two tiers:** the microphone runs only after a door trigger and never longer than 3 minutes. Nothing is stored
  during monitoring; only the Collect tab writes WAV files.
- **Honest outputs:** "Lock *sound* detected", "not verified" states, and MODEL NOT AVAILABLE.
- **Measured on this phone:**
  - the background microphone start works on Android 17
  - the screen-off sensors keep running
  - the int8 CNN takes 1.73 ms median per inference
  - Kotlin and Python features are identical (max diff 1e-6)

## Troubleshooting
| Symptom | Fix |
|---|---|
| Home Wi-Fi "network name unknown" | Grant precise location and turn on Location services |
| Start Monitoring does nothing | Microphone permission denied → Settings → Open app settings |
| Too many false triggers | Re-run the Door sensor experiment; consider the magnetometer strategy |
| Collect button disabled | Stop monitoring first (the microphone is in use) |
