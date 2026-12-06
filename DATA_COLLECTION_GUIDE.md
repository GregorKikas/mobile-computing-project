# Data collection guide

There are two separate collections. They never mix.

| | Door-sensor feasibility experiment | CNN audio dataset |
|---|---|---|
| Tab | *Door sensor* | *Collect* |
| Purpose | Decide which sensor triggers the microphone | Train the 4-class sound CNN |
| Audio | One continuous calibration recording per session, **private storage**, deletable | Labelled 3 s clips |
| Used for CNN training | **Never** | Yes |

## A. Door-sensor feasibility experiment (≈7.5 min, phone in pocket, no buttons)

1. Grant the permissions when asked. Physical activity is needed for the steps; precise location is needed for the
   Wi-Fi name. Stop monitoring if it is armed.
2. **Door sensor → tick "I understand that calibration audio will be recorded" → Start automatic experiment →
   Start recording.**
3. When the screen says so, put the phone in your **normal pocket** and leave it there until the 3 final buzzes.
   Follow the vibration cues:
   - **1 long buzz** = a new stage begins
     - baseline: stand near the door
     - walking: walk around the home
     - standing & sitting: stand, sit, move
   - **2 short buzzes** = do **one** door cycle now
     - entrance stage (6 cycles, alternating): **odd cycles step OUT**, close the door and let it lock;
       **even cycles come back IN** (enter your code), close it and let it lock. You finish inside.
     - interior stage: open and close an interior door
   - **3 buzzes** = finished
4. Take the phone out. The analysis runs automatically (about 10–30 s). Read the **recommendation** and the
   report, then tap **Apply Recommended Configuration**.
5. Tips:
   - Keep other noise low during the entrance stage (no TV or music), because the reference is acoustic.
   - Close the door as you normally would.
   - If the report says *INCONCLUSIVE*, repeat the experiment in a quieter moment.
6. **Export:** in *Sessions*, tap **Export (no audio)**, or **Export + audio** if you want me to inspect the
   acoustic references. The ZIP goes to `Android/data/com.heardelock/files/exports/feasibility_<session>.zip`.
   With the phone plugged in:
   ```powershell
   $adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
   & $adb pull /sdcard/Android/data/com.heardelock/files/exports/ ml/dataset/feasibility
   ```
   `ml/dataset/feasibility/` is git-ignored. Plot a trace with
   `python -m src.sensors.analyze_trace <session>/trace.csv`.
7. **Privacy:** tap **Delete audio** after the analysis, or **Delete session** to remove everything.
8. **Analysis options:** *Exclude the interior-door stage* and *Entrance cycles alternated out/in* (automatic for new
   sessions). Change them, then tap **Analyse** again.
9. **Import:** *Import exported session (ZIP)* restores an exported session, for example after a reinstall, so it can
   be re-analysed and applied.

## C. Shadow-mode test (experimental, about 1 hour)

Shadow mode logs what the experimental "dip + persistent level change" detector would do. It never starts the
microphone and never changes events, alerts or production settings.

1. **Set up (Home tab).**
   - Check that *Sensors & context → Strategy* is still *Magnetometer door-frame crossing*.
   - In *Shadow mode (experimental)*, leave the thresholds at 3 / 3 / 11 / 0.5 µT and switch **Shadow logging** on.
   - Tap **Start Monitoring**. The orange banner appears, *Status* reads **LOGGING**, and the notification says
     "EXPERIMENTAL shadow logging ON".
2. **Real door crossings (about 15 min).** Phone in your usual pocket. Do 6–10 ordinary crossings, alternating:
   - leave, close the door and let it lock;
   - come back in, close the door and let it lock.

   Wait at least a minute between crossings and don't touch the phone around the door. Optionally, about 10 s after
   the lock melody, while standing still, tap **I just went OUT** or **I just came IN**. A note is matched with
   whatever fired since the previous note, so it does not need to be immediate. Note each crossing before the next
   one, and keep the phone in the pocket until a few seconds after the door has locked.
3. **Ordinary activity (45–60 min).**
   - Away from the door, tap **Start ordinary-activity period (no door crossings)**.
   - Then live normally: walk around, sit, stand, kitchen, sofa, interior doors.
   - Do **not** use the entrance door. If you must, tap *End ordinary-activity period* first and start it again
     afterwards.
4. **Finish.**
   - Tap **End ordinary-activity period**, then **View report**, then **Export log** (ZIP in
     `Android/data/com.heardelock/files/exports/shadow_<time>.zip`; no audio inside).
   - Switch shadow logging off with the switch, the banner's **STOP** or the notification's **Stop shadow log**.
   - Stop monitoring if you wish.

## D. Long everyday shadow run (experimental, several hours)

Purpose: bound the experimental detector's false-trigger rate in real life. In §C there was only 0.73 h of ordinary
activity.

1. Set up as in §C step 1. Keep the phone in your usual pocket all day.
2. After every real use of the entrance door, tap **I just went OUT** or **I just came IN** once you are settled,
   within about a minute.
   - Activations that no note follows within 90 s are reported as "not followed by a crossing note".
   - These count as false only if every real crossing was noted, so don't skip notes.
3. Optionally mark long stretches at home as ordinary-activity periods. End a period before you use the door.
4. In the evening: **View report**, then **Export log**, then switch shadow logging off.

## B. CNN audio dataset

## What to record (Collect tab)

Every clip is **exactly 3 s, 16 kHz, mono, 16-bit PCM WAV**. The app stores it with the label, timestamp, door ID,
phone position, a session ID and a sensor snapshot (pressure, |B|, Wi-Fi, walking).

| Class | Demo target | How |
|---|---|---|
| `lock` | 10 | Close the door so the lock plays its **locking melody**. Start recording with a 1 s delay so the melody starts ~1 s into the clip. |
| `door_open` | 10 | Open the door (handle, hinge, seal release) without the lock melody in the clip. |
| `door_close` | 10 | Close the door (slam/latch). If your lock auto-locks immediately, use the 0 s delay and stop before the melody. Otherwise record `door_close` and `lock` as separate clips. |
| `other` | 30 | **Negatives**, including **at least 10 unlock melodies and keypad-tone sequences**: type the code from outside, and record the unlocking melody and the keypad tones as `other`. Add other hard negatives: lift chime, microwave or washing-machine melodies, phone ringtones, keys jingling, footsteps, talking, TV, and a neighbour's door if possible. |

There is **no `unlock` class** (removed 2026-12-06); the app only needs to recognise the lock sound. Unlock melodies
and keypad tones are recorded as `other` so that the model learns not to mistake them for the lock. Any old clips
labelled `unlock` are kept unchanged and excluded from training (see MODEL_DEVELOPMENT.md).

These are **preliminary demo targets, not a sufficient research dataset.** The proposal's research targets are:
- 2 doors
- ≥30 clips per class per door
- ≥1 h of negatives
- ≥10 real departure/arrival traces

## Protocol

1. Set **Door ID** (`door_A` = your entrance, `door_B` = the second door) and the **phone position** (hand, pocket or
   bag) **before** each batch. The session ID groups the clips for leakage-free splits. Changing the door or the
   position starts a new group.
2. Record each class in **both positions**, hand and pocket. Pocket recordings are what the phone actually hears
   when leaving.
3. Vary the conditions across sessions: time of day, door speed, standing distance (0.5–2 m) and background noise.
4. Make **at least 3 sessions**, for example on different occasions. With fewer, the trainer falls back to a
   clip-level split and labels every result as OPTIMISTIC.
5. After each clip, use **Play** to check it. **Delete** wrong or empty clips straight away.
6. Stop monitoring first: the Collect tab cannot record while monitoring holds the microphone.

## Export and transfer

**Export ZIP + metadata** writes `heardelock_dataset_<stamp>.zip`, containing `clips/<label>/*.wav`,
`metadata.json` and `metadata.csv`, to `Android/data/com.heardelock/files/exports/` and opens the share sheet.
To copy it over USB:

```powershell
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $adb pull /sdcard/Android/data/com.heardelock/files/exports/ ml/dataset/exports
Expand-Archive ml\dataset\exports\exports\heardelock_dataset_<stamp>.zip ml\dataset\raw\<stamp>
cd ml; .venv\Scripts\python -m src.dataset.validate --root dataset/raw
```

The validator checks the sample rate, mono, PCM-16, the exact 3 s duration, labels, corrupt or missing files,
duplicates, class balance and session coverage.

## Privacy

Clips can contain speech. They are stored only in the app's private external folder and in `ml/dataset/raw/`, which
is git-ignored. Ordinary monitoring never writes audio to disk.
