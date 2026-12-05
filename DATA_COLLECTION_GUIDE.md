# Data collection guide

## What to record (Collect tab)

Every clip is **exactly 3 s, 16 kHz, mono, 16-bit PCM WAV**. The app stores it with the label, timestamp, door ID,
phone position, a session ID and a sensor snapshot (pressure, |B|, Wi-Fi, walking).

| Class | Demo target | How |
|---|---|---|
| `lock` | 10 | Close the door so the lock plays its **locking melody**. Start recording with a 1 s delay so the melody starts ~1 s into the clip. |
| `unlock` | 10 | Enter the code from outside and record the **unlocking melody**. |
| `door_open` | 10 | Open the door (handle, hinge, seal release) without the lock melody in the clip. |
| `door_close` | 10 | Close the door (slam/latch). If your lock auto-locks immediately, use the 0 s delay and stop before the melody. Otherwise record `door_close` and `lock` as separate clips. |
| `other` | 20 | **Hard negatives**: lift chime, microwave/washing-machine melodies, phone ringtones, keys jingling, footsteps, talking, TV, a neighbour's door if possible. |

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
