"""Builds a shareable HearDeLock data package from the local (git-ignored) artifacts. Originals are never modified.

Contents (every artifact once; duplicates such as older exports, extracted copies and phone backups are left out):
  audio/pixel_door1/        latest Pixel export (all recordings + metadata.json); the exclusion list says which are not used
  audio/iphone_door2/       iPhone recordings resampled to 16 kHz (import_iphone.py) + metadata.json + import_report.json
  audio/iphone_original/    the original iPhone WAVs (22.05 kHz) as received, incl. the 10 unidentified "in hand/in pocket" files
  annotations/              exclusions, annotation sidecars and evaluation_history.json used by the final pipeline
  sensors/                  Sensor Logger magnetometer recordings (Door 1 Pixel, Door 2 iPhone), feasibility sessions, shadow logs
  results/                  evaluation reports and result JSONs (bin1, bin2, LOSO experiments, final combined E0/E3, Pixel benchmarks)
  models/                   final E0 (monitoring model) and E3 models (TFLite FP32/INT8 + Keras + metadata), bin2 TFLite models
  README.md, SHA256SUMS.txt

Privacy cleanup (in the copies only): the home Wi-Fi network name and signal strength are removed from the recording
metadata, and the "device id" in Sensor Logger Metadata.csv is blanked. The build FAILS if any original Wi-Fi network
name or device id is still present in any copied file. Timestamps are kept, because sessions are defined by them.

Usage: python -m src.export.build_dataset_package [--out ../data/heardelock_dataset_package_<date>] [--no-zip]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "ml" / "dataset" / "raw"
MODELS = ROOT / "ml" / "models"
DATA = ROOT / "data"
PIXEL = RAW / "heardelock_dataset_20261207_134029"
IPHONE = RAW / "iphone_door2_16k_20261207"
SIDECARS = ["exclusions_20261206_235403.json", "annotations_auto_20261206_200728.json", "annotations_subtypes_20261206_200728.json",
            "annotations_reviewed_20261207.json", "annotations_quality_20261206_235403.json", "evaluation_history.json"]
SENSORLOGGER = {"door1_pixel_pocket_2026-12-06_11-42-28": "2026-12-06_11-42-28.zip", "door1_pixel_hand_2026-12-06_11-47-47": "2026-12-06_11-47-47.zip",
                "door2_iphone_pocket_2026-12-06_15-11-21": "2026-12-06_15-11-21.zip", "door2_iphone_hand_2026-12-06_15-13-31": "2026-12-06_15-13-31.zip"}
FEASIBILITY = ["feasibility_20261205_211122_with_audio.zip", "feasibility_20261205_222713_with_audio.zip"]
SHADOW = ["shadow_20261206_004855.zip", "shadow_20261206_131652.zip", "shadow_20261206_200015.zip"]
IPHONE_ZIPS = ["door-audio-2026-12-07.zip", "hand-pocket-audio-2026-12-07.zip"]
RESULT_SKIP = {".npz", ".npy", ".log", ".keras", ".tflite"}
WIFI_KEYS = ("wifi_ssid", "wifi_rssi")


def secrets() -> set[str]:
    """Wi-Fi network names and Sensor Logger device ids present in the originals (must not appear in the package)."""
    s = set()
    for meta in RAW.rglob("metadata.json"):
        for r in json.loads(meta.read_text(encoding="utf-8")):
            v = (r.get("sensors") or {}).get("wifi_ssid")
            if v:
                s.add(v)
    for z in SENSORLOGGER.values():
        rows = list(csv.reader(io.StringIO(zipfile.ZipFile(DATA / z).read("Metadata.csv").decode("utf-8"))))
        i = rows[0].index("device id")
        s |= {r[i] for r in rows[1:] if len(r) > i and r[i]}
    return s


def clean_metadata(src: Path, dst: Path) -> int:
    rows = json.loads(src.read_text(encoding="utf-8")); n = 0
    for r in rows:
        sen = r.get("sensors") or {}
        for k in WIFI_KEYS:
            if k in sen:
                del sen[k]; n += 1
    dst.write_bytes(json.dumps(rows, indent=1, ensure_ascii=False).encode("utf-8"))
    return n


def copy_tree(src: Path, dst: Path, skip=lambda p: False):
    for f in sorted(src.rglob("*")):
        if f.is_file() and not skip(f):
            t = dst / f.relative_to(src); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)


def extract(zpath: Path, dst: Path, transform=None):
    with zipfile.ZipFile(zpath) as z:
        for i in z.infolist():
            if i.is_dir() or i.filename.startswith("/") or ".." in i.filename.split("/"):
                continue
            t = dst / i.filename; t.parent.mkdir(parents=True, exist_ok=True)
            b = z.read(i.filename)
            t.write_bytes(transform(i.filename, b) if transform else b)


def blank_device_id(name: str, b: bytes) -> bytes:
    if not name.endswith("Metadata.csv"):
        return b
    rows = list(csv.reader(io.StringIO(b.decode("utf-8"))))
    i = rows[0].index("device id")
    for r in rows[1:]:
        if len(r) > i:
            r[i] = "REMOVED"
    out = io.StringIO(); csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue().encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / f"heardelock_dataset_package_{datetime.date.today():%Y%m%d}"))
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; nothing is overwritten")
    banned = secrets()
    log = []
    # audio
    copy_tree(PIXEL, out / "audio" / "pixel_door1", skip=lambda f: f.name in ("metadata.json", "metadata.csv"))
    n = clean_metadata(PIXEL / "metadata.json", out / "audio" / "pixel_door1" / "metadata.json")
    log.append(f"Pixel export: Wi-Fi name/strength removed from {n} fields; metadata.csv omitted (same content as metadata.json)")
    copy_tree(IPHONE, out / "audio" / "iphone_door2")
    for z in IPHONE_ZIPS:
        extract(DATA / z, out / "audio" / "iphone_original" / z.removesuffix(".zip"))
    # annotations
    (out / "annotations").mkdir(parents=True)
    for s in SIDECARS:
        shutil.copy2(RAW / s, out / "annotations" / s)
    # sensors
    for name, z in SENSORLOGGER.items():
        extract(DATA / z, out / "sensors" / "sensorlogger" / name, blank_device_id)
    log.append("Sensor Logger: device id blanked in Metadata.csv")
    for z in FEASIBILITY:
        extract(DATA / z, out / "sensors" / "feasibility" / z.removesuffix(".zip"))
    for z in SHADOW:
        extract(DATA / z, out / "sensors" / "shadow_logs" / z.removesuffix(".zip"))
    # results (reports and JSONs; no audio-derived arrays, models or logs)
    for run in ("bin1", "bin2", "exp_loso_20261207", "final_combined_20261207"):
        copy_tree(MODELS / run, out / "results" / run, skip=lambda f: f.suffix in RESULT_SKIP or f.name.endswith(".crashed_oom_1.log"))
    # models
    for cfg in ("E0", "E3"):
        copy_tree(MODELS / "final_combined_20261207" / cfg, out / "models" / f"final_combined_{cfg}",
                  skip=lambda f: f.suffix not in (".tflite", ".keras") and f.name != "model_metadata.json")
    copy_tree(MODELS / "bin2", out / "models" / "bin2", skip=lambda f: f.suffix != ".tflite")
    # privacy check over every copied file (text and binary)
    leaks = [(str(f.relative_to(out)), s) for f in out.rglob("*") if f.is_file() for s in banned if s.encode() in f.read_bytes()]
    if leaks:
        raise SystemExit(f"PRIVACY CHECK FAILED: {leaks[:5]}")
    log.append(f"privacy check: none of {len(banned)} Wi-Fi names / device ids found in any file")
    write_readme(out, log)
    sums = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}" for f in sorted(out.rglob("*")) if f.is_file()]
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(sums) + "\n").encode("utf-8"))   # LF endings for sha256sum -c
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"package {out}: {len(sums)} files, {size / 1e6:.1f} MB"); print("\n".join(log))
    if not a.no_zip:
        zp = out.with_suffix(".zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    z.write(f, f"{out.name}/{f.relative_to(out).as_posix()}")
        print(f"zip {zp}: {zp.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(zp.read_bytes()).hexdigest()}")


def write_readme(out: Path, log: list[str]):
    from collections import Counter
    px = json.loads((out / "audio" / "pixel_door1" / "metadata.json").read_text(encoding="utf-8"))
    ip = json.loads((out / "audio" / "iphone_door2" / "metadata.json").read_text(encoding="utf-8"))
    excl = json.loads((out / "annotations" / "exclusions_20261206_235403.json").read_text(encoding="utf-8"))
    rep = json.loads((out / "audio" / "iphone_door2" / "import_report.json").read_text(encoding="utf-8"))
    c = lambda rows: ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["label"] for r in rows).items()))
    dur = lambda rows: sum(r.get("duration_s") or 0 for r in rows) / 60
    L = f"""# HearDeLock data package ({datetime.date.today():%Y-%m-%d})

Data collected for the HearDeLock project (context-triggered detection of an electronic door-lock melody on a phone).
Shared privately; not for redistribution. Built by `ml/src/export/build_dataset_package.py`; originals are unchanged.

## Contents
| Folder | What |
|---|---|
| `audio/pixel_door1/` | Google Pixel 7a recordings at Door 1, 16 kHz mono 16-bit WAV, `clips/<original label>/`; {len(px)} recordings ({c(px)}), {dur(px):.1f} min. `metadata.json`: one row per recording (label, negative subtype, phone position, session, timestamps, melody interval, sensor snapshot). |
| `audio/iphone_door2/` | iPhone recordings at Door 2, resampled 22.05 → 16 kHz (polyphase), recordings > 180 s split into non-overlapping pieces; {len(ip)} rows ({c(ip)}), {dur(ip):.1f} min. Labels from the folder names (`import_report.json`). |
| `audio/iphone_original/` | The original iPhone WAVs as received (22.05 kHz), including {len(rep['skipped'])} "in hand"/"in pocket" files whose content is NOT identified (no lock melody of either door; a ≈ 2375 Hz double beep): not labelled, not used. |
| `annotations/` | `exclusions_20261206_235403.json` ({len(excl)} Pixel recordings not used: 1 lock clip without a melody, 10 silenced by Android), melody/ambiguous-region sidecars (apply in this order: `auto`, `subtypes`, `reviewed`, `quality`), `evaluation_history.json` (sessions already used as test sets). Keys are paths inside `audio/pixel_door1/`. |
| `sensors/sensorlogger/` | Raw magnetometer + orientation recordings of door crossings (Sensor Logger, 100 Hz): Door 1 on the Pixel (pocket, hand), Door 2 on an iPhone (pocket, hand). No crossing annotations. |
| `sensors/feasibility/` | The two automatic door-sensor feasibility sessions (sensor traces + calibration audio), 2026-12-05. |
| `sensors/shadow_logs/` | Shadow-mode detector logs (2026-12-06). |
| `results/` | Evaluation reports and result JSONs: `bin1`, `bin2`, leave-one-session-out experiments E0–E7 (`exp_loso_20261207/report.md`), final combined E0 vs E3 (`final_combined_20261207/report.md`), Pixel 7a benchmarks (`device_benchmark_pixel7a.json`). |
| `models/` | `final_combined_E0` (the app's monitoring model: `model_int8.tflite`), `final_combined_E3`, `bin2`; TFLite FP32/INT8 (+ Keras for E0/E3) with `model_metadata.json` (class order lock/not_lock, decision rule, feature spec). |

## Labels
Binary task: does a 1 s window contain the locking melody? `lock` / `not_lock`. Original labels are kept and mapped at
load time: lock → lock; door_open, door_close, other, not_lock → not_lock. Negative subtypes (keypad, background,
door_open, door_close, unspecified) are metadata only. Lock recordings carry the melody interval (`melody_start_s`,
`melody_end_s`, reviewed; sidecars override metadata). Windows straddling a melody, Android-silenced zero tails and
cut-off melodies are ambiguous and excluded from training.

## Sessions and evaluation
Sessions = recordings of one device less than 30 min apart. Splits must keep sessions together.
`evaluation_history.json` lists the sessions already used as test sets (2026-12-06 23:22–23:54 and the 2026-12-07
10:42–13:27 Pixel sessions + 12:48 iPhone background): they are not independent test data any more.

## Known limitations
- One Pixel 7a and one iPhone; Door 2 audio exists only from the iPhone (one session); levels differ by ≈ 24–32 dB
  between the devices (not normalised).
- Door 2 lock melody intervals come from the tone rule (checked against the note sequence), not drawn by hand.
- Few hand-held lock recordings in recent sessions; no unlock-only recordings (the unlock melody occurs inside the keypad recordings).
- 10 Pixel recordings were silenced by Android (exact-zero sections) and are excluded; 17 older pocket clips have short
  exact-zero tails marked in the quality sidecar.

## Privacy cleanup (applied to the copies)
""" + "\n".join(f"- {x}" for x in log) + """
- Timestamps, recording times and phone positions are kept (sessions depend on them). Audio is unedited and may contain
  background speech or household sounds.

## Integrity
`SHA256SUMS.txt` lists every file (`sha256sum -c SHA256SUMS.txt`).
"""
    (out / "README.md").write_bytes(L.encode("utf-8"))


if __name__ == "__main__":
    main()
