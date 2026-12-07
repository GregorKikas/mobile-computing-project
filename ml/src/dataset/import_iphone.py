"""Imports folder-labelled iPhone recordings (Voice-Memo-style WAV, 22.05 kHz) into the app's dataset format.

The originals are never modified. Each WAV is resampled to 16 kHz mono PCM16 with a polyphase anti-aliasing filter
(scipy.signal.resample_poly, 320/441). This is proper resampling, not a header change, and the level is kept as recorded.
A metadata.json is written in the same format as the Pixel app's export, so dataset/labels.py loads it unchanged.

Folder -> original label (mapped to the binary classes by labels.py, never relabelled later):
  "locking sound"    -> lock      melody interval from the tone rule (auto_tone_v1); recordings without exactly one
                                  lock-melody group are SKIPPED (needs manual annotation)
  "opening the door" -> door_open negative_subtype "keypad" (keypad beeps followed by the unlock melody)
  "door sounds"      -> other     (door handling / open / close sounds; not separated)
  "background noise" -> not_lock  negative_subtype "background"
  anything else      -> SKIPPED and reported (e.g. "in hand" / "in pocket": content not identified)

Recordings longer than 180 s (the app's maximum, one monitoring episode) are split into consecutive, NON-overlapping
pieces of at most 180 s (pieces shorter than 1 s are dropped). Each piece is a separate dataset row that records its
source file and offset, so no audio is counted twice.
Timestamps come from the file names (YYYYMMDD-HHMMSS, local time); the session is assigned later from them.

Usage: python -m src.dataset.import_iphone --src <folder> [--src <folder>] --out dataset/raw/<name> --door door_B
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

FOLDERS = {
    "locking sound": ("lock", None, ["lock_melody"]),
    "opening the door": ("door_open", "keypad", ["keypad_beeps", "unlock_melody", "door_open"]),
    "door sounds": ("other", None, ["door_sounds"]),
    "background noise": ("not_lock", "background", ["background"]),
}


MAX_SAMPLES = 180 * 16000


def read_pcm16(path: Path) -> tuple[np.ndarray, int]:
    b = path.read_bytes(); pos = 12; fmt = None
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE", path
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", b[pos + 8:pos + 24])
        elif cid == b"data":
            tag, ch, sr, _, _, bits = fmt
            assert tag == 1 and bits == 16, f"{path}: unsupported format {fmt}"
            x = np.frombuffer(b[pos + 8:pos + 8 + size], "<i2").astype(np.float64).reshape(-1, ch).mean(1) / 32768.0
            return x, sr
        pos += 8 + size + (size & 1)
    raise ValueError(f"{path}: no data chunk")


def main():
    from src.dataset.annotate_lock import SOURCE, lock_melodies
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--door", default="door_B"); ap.add_argument("--device", default="iPhone (Voice Memo WAV, 22.05 kHz)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new output folder (nothing is overwritten)")
    rows, skipped = [], []
    for src in a.src:
        for f in sorted(Path(src).rglob("*.wav")):
            folder = f.parent.name
            if folder not in FOLDERS:
                skipped.append({"file": str(f.relative_to(Path(src).parent)), "reason": f"folder '{folder}' has no defined label (content not identified)"}); continue
            label, sub, content = FOLDERS[folder]
            x, sr = read_pcm16(f)
            y = resample_poly(x, 16000, sr) if sr != 16000 else x
            clipped = int(np.sum(np.abs(y) >= 32767 / 32768))
            y16 = np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)
            mel = None
            if label == "lock":
                groups = lock_melodies(y16.astype(np.float32) / 32768)
                if len(groups) != 1:
                    skipped.append({"file": str(f.relative_to(Path(src).parent)), "reason": f"locking sound with {len(groups)} lock-melody groups: needs manual annotation"}); continue
                mel = groups[0]
            t = datetime.datetime.strptime(f.stem, "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone(datetime.timedelta(hours=9)))
            base_id = hashlib.md5(f.read_bytes()).hexdigest()[:8]
            pieces = [(0, len(y16))] if len(y16) <= MAX_SAMPLES else                 [(o, min(o + MAX_SAMPLES, len(y16))) for o in range(0, len(y16), MAX_SAMPLES) if min(o + MAX_SAMPLES, len(y16)) - o >= 16000]
            for k, (o, e) in enumerate(pieces):
                rid = base_id if len(pieces) == 1 else f"{base_id}p{k}"
                rel = f"clips/{label}/{label}_{a.door}_iphone_{f.stem.replace('-', '_')}_{rid}.wav"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                wavfile.write(out / rel, 16000, y16[o:e])
                ts = t + datetime.timedelta(seconds=o / 16000)
                rows.append({"id": rid, "filename": rel, "label": label, "timestamp_ms": int(ts.timestamp() * 1000), "timestamp_iso": ts.isoformat(),
                             "door_id": a.door, "phone_position": "unknown", "session_id": f"{t:%Y%m%d}_{a.door}_iphone", "sample_rate": 16000,
                             "num_samples": int(e - o), "duration_s": round((e - o) / 16000, 3), "device": a.device,
                             "negative_subtype": sub, "content": content, "melody_start_s": mel[0] if mel else None, "melody_end_s": mel[1] if mel else None,
                             "annotation_source": (SOURCE + " (tone rule; checked against the note sequence, not manually drawn)") if mel else None,
                             "source_file": str(f.relative_to(Path(src).parent)).replace("\\", "/"), "source_offset_s": round(o / 16000, 3),
                             "source_piece": f"{k + 1}/{len(pieces)}", "source_sample_rate": sr,
                             "source_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "resampling": f"scipy.signal.resample_poly {16000}/{sr}" if sr != 16000 else "none",
                             "clipped_samples": clipped})
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (out / "import_report.json").write_text(json.dumps({"imported": len(rows), "skipped": skipped}, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"imported {len(rows)}: {dict(Counter(r['label'] for r in rows))}; skipped {len(skipped)}")
    for s in skipped:
        print("  SKIPPED", s["file"], "-", s["reason"])


if __name__ == "__main__":
    main()
