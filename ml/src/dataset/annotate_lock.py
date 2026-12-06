"""Proposes locking-melody intervals with a narrow-band tone analysis (a port of the app's ToneDetector) and writes
them to a SIDECAR annotation file. It never modifies recordings or metadata.

* lock recordings without an interval: the melody = the notes of the first MELODY group that contains >= 2 of this
  lock's notes (LOCK_NOTES_HZ, +-150 Hz) including ~3.5 kHz; interval = first .. last lock note of that group.
  Recordings where no such group is found get no interval and are reported ("needs manual annotation").
* not_lock recordings: lock-melody groups that also look like this lock (<= 8 notes, <= 2 frequencies outside the
  lock's notes; the door-closed chime adds up to 2) become ``ambiguous_regions``: those windows are never used as
  negatives. In door_close clips (the lock melody follows the door closing), a lock note in the last 0.6 s (melody
  cut off by the end of the clip) is ambiguous too. Keypad tones (2656 Hz) cannot be told apart from the 2625 Hz lock
  note by frequency alone, so the end-of-clip rule is not applied to other negatives.
Source tag ``auto_tone_v1``. Review the report; manual annotations (app or sidecar) take precedence when listed later.

Usage: python -m src.dataset.annotate_lock --root dataset/raw/<export> --out dataset/raw/annotations_auto_<export>.json
       [--exclude ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import SAMPLE_RATE

LOCK_NOTES_HZ = (2094.0, 2625.0, 3500.0, 4188.0)
TOL_HZ = 150.0
SOURCE = "auto_tone_v1"
N, H = 512, 160


def tone_notes(x: np.ndarray, snr_db: float = 14.0, min_frames: int = 4) -> list[dict]:
    """Narrow-band notes (1.5-4.6 kHz): start/end seconds, frequency, SNR. Same algorithm as ToneDetector.kt."""
    if len(x) < N * 4:
        return []
    frames = 1 + (len(x) - N) // H
    bin_hz = SAMPLE_RATE / N
    lo, hi = int(np.ceil(1500 / bin_hz)), int(4600 / bin_hz)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
    idx = np.arange(N)[None, :] + H * np.arange(frames)[:, None]
    s = 10 * np.log10(np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, lo:hi + 1] ** 2 + 1e-12)
    s = s - np.sort(s, axis=0)[frames // 2]
    snr = s.max(axis=1) - np.sort(s, axis=1)[:, s.shape[1] // 2]
    pf = (lo + s.argmax(axis=1)) * bin_hz
    notes, i = [], 0
    while i < frames:
        if snr[i] >= snr_db:
            j = i
            while j + 1 < frames and snr[j + 1] >= snr_db and abs(pf[j + 1] - pf[i]) <= 80:
                j += 1
            if j - i + 1 >= min_frames:
                notes.append({"start": (i * H + N // 2) / SAMPLE_RATE, "end": (j * H + N // 2 + H) / SAMPLE_RATE,
                              "freq": float(np.median(pf[i:j + 1])), "snr": float(snr[i:j + 1].max())})
            i = j + 1
        else:
            i += 1
    return notes


def tone_groups(notes: list[dict], gap_s: float = 0.6) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for n in notes:
        if groups and n["start"] - groups[-1][-1]["end"] <= gap_s:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def is_lock_note(f: float) -> bool:
    return any(abs(f - L) <= TOL_HZ for L in LOCK_NOTES_HZ)


def lock_melodies(x: np.ndarray, strict: bool = False) -> list[tuple[float, float]]:
    """Intervals of groups that contain >= 2 distinct lock notes including ~3.5 kHz. [strict]: additionally <= 8 notes
    and <= 2 distinct frequencies outside the lock notes (rejects tunes that merely share some frequencies)."""
    out = []
    for g in tone_groups(tone_notes(x)):
        ln = [n for n in g if is_lock_note(n["freq"])]
        distinct = {min(LOCK_NOTES_HZ, key=lambda L: abs(L - n["freq"])) for n in ln}
        off = sorted({round(n["freq"] / 250) for n in g if not is_lock_note(n["freq"])})
        if len(distinct) >= 2 and 3500.0 in distinct and (not strict or (len(g) <= 8 and len(off) <= 2)):
            out.append((round(min(n["start"] for n in ln), 3), round(max(n["end"] for n in ln), 3)))
    return out


def _merge(regions: list[list]) -> list[list]:
    out: list[list] = []
    for s, e, why in sorted(regions):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, why])
    return out


def propose(recs) -> tuple[dict, list[str]]:
    side, report = {}, []
    for r in recs:
        if r.excluded:
            continue
        x, sr, _, _ = read_wav(r.path)
        dur = len(x) / sr
        mel = lock_melodies(x)
        if r.label == "lock":
            if r.melody is not None:
                report.append(f"{r.filename}: already annotated ({r.melody_source}), unchanged")
            elif mel:
                s, e = mel[0]
                side[r.filename] = {"melody_start_s": s, "melody_end_s": e, "melody_source": SOURCE,
                                    "note": f"auto: {len(mel)} lock-melody group(s); first used"}
                report.append(f"{r.filename}: melody {s:.2f}-{e:.2f} s ({SOURCE})")
            else:
                report.append(f"{r.filename}: NO lock melody found -> needs manual annotation (not used for training)")
        else:
            regions = [[s, e, "lock-melody tone group in a not_lock recording"] for s, e in lock_melodies(x, strict=True)]
            if r.original_label == "door_close":
                tail = [n for n in tone_notes(x) if is_lock_note(n["freq"]) and n["end"] >= dur - 0.6]
                regions += [[round(n["start"], 3), round(dur, 3), "lock note at the end of a door_close clip (melody cut off)"] for n in tail]
            regions = _merge(regions)
            if regions:
                side[r.filename] = {"ambiguous_regions": regions, "note": f"auto ({SOURCE}): windows touching these regions are not used"}
                report.append(f"{r.filename} ({r.original_label}): ambiguous {regions}")
    return side, report


def main():
    from src.dataset.labels import load_recordings
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    recs = load_recordings(a.root, a.exclude)
    side, report = propose(recs)
    Path(a.out).write_text(json.dumps(side, indent=1), encoding="utf-8")
    print("\n".join(report))
    print(f"wrote {len(side)} annotation(s) to {a.out} (metadata unchanged)")


if __name__ == "__main__":
    main()
