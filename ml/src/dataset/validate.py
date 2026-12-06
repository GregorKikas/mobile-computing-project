"""Validates Android-exported datasets (one or more extracted export ZIPs under a root folder).

Checks: sample rate, mono, PCM-16, duration 1-180 s (legacy clips are exactly 3 s), labels (any original label the app
has written; see dataset/labels.py for the binary mapping), corrupted/unreadable files, files listed
in metadata but missing, WAVs without metadata, exact duplicates (audio hash), class balance and
session/door/position coverage. Writes reports/dataset_report.{md,json}.

Usage: python -m src.dataset.validate --root dataset/raw [--out reports]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from src.dataset.labels import ORIGINAL_LABELS, binary_label
from src.preprocessing.features import CLASS_LABELS, MAX_RECORDING_SECONDS, SAMPLE_RATE, WINDOW_SAMPLES

PROPOSAL_TARGET = {"doors": 2, "clips_per_class_per_door": 30, "negative_hours": 1.0, "traces": 10}
# Binary targets for the preliminary demonstration model (recordings, not windows).
DEMO_TARGET = {"lock": 30, "not_lock": 60}


def load_metadata(root: Path) -> list[dict]:
    rows = []
    for meta in sorted(root.rglob("metadata.json")):
        base = meta.parent
        for r in json.loads(meta.read_text(encoding="utf-8")):
            r["_path"] = str((base / r["filename"]).resolve())
            r["_export"] = str(base.relative_to(root)) if base != root else "."
            rows.append(r)
    return rows


def validate(root: Path) -> dict:
    meta = load_metadata(root)
    by_path = {}
    issues = defaultdict(list)
    for r in meta:
        if r["_path"] in by_path:
            issues["duplicate_metadata_entry"].append(r["filename"])
        by_path[r["_path"]] = r
    all_wavs = {str(p.resolve()) for p in root.rglob("*.wav")}
    for p in sorted(all_wavs - set(by_path)):
        issues["wav_without_metadata"].append(p)

    valid, hashes = [], {}
    for path, r in by_path.items():
        name = r["filename"]
        if r.get("label") not in ORIGINAL_LABELS:
            issues["bad_label"].append(f"{name}: {r.get('label')}"); continue
        if Path(name).parent.name != r["label"]:
            issues["label_folder_mismatch"].append(name)
        if not Path(path).exists():
            issues["missing_file"].append(name); continue
        try:
            info = sf.info(path)
            data, sr = sf.read(path, dtype="int16", always_2d=True)
        except Exception as e:  # noqa: BLE001
            issues["corrupted"].append(f"{name}: {e}"); continue
        ok = True
        if sr != SAMPLE_RATE: issues["wrong_sample_rate"].append(f"{name}: {sr}"); ok = False
        if info.channels != 1: issues["not_mono"].append(f"{name}: {info.channels}"); ok = False
        if info.subtype != "PCM_16": issues["not_pcm16"].append(f"{name}: {info.subtype}"); ok = False
        if not WINDOW_SAMPLES <= data.shape[0] <= MAX_RECORDING_SECONDS * SAMPLE_RATE:
            issues["wrong_duration"].append(f"{name}: {data.shape[0] / sr:.3f} s (allowed 1-{MAX_RECORDING_SECONDS} s)"); ok = False
        peak = int(np.abs(data).max()) if data.size else 0
        if peak == 0: issues["silent"].append(name); ok = False
        elif peak >= 32767: issues["clipping_warning"].append(name)
        h = hashlib.sha1(data.tobytes()).hexdigest()
        if h in hashes: issues["duplicate_audio"].append(f"{name} == {hashes[h]}"); ok = False
        else: hashes[h] = name
        if ok:
            valid.append({k: v for k, v in r.items()})

    counts = Counter(binary_label(r["label"]) for r in valid)
    original = Counter(r["label"] for r in valid)
    per_door = defaultdict(Counter)
    for r in valid: per_door[r.get("door_id", "?")][binary_label(r["label"])] += 1
    sessions = Counter(r.get("session_id", "?") for r in valid)
    positions = Counter(r.get("phone_position", "?") for r in valid)
    neg_minutes = sum(r.get("num_samples", 0) for r in valid if binary_label(r["label"]) == "not_lock") / SAMPLE_RATE / 60
    n = max(1, len(valid))
    report = {
        "root": str(root), "metadata_entries": len(meta), "valid_clips": len(valid),
        "class_counts": {c: counts.get(c, 0) for c in CLASS_LABELS},
        "original_label_counts": dict(original),
        "duration_s": {c: round(sum(r.get("num_samples", 0) for r in valid if binary_label(r["label"]) == c) / SAMPLE_RATE, 1) for c in CLASS_LABELS},
        "class_fraction": {c: round(counts.get(c, 0) / n, 3) for c in CLASS_LABELS},
        "imbalance_ratio": (max(counts.values()) / max(1, min(counts.get(c, 0) for c in CLASS_LABELS))) if counts else None,
        "per_door": {d: dict(c) for d, c in per_door.items()},
        "sessions": dict(sessions), "phone_positions": dict(positions),
        "negative_audio_minutes": round(neg_minutes, 1),
        "demo_target_met": {c: counts.get(c, 0) >= t for c, t in DEMO_TARGET.items()},
        "proposal_target_met": {
            "two_doors": len(per_door) >= PROPOSAL_TARGET["doors"],
            "30_per_class_per_door": all(per_door[d][c] >= 30 for d in per_door for c in CLASS_LABELS) and len(per_door) > 0,
            "one_hour_negatives": neg_minutes >= 60,
        },
        "issues": {k: v for k, v in issues.items()},
        "synthetic": any(r.get("synthetic") for r in meta),
    }
    return report


def to_markdown(r: dict) -> str:
    L = [f"# Dataset report\n", f"Root: `{r['root']}`  ", f"Metadata entries: {r['metadata_entries']}, valid clips: **{r['valid_clips']}**\n"]
    if r["synthetic"]:
        L.append("> **SYNTHETIC SMOKE-TEST DATA** — not real recordings; never use for reported results.\n")
    L.append("| Class | Clips | Fraction | Demo target |\n|---|---|---|---|")
    for c in CLASS_LABELS:
        L.append(f"| {c} | {r['class_counts'][c]} | {r['class_fraction'][c]:.2f} | {DEMO_TARGET[c]} {'✓' if r['demo_target_met'][c] else '✗'} |")
    L.append("\nOriginal labels (unchanged; mapped to the binary classes at training time): "
             + ", ".join(f"{k}: {v}" for k, v in r["original_label_counts"].items()))
    L.append(f"\nAudio duration: " + ", ".join(f"{k} {v} s" for k, v in r["duration_s"].items()))
    L.append(f"\nImbalance ratio (max/min): {r['imbalance_ratio']}")
    L.append(f"\nPer door: `{json.dumps(r['per_door'])}`  \nSessions ({len(r['sessions'])}): `{json.dumps(r['sessions'])}`  \nPhone positions: `{json.dumps(r['phone_positions'])}`")
    L.append(f"\nNegative (not_lock) audio: {r['negative_audio_minutes']} min (proposal target: 60 min)")
    L.append("\nProposal research targets met: " + ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in r["proposal_target_met"].items()))
    L.append("\n## Issues")
    if not r["issues"]:
        L.append("None found.")
    for k, v in r["issues"].items():
        L.append(f"- **{k}** ({len(v)}): " + "; ".join(map(str, v[:10])) + (" …" if len(v) > 10 else ""))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/raw")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    rep = validate(Path(a.root))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "dataset_report.md").write_text(to_markdown(rep), encoding="utf-8")
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
