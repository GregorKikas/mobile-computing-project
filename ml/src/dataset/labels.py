"""Non-destructive binary label mapping, annotations and exclusions for HearDeLock recordings.

The model answers one question: does this audio contain the electronic LOCKING melody?  Classes (output order):
``lock``, ``not_lock`` (see features.CLASS_LABELS).

Original recordings, their metadata and their labels are never modified. Everything here is derived at load time:

* ORIGINAL_LABELS maps every label the Android app has ever written to (binary label, default negative subtype):
      lock -> lock;  door_open / door_close / other / unlock / not_lock -> not_lock.
  ``unlock`` was a class until 2026-12-06 (an unlock melody is a negative); ``not_lock`` is written by the current app.
* Negative subtypes (keypad, unlock_melody, door_open, door_close, background) are METADATA ONLY, never model classes.
* Annotations come from (later sources override earlier ones, per field):
      1. the metadata row itself (current app: melody_start_s / melody_end_s / negative_subtype / annotation_source);
      2. ``annotations.json`` inside the export (annotations added later in the app);
      3. sidecar files given on the command line (e.g. the reviewed auto-annotations).
  Annotation fields per recording (all optional):
      melody_start_s, melody_end_s   locking-melody interval in seconds from the recording start
      melody_source                   "manual" | "app_confirmed" | "auto_tone_v1" | ...
      negative_subtype                one of NEGATIVE_SUBTYPES
      ambiguous_regions               [[start_s, end_s, reason], ...]: windows touching them are never used for training
      note                            free text
* Exclusions: JSON ``{"<filename>": "<reason>"}``; excluded recordings stay on disk and in the metadata.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.preprocessing.features import CLASS_LABELS, SAMPLE_RATE

NEGATIVE_SUBTYPES = ["keypad", "unlock_melody", "door_open", "door_close", "background"]
ORIGINAL_LABELS: dict[str, tuple[str, str | None]] = {
    "lock": ("lock", None),
    "not_lock": ("not_lock", None),
    "door_open": ("not_lock", "door_open"),
    "door_close": ("not_lock", "door_close"),
    "other": ("not_lock", None),          # unspecified negative: subtype only if annotated
    "unlock": ("not_lock", "unlock_melody"),
}
OCCASION_GAP_S = 30 * 60                  # recordings more than 30 min apart belong to different collection occasions


def binary_label(original: str) -> str | None:
    """Binary training label for an original label, or None if the label is unknown."""
    m = ORIGINAL_LABELS.get(original)
    return m[0] if m else None


@dataclass
class Recording:
    id: str
    filename: str
    path: str
    original_label: str
    label: str                              # binary: lock / not_lock
    subtype: str | None                     # negatives only; None = unspecified
    position: str
    session_id: str
    timestamp_ms: int
    num_samples: int
    melody: tuple[float, float] | None = None
    melody_source: str | None = None
    ambiguous: list[tuple[float, float, str]] = field(default_factory=list)
    occasion: str = ""
    excluded: str | None = None             # reason, if excluded from training/evaluation
    note: str | None = None

    @property
    def duration_s(self) -> float:
        return self.num_samples / SAMPLE_RATE

    @property
    def y(self) -> int:
        return CLASS_LABELS.index(self.label)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_recordings(root: str | Path, exclusions: list[str | Path] = (), annotations: list[str | Path] = ()) -> list[Recording]:
    """All recordings under [root] (one or more extracted exports). Unknown labels raise; nothing is modified."""
    from src.dataset.validate import load_metadata
    root = Path(root)
    rows = load_metadata(root)
    ann: dict[str, dict] = {}
    for meta in sorted(root.rglob("metadata.json")):                      # annotations.json inside each export
        for k, v in _read_json(meta.parent / "annotations.json").items():
            ann.setdefault(k, {}).update(v)
    for p in annotations:
        for k, v in _read_json(Path(p)).items():
            ann.setdefault(k, {}).update(v)
    excl: dict[str, str] = {}
    for p in exclusions:
        excl.update(_read_json(Path(p)))
    unknown_excl = sorted(set(excl) - {r["filename"] for r in rows})
    if unknown_excl:
        raise ValueError(f"exclusions name files that are not in the dataset: {unknown_excl}")
    out = []
    for r in rows:
        orig = r.get("label")
        if orig not in ORIGINAL_LABELS:
            raise ValueError(f"{r['filename']}: unknown label {orig!r} (known: {sorted(ORIGINAL_LABELS)})")
        lab, default_sub = ORIGINAL_LABELS[orig]
        a = {k: r[k] for k in ("melody_start_s", "melody_end_s", "melody_source", "annotation_source", "negative_subtype") if r.get(k) is not None}
        if "annotation_source" in a and "melody_source" not in a:
            a["melody_source"] = a.pop("annotation_source")
        a.update(ann.get(r["filename"], {}))
        sub = a.get("negative_subtype") or default_sub if lab == "not_lock" else None
        if sub is not None and sub not in NEGATIVE_SUBTYPES:
            raise ValueError(f"{r['filename']}: unknown negative subtype {sub!r}")
        melody = None
        if a.get("melody_start_s") is not None and a.get("melody_end_s") is not None:
            s, e = float(a["melody_start_s"]), float(a["melody_end_s"])
            if not (0 <= s < e):
                raise ValueError(f"{r['filename']}: invalid melody interval {s}..{e}")
            melody = (s, e)
        n = int(r.get("num_samples") or 0)
        rec = Recording(id=str(r["id"]), filename=r["filename"], path=r["_path"], original_label=orig, label=lab, subtype=sub,
                        position=r.get("phone_position", "?"), session_id=r.get("session_id", "?"),
                        timestamp_ms=int(r.get("timestamp_ms") or 0), num_samples=n, melody=melody,
                        melody_source=a.get("melody_source"), note=a.get("note"),
                        ambiguous=[(float(x[0]), float(x[1]), str(x[2]) if len(x) > 2 else "") for x in a.get("ambiguous_regions", [])],
                        excluded=excl.get(r["filename"]))
        if lab == "not_lock" and melody is not None:
            # A lock-melody interval inside a negative recording is never turned into positive windows: it is ambiguous.
            rec.ambiguous.append((melody[0], melody[1], "lock-melody tones annotated in a not_lock recording"))
            rec.melody = None
        out.append(rec)
    assign_occasions(out)
    return out


def assign_occasions(recs: list[Recording]) -> None:
    """Collection occasion = recordings separated by less than OCCASION_GAP_S (the app's session IDs are per app run)."""
    occ, last = 0, None
    for r in sorted(recs, key=lambda r: r.timestamp_ms):
        if last is not None and (r.timestamp_ms - last) / 1000 > OCCASION_GAP_S:
            occ += 1
        last = r.timestamp_ms
        r.occasion = f"occ{occ}"


def summary(recs: list[Recording]) -> dict:
    from collections import Counter
    use = [r for r in recs if not r.excluded]
    return {
        "recordings": len(recs), "excluded": {r.filename: r.excluded for r in recs if r.excluded},
        "binary_counts": dict(Counter(r.label for r in use)),
        "original_label_counts": dict(Counter(r.original_label for r in use)),
        "negative_subtypes": dict(Counter(r.subtype or "unspecified" for r in use if r.label == "not_lock")),
        "positions": dict(Counter(f"{r.label}/{r.position}" for r in use)),
        "occasions": dict(Counter(f"{r.occasion}/{r.label}" for r in use)),
        "duration_s": {lab: round(sum(r.duration_s for r in use if r.label == lab), 1) for lab in CLASS_LABELS},
        "lock_annotations": dict(Counter(r.melody_source or "MISSING" for r in use if r.label == "lock")),
        "recordings_with_ambiguous_regions": sum(1 for r in use if r.ambiguous),
    }
