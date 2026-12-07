"""Complete-session replay: what the phone does with one microphone episode (up to 180 s).

Mirrors android LockEventDetector + MonitoringEngine:
* the stream is cut into 1 s windows every 0.5 s (training/windows.py); window k is available at t = start + 1 s;
* each window gets p(lock) from the model;
* a LOCK EVENT is confirmed when K consecutive windows have p(lock) >= T; consecutive positive windows belong to the
  same event (no duplicates); a new event needs a new run of positives after REFRACTORY_S;
* stop-after-lock: the recording stops at the first confirmed event; otherwise it ends at the 180 s timeout.
* optional confidence gate (``min_confidence``; default None = the deployed app since 2026-12-07, which has NO second
  gate: the model metadata's T and K alone define the rule). It reproduces the former EventStateMachine minConfidence
  (0.6, removed 2026-12-07) for re-evaluations: an event whose
  confidence at emission (its peak so far, i.e. the first positive window when K = 1) is below the gate is REJECTED by
  the state machine. Recording continues, and the detector keeps that event's state, so later positive windows of the
  same run are merged into the rejected event and the refractory period starts from it (exactly as on the phone).
Recording duration is never an input: the detector only sees the window probabilities in time order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.preprocessing.features import MAX_RECORDING_SECONDS, SAMPLE_RATE, WINDOW_SAMPLES

REFRACTORY_S = 5.0
WIN_S = WINDOW_SAMPLES / SAMPLE_RATE


@dataclass
class LockEvent:
    decision_s: float          # time the event was confirmed (end of the confirming window)
    first_window_start_s: float
    peak_p: float
    windows: int               # positive windows merged into this event (until the run ended or the recording stopped)


class LockEventDetector:
    """Same rule as android com.heardelock.audio.LockEventDetector (parity vectors in the test resources)."""

    def __init__(self, threshold: float, consecutive: int, refractory_s: float = REFRACTORY_S):
        self.t, self.k, self.refractory = threshold, consecutive, refractory_s
        self.run, self.run_start, self.peak = 0, 0.0, 0.0
        self.current: LockEvent | None = None
        self.last_event_s: float | None = None

    def feed(self, window_start_s: float, p_lock: float) -> LockEvent | None:
        """Feeds one window (in time order). Returns a NEW event when one is confirmed by this window."""
        end = window_start_s + WIN_S
        if p_lock >= self.t:
            if self.run == 0:
                self.run_start, self.peak = window_start_s, p_lock
            self.run += 1
            self.peak = max(self.peak, p_lock)
            if self.current is not None:                 # same run as an already confirmed event: merge
                self.current.windows += 1
                self.current.peak_p = max(self.current.peak_p, p_lock)
                return None
            if self.run >= self.k and (self.last_event_s is None or end - self.last_event_s >= self.refractory):
                self.current = LockEvent(end, self.run_start, self.peak, self.run)
                self.last_event_s = end
                return self.current
            return None
        self.run, self.current = 0, None
        return None


def replay(starts_s: np.ndarray, p_lock: np.ndarray, threshold: float, consecutive: int, stop_after_lock: bool = True,
           timeout_s: float = MAX_RECORDING_SECONDS, min_confidence: float | None = None) -> list[LockEvent]:
    det = LockEventDetector(threshold, consecutive)
    events = []
    for s, p in sorted(zip(starts_s.tolist(), p_lock.tolist())):
        if s + WIN_S > timeout_s:
            break
        ev = det.feed(s, p)
        if ev is not None:
            if min_confidence is not None and ev.peak_p < min_confidence:
                continue                                  # rejected by the state machine; the detector state remains
            events.append(ev)
            if stop_after_lock:
                break
    return events


def evaluate_sessions(recordings: list[dict], probs_by_rec: dict[str, tuple[np.ndarray, np.ndarray]], threshold: float,
                      consecutive: int, late_tolerance_s: float = 3.0, min_confidence: float | None = None) -> dict:
    """recordings: dicts with id, label (lock/not_lock), melody [s, e] or None, duration_s, subtype, position.
    probs_by_rec[id] = (window starts in s, p_lock). Positive: detected if the first event is confirmed within
    [melody start, melody end + late_tolerance_s]; an earlier event is a FALSE EARLY event (in stop-after-lock mode it
    ends the recording before the melody). Negative: any event is a false lock event. False alarms per hour use the
    continuing mode (no stop), counting every de-duplicated event in negative audio."""
    rows, neg_s, cont_false = [], 0.0, 0
    for r in recordings:
        st, p = probs_by_rec[r["id"]]
        ev = replay(st, p, threshold, consecutive, stop_after_lock=True, min_confidence=min_confidence)
        allev = replay(st, p, threshold, consecutive, stop_after_lock=False, min_confidence=min_confidence)
        row = {"id": r["id"], "label": r["label"], "subtype": r.get("subtype"), "position": r.get("position"),
               "duration_s": r["duration_s"], "events_stop_mode": len(ev), "events_continuing": len(allev),
               "first_event_s": ev[0].decision_s if ev else None}
        if r["label"] == "lock" and r.get("melody"):
            ms, me = r["melody"]
            first = ev[0] if ev else None
            row["melody"] = [ms, me]
            row["outcome"] = ("detected" if first and ms <= first.decision_s <= me + late_tolerance_s
                              else "false_early_event" if first and first.decision_s < ms
                              else "late_event" if first else "missed")
            row["delay_s"] = round(first.decision_s - ms, 3) if row["outcome"] == "detected" else None
        else:
            row["outcome"] = "false_lock_event" if ev else "correct_no_event"
            neg_s += min(r["duration_s"], MAX_RECORDING_SECONDS)
            cont_false += len(allev)
        rows.append(row)
    pos = [x for x in rows if x["label"] == "lock" and "melody" in x]
    neg = [x for x in rows if x["outcome"] in ("false_lock_event", "correct_no_event")]
    delays = [x["delay_s"] for x in pos if x["delay_s"] is not None]
    tp = sum(x["outcome"] == "detected" for x in pos)
    fp = sum(x["outcome"] == "false_lock_event" for x in neg) + sum(x["outcome"] == "false_early_event" for x in pos)
    fn = len(pos) - tp
    def by(key):
        g = lambda x: str(x.get(key))
        return {k: {"recordings": sum(1 for x in rows if g(x) == k),
                    "false_lock_events": sum(1 for x in neg if g(x) == k and x["outcome"] == "false_lock_event"),
                    "detected": sum(1 for x in pos if g(x) == k and x["outcome"] == "detected"),
                    "positives": sum(1 for x in pos if g(x) == k)}
                for k in sorted({g(x) for x in rows})}
    return {
        "threshold": threshold, "consecutive": consecutive, "min_confidence": min_confidence, "refractory_s": REFRACTORY_S, "late_tolerance_s": late_tolerance_s,
        "positive_recordings": len(pos), "detected": tp, "missed": sum(x["outcome"] == "missed" for x in pos),
        "false_early_events": sum(x["outcome"] == "false_early_event" for x in pos),
        "late_events": sum(x["outcome"] == "late_event" for x in pos),
        "negative_recordings": len(neg), "negative_recordings_with_false_event": sum(x["outcome"] == "false_lock_event" for x in neg),
        "negative_audio_s": round(neg_s, 1), "false_events_continuing_mode": cont_false,
        "false_alarms_per_hour": (cont_false / (neg_s / 3600)) if neg_s > 0 else None,
        "false_alarms_per_hour_note": None if neg_s >= 600 else f"only {neg_s / 60:.1f} min of negative audio: rate is not reliable",
        "event_precision": tp / (tp + fp) if tp + fp else None, "event_recall": tp / len(pos) if pos else None,
        "event_f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        "delay_s": {"median": float(np.median(delays)), "max": float(np.max(delays)), "min": float(np.min(delays))} if delays else None,
        "by_subtype": by("subtype"), "by_position": by("position"), "recordings": rows,
    }
