"""Writes parity vectors for the lock-event rule and the window grid, checked by BOTH test suites:
  android/app/src/test/resources/parity/lock_event_vectors.json
Kotlin LockEventDetector / AudioEventProcessor must produce exactly the events and window starts listed here.
Usage: python -m src.evaluation.make_lock_event_vectors   (re-run after changing session.py or windows.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.session import REFRACTORY_S, replay
from src.training.windows import window_starts

OUT = Path(__file__).resolve().parents[3] / "android" / "app" / "src" / "test" / "resources" / "parity" / "lock_event_vectors.json"


def cases() -> list[dict]:
    rng = np.random.default_rng(7)
    seqs = {
        "single_peak": [0.1, 0.2, 0.97, 0.3, 0.1, 0.1],
        "two_consecutive": [0.1, 0.8, 0.9, 0.85, 0.2, 0.1, 0.1],
        "run_then_second_run_inside_refractory": [0.9, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1],
        "second_run_after_refractory": [0.9, 0.9] + [0.1] * 12 + [0.95, 0.9, 0.1],
        "never_confident": [0.4, 0.55, 0.59, 0.3],
        "alternating": [0.9, 0.2, 0.9, 0.2, 0.9, 0.2],
        "random": rng.random(40).round(3).tolist(),
    }
    out = []
    for name, p in seqs.items():
        st = (np.arange(len(p)) * 0.5).tolist()
        for t, k in ((0.6, 1), (0.6, 2), (0.85, 1)):
            for stop in (True, False):
                ev = replay(np.array(st), np.array(p), t, k, stop_after_lock=stop)
                out.append({"name": name, "threshold": t, "consecutive": k, "stop_after_lock": stop, "starts_s": st, "p_lock": p,
                            "events": [{"decision_s": e.decision_s, "first_window_start_s": e.first_window_start_s} for e in ev]})
    return out


def main():
    doc = {"refractory_s": REFRACTORY_S, "cases": cases(),
           "window_starts": {str(n): window_starts(n) for n in (15999, 16000, 24000, 48000, 52345)}}
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(doc['cases'])} cases)")


if __name__ == "__main__":
    main()
