"""Re-evaluates a final_combined run on its final-test sessions WITH a confidence gate on top of the metadata rule
(session.replay with min_confidence). Used on 2026-12-07 for the former EventStateMachine minConfidence = 0.6, which has
since been REMOVED: the deployed app now applies the model metadata's rule only (= the "without_gate" result).

The final-test sessions are already marked as used (evaluation_history.json); this is a re-evaluation of the same
frozen model and threshold under the deployed rule, not a new independent test and not a model selection.

Usage: python -m src.evaluation.evaluate_gate --run final_combined_20261207/E0 --min-confidence 0.6
Writes models/<run>/evaluation_gate_<min-confidence>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    from src.evaluation.evaluate import predict_tflite
    from src.evaluation.session import LockEventDetector, evaluate_sessions
    from src.experiments.final_combined import FINAL_TEST, load
    from src.training.train import rec_table, session_inputs
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--min-confidence", type=float, default=0.6)
    a = ap.parse_args()
    d = Path("models") / a.run
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    T, K = res["decision"]["threshold"], res["decision"]["consecutive"]
    recs, audio, _, info = load()
    test = [r for r in recs if r.occasion in FINAL_TEST]
    sx, rid, st = session_inputs(test, audio)
    table = rec_table(test)
    out = {"run": a.run, "threshold": T, "consecutive": K, "min_confidence": a.min_confidence,
           "note": "deployed rule = LockEventDetector(T, K) + state-machine gate on the event's confidence at emission", "variants": {}}
    for variant in ("int8", "fp32"):
        p = predict_tflite(str(d / f"model_{variant}.tflite"), sx)[:, 0]
        by = {r["id"]: (st[rid == r["id"]], p[rid == r["id"]]) for r in table}
        v = {}
        for name, gate in (("without_gate", None), (f"with_gate_{a.min_confidence}", a.min_confidence)):
            parts = {"all": table}
            for key in ("device", "door"):
                for val in sorted({info[r["id"]][key] for r in table}):
                    parts[f"{key}={val}"] = [r for r in table if info[r["id"]][key] == val]
            blk = {}
            for pk, tb in parts.items():
                s = evaluate_sessions(tb, {r["id"]: by[r["id"]] for r in tb}, T, K, min_confidence=gate)
                rows = s.pop("recordings")
                blk[pk] = {**{k: s[k] for k in ("positive_recordings", "detected", "missed", "false_early_events", "late_events", "negative_recordings",
                                                  "negative_recordings_with_false_event", "false_events_continuing_mode", "negative_audio_s", "delay_s")},
                           "false_events_per_hour": round(s["false_events_continuing_mode"] / (s["negative_audio_s"] / 3600), 2) if s["negative_audio_s"] else None,
                           "false_event_sources": [(info[x["id"]]["filename"].split("/")[-1], x["subtype"] or "unspecified", x["events_continuing"]) for x in rows if x["label"] == "not_lock" and x["events_continuing"]],
                           "lock_missed": [info[x["id"]]["filename"].split("/")[-1] for x in rows if x["label"] == "lock" and x["outcome"] != "detected"]}
            v[name] = blk
        # every event the gate rejects (continuing mode), with its confidence at emission
        rej = []
        for r in table:
            det = LockEventDetector(T, K)
            for s_, q in sorted(zip(*by[r["id"]])):
                ev = det.feed(s_, q)
                if ev is not None and ev.peak_p < a.min_confidence:
                    rej.append({"recording": info[r["id"]]["filename"].split("/")[-1], "label": r["label"], "decision_s": round(ev.decision_s, 2),
                                "confidence_at_emission": round(ev.peak_p, 3),
                                "in_melody": bool(r.get("melody") and r["melody"][0] - 0.5 <= ev.decision_s <= r["melody"][1] + 3.0)})
        v["events_rejected_by_gate"] = rej
        out["variants"][variant] = v
    path = d / f"evaluation_gate_{a.min_confidence}.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for variant, v in out["variants"].items():
        for name in ("without_gate", f"with_gate_{a.min_confidence}"):
            b = v[name]["all"]
            print(f"{variant:4s} {name:15s} lock {b['detected']}/{b['positive_recordings']} (missed {b['missed']}, false early {b['false_early_events']}) | "
                  f"false lock events {b['false_events_continuing_mode']} in {b['negative_audio_s'] / 60:.1f} min ({b['false_events_per_hour']}/h), "
                  f"neg. rec. with false event {b['negative_recordings_with_false_event']}/{b['negative_recordings']} | delay {b['delay_s']}")
            for pk in [k for k in v[name] if k != "all"]:
                c = v[name][pk]
                print(f"       {pk:18s} lock {c['detected']}/{c['positive_recordings']}, false events {c['false_events_continuing_mode']} in {c['negative_audio_s'] / 60:.1f} min")
            print(f"       false-event sources: {b['false_event_sources']} | missed: {b['lock_missed']}")
        print(f"     events rejected by the gate: {v['events_rejected_by_gate']}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
