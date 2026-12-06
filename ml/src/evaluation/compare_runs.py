"""Compares two runs on the SAME held-out inputs: the target run's test windows and test sessions (arrays.npz).

Each model is applied with its OWN decision rule (threshold T, K consecutive windows from its config.json), to the
target run's labelled test windows (window metrics) and to every window of its test recordings (complete-session
replay). The comparison is only fair if the base run never saw any target test recording. This is checked: every
recording the base run used (development or test) is compared with the target's test recordings by filename, and the
script refuses if they overlap.

Usage: python -m src.evaluation.compare_runs --base bin1 --target bin2
Writes models/<target>/compare_<base>.{json,md}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import predict_tflite, window_metrics
from src.evaluation.session import evaluate_sessions


def run_on(model_path: Path, decision: dict, arr, table: list[dict]) -> dict:
    T, K = decision["threshold"], decision["consecutive"]
    pw = predict_tflite(str(model_path), arr["Xte"])[:, 0]
    ps = predict_tflite(str(model_path), arr["Xs"])[:, 0]
    by = {r["id"]: (arr["ss"][arr["rs"] == r["id"]], ps[arr["rs"] == r["id"]]) for r in table}
    return {"decision": {"threshold": T, "consecutive": K},
            "window": window_metrics(pw, arr["yte"], T, arr["subte"], arr["poste"]),
            "session": evaluate_sessions(table, by, T, K)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="bin1"); ap.add_argument("--target", default="bin2")
    a = ap.parse_args()
    bd, td = Path("models") / a.base, Path("models") / a.target
    bcfg = json.loads((bd / "config.json").read_text(encoding="utf-8"))
    tcfg = json.loads((td / "config.json").read_text(encoding="utf-8"))
    base_files = {Path(r["filename"]).name for part in ("dev", "test") for r in bcfg["recordings"][part]}
    test_files = {Path(r["filename"]).name for r in tcfg["recordings"]["test"]}
    overlap = sorted(base_files & test_files)
    if overlap:
        raise SystemExit(f"not comparable: {a.base} used {len(overlap)} of {a.target}'s test recordings: {overlap[:5]}")
    arr = np.load(td / "arrays.npz", allow_pickle=True)
    table = tcfg["recordings"]["test"]
    out = {"inputs": f"{a.target} held-out test set ({tcfg['split_type']}): {len(arr['yte'])} labelled windows, "
                     f"{len(arr['rs'])} session windows, {len(table)} recordings",
           "leakage_check": f"{a.base} used {len(base_files)} recordings; none is a {a.target} test recording",
           "runs": {}}
    for run, d, cfg in ((a.base, bd, bcfg), (a.target, td, tcfg)):
        for tag in ("fp32", "int8"):
            p = d / f"model_{tag}.tflite"
            out["runs"][f"{run}/{tag}"] = {"model": cfg["selected_model"], "size_bytes": p.stat().st_size,
                                           **run_on(p, cfg["decision"], arr, table)}
    (td / f"compare_{a.base}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    f = lambda v: "–" if v is None else f"{v:.3f}"
    L = [f"## {a.base} vs {a.target} on identical inputs\n", out["inputs"] + ".", out["leakage_check"] + ".\n",
         "| Model | Rule | Acc | Prec | Rec | F1 | Macro-F1 | CM [[TP,FN],[FP,TN]] | Sessions detected | Neg. rec. with false event | False events (continuing) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in out["runs"].items():
        w, s = v["window"], v["session"]
        L.append(f"| {k} ({v['model']}) | p≥{v['decision']['threshold']}, K={v['decision']['consecutive']} | {f(w['accuracy'])} | {f(w['precision'])} | "
                 f"{f(w['recall'])} | {f(w['f1'])} | {f(w['macro_f1'])} | {w['confusion_matrix']} | {s['detected']}/{s['positive_recordings']} | "
                 f"{s['negative_recordings_with_false_event']}/{s['negative_recordings']} | {s['false_events_continuing_mode']} |")
    (td / f"compare_{a.base}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
