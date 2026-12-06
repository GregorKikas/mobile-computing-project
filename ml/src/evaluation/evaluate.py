"""Evaluates a trained binary run on its HELD-OUT test recordings (never used for selection), with the Keras model or a
TFLite model (fp32 / int8) on exactly the same inputs.

Window level (labelled windows; ambiguous boundary windows excluded): accuracy, precision / recall / F1 for `lock`,
macro-F1, confusion matrix, false positives / negatives, false positives per negative subtype and per phone position.
Decision = p(lock) >= the run's threshold T (chosen by cross-validation, train.py).
Session level (evaluation/session.py): every window of every test recording replayed in time order with the
threshold T, K consecutive windows, de-duplication, stop-after-lock and the 180 s timeout.

Writes models/<run>/evaluation_<tag>.{json,md} and confusion_<tag>.png.
Usage: python -m src.evaluation.evaluate --run bin1 [--tflite models/bin1/model_int8.tflite --tag int8]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.preprocessing.features import CLASS_LABELS


def predict_tflite(path: str, X: np.ndarray) -> np.ndarray:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in X:
        x = x[None]
        if i["dtype"] == np.int8:
            s, z = i["quantization"]; x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], x.astype(i["dtype"])); it.invoke()
        y = it.get_tensor(o["index"])[0]
        if o["dtype"] == np.int8:
            s, z = o["quantization"]; y = (y.astype(np.float32) - z) * s
        out.append(y)
    return np.array(out).reshape(len(X), len(CLASS_LABELS))


def window_metrics(p_lock: np.ndarray, y: np.ndarray, threshold: float, subtype=None, position=None) -> dict:
    """y: 0 = lock, 1 = not_lock. Positive class for precision/recall = lock."""
    from sklearn.metrics import f1_score
    pred = np.where(p_lock >= threshold, 0, 1)
    tp = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 1) & (y == 0)).sum())
    fp = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 1) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    r = {"threshold": threshold, "n_windows": int(len(y)), "n_lock": int((y == 0).sum()), "n_not_lock": int((y == 1).sum()),
         "accuracy": float((pred == y).mean()) if len(y) else None, "precision": prec, "recall": rec, "f1": f1,
         "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)) if len(y) else None,
         "confusion_matrix": [[tp, fn], [fp, tn]], "confusion_order": "rows = true (lock, not_lock), cols = predicted (lock, not_lock)",
         "false_positives": fp, "false_negatives": fn}
    for name, arr in (("subtype", subtype), ("position", position)):
        if arr is not None:
            r[f"by_{name}"] = {str(k): {"windows": int((arr == k).sum()),
                                        "false_positives": int(((pred == 0) & (y == 1) & (arr == k)).sum()),
                                        "false_negatives": int(((pred == 1) & (y == 0) & (arr == k)).sum())}
                               for k in sorted(set(arr.tolist()))}
    return r


def evaluate_run(run_dir: Path, probs_fn, tag: str) -> dict:
    from src.evaluation.session import evaluate_sessions
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    arr = np.load(run_dir / "arrays.npz", allow_pickle=True)
    if len(arr["yte"]) == 0:
        raise SystemExit("this run has no test set")
    T, K = cfg["decision"]["threshold"], cfg["decision"]["consecutive"]
    pw = probs_fn(arr["Xte"])[:, 0]
    ps = probs_fn(arr["Xs"])[:, 0]
    w = window_metrics(pw, arr["yte"], T, arr["subte"], arr["poste"])
    w_half = window_metrics(pw, arr["yte"], 0.5)
    table = cfg["recordings"]["test"]
    by = {r["id"]: (arr["ss"][arr["rs"] == r["id"]], ps[arr["rs"] == r["id"]]) for r in table}
    s = evaluate_sessions(table, by, T, K)
    return {"run": cfg["run"], "tag": tag, "selected_model": cfg["selected_model"], "synthetic_data": cfg["synthetic_data"],
            "split_type": cfg["split_type"], "decision": cfg["decision"], "window": w, "window_at_0_5": w_half, "session": s,
            "test_recordings": dict(Counter(r["label"] for r in table)),
            "p_lock_windows": [round(float(v), 4) for v in pw]}


def to_markdown(r: dict) -> str:
    w, s = r["window"], r["session"]
    f = lambda v: "–" if v is None else f"{v:.3f}"
    L = [f"## Evaluation — {r['run']} ({r['tag']}, {r['selected_model']})\n"]
    if r["synthetic_data"]:
        L.append("> **SYNTHETIC SMOKE TEST — pipeline check only, NOT a model result.**\n")
    L.append(f"{r['split_type']}. Test recordings: {r['test_recordings']}. Decision rule: p(lock) ≥ {r['decision']['threshold']}, "
             f"{r['decision']['consecutive']} consecutive window(s).\n")
    L.append("### Window level (held-out test windows; boundary windows excluded)\n")
    L.append("| Metric | Value |\n|---|---|")
    for k in ("accuracy", "precision", "recall", "f1", "macro_f1"):
        L.append(f"| {k} | {f(w[k])} |")
    L.append(f"| windows (lock / not_lock) | {w['n_lock']} / {w['n_not_lock']} |")
    L.append(f"| false positives / false negatives | {w['false_positives']} / {w['false_negatives']} |")
    cm = w["confusion_matrix"]
    L.append(f"\nConfusion matrix ({w['confusion_order']}):\n```\n          lock  not_lock\nlock      {cm[0][0]:4d}  {cm[0][1]:4d}\nnot_lock  {cm[1][0]:4d}  {cm[1][1]:4d}\n```")
    L.append("\nFalse positives by negative subtype: " + ", ".join(f"{k}: {v['false_positives']}/{v['windows']}" for k, v in w.get("by_subtype", {}).items() if k))
    L.append("\n### Complete-session replay (stop after lock, 180 s timeout)\n")
    L.append(f"- Lock recordings: detected {s['detected']}/{s['positive_recordings']}, missed {s['missed']}, false early events {s['false_early_events']}, late {s['late_events']}")
    L.append(f"- Detection delay from the annotated melody start: {s['delay_s'] if s['delay_s'] else '–'}")
    L.append(f"- Negative recordings with a false lock event: {s['negative_recordings_with_false_event']}/{s['negative_recordings']}"
             f" ({s['negative_audio_s']} s of negative audio; {s['false_events_continuing_mode']} events without stopping)")
    L.append(f"- False alarms per hour: {f(s['false_alarms_per_hour'])}" + (f" — {s['false_alarms_per_hour_note']}" if s['false_alarms_per_hour_note'] else ""))
    L.append("- By subtype: " + "; ".join(f"{k}: {v['false_lock_events']} false events / {v['recordings']} rec" for k, v in s["by_subtype"].items()))
    L.append("- By position: " + "; ".join(f"{k}: detected {v['detected']}/{v['positives']}, false events {v['false_lock_events']}" for k, v in s["by_position"].items()))
    return "\n".join(L) + "\n"


def plot_cm(cm, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_LABELS); ax.set_yticks([0, 1], CLASS_LABELS)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bin1")
    ap.add_argument("--tflite", default=None)
    ap.add_argument("--tag", default="keras")
    a = ap.parse_args()
    d = Path("models") / a.run
    if a.tflite:
        fn = lambda X: predict_tflite(a.tflite, X)
    else:
        import tensorflow as tf
        m = tf.keras.models.load_model(d / "model.keras")
        fn = lambda X: m.predict(X, verbose=0) if len(X) else np.zeros((0, 2))
    r = evaluate_run(d, fn, a.tag)
    (d / f"evaluation_{a.tag}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = to_markdown(r)
    (d / f"evaluation_{a.tag}.md").write_text(md, encoding="utf-8")
    plot_cm(r["window"]["confusion_matrix"], d / f"confusion_{a.tag}.png", f"{a.run} ({a.tag})")
    print(md)


if __name__ == "__main__":
    main()
