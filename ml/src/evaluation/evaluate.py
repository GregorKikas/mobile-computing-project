"""Evaluates a trained run (Keras or TFLite) on its held-out test windows.

Reports per-class precision/recall/F1, macro-F1, confusion matrix, false-positive analysis and
false alarms per hour of negative audio (only when >= 10 min of 'other' audio is in the test split).
Writes models/<run>/evaluation_<tag>.{json,md} and confusion_<tag>.png.

Usage: python -m src.evaluation.evaluate --run run1 [--tflite models/run1/model_int8.tflite --tag int8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.preprocessing.features import CLASS_LABELS

CONF_THRESHOLD = 0.6  # same as EventStateMachine.Config.minConfidence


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
    return np.array(out)


def evaluate(probs: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    pred = probs.argmax(1)
    labels = list(range(len(CLASS_LABELS)))
    rep = classification_report(y, pred, labels=labels, target_names=CLASS_LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    other = CLASS_LABELS.index("other")
    conf = probs.max(1)
    fp = [(str(ids[k]), CLASS_LABELS[pred[k]], float(conf[k])) for k in range(len(y))
          if y[k] == other and pred[k] != other and conf[k] >= CONF_THRESHOLD]
    neg_clips = len({ids[k] for k in range(len(y)) if y[k] == other})
    neg_minutes = neg_clips * 3 / 60
    return {
        "n_windows": int(len(y)), "n_clips": int(len(set(ids.tolist()))),
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "macro_f1": float(f1_score(y, pred, labels=[l for l in labels if (y == l).any()], average="macro", zero_division=0)) if len(y) else None,
        "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in CLASS_LABELS},
        "confusion_matrix": cm.tolist(),
        "false_positive_windows_on_other": fp,
        "negative_audio_minutes": neg_minutes,
        "false_alarms_per_hour": (len(fp) / (neg_minutes / 60)) if neg_minutes >= 10 else None,
        "false_alarms_note": None if neg_minutes >= 10 else f"Insufficient negative audio in test split ({neg_minutes:.1f} min < 10 min): false alarms/hour not reported.",
    }


def to_markdown(r: dict, title: str, cfg: dict) -> str:
    L = [f"## {title}\n"]
    if cfg.get("synthetic_data"):
        L.append("> **SYNTHETIC SMOKE TEST — pipeline check only, NOT a model result.**\n")
    L.append(f"Split: {cfg.get('split_type')}. Test windows: {r['n_windows']} from {r['n_clips']} clips.\n")
    L.append(f"Accuracy {r['accuracy']:.3f} · **macro-F1 {r['macro_f1']:.3f}**\n" if r["accuracy"] is not None else "No test data.\n")
    L.append("| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|")
    for c, m in r["per_class"].items():
        L.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1-score']:.3f} | {int(m['support'])} |")
    L.append("\nConfusion matrix (rows = true, cols = predicted, order " + ", ".join(CLASS_LABELS) + "):\n```")
    L += [" ".join(f"{v:4d}" for v in row) for row in r["confusion_matrix"]]
    L.append("```")
    L.append(f"\nFalse positives on 'other' (conf ≥ {CONF_THRESHOLD}): {len(r['false_positive_windows_on_other'])}")
    for fp in r["false_positive_windows_on_other"][:10]:
        L.append(f"- clip {fp[0]} → {fp[1]} ({fp[2]:.2f})")
    L.append("\nFalse alarms/hour: " + (f"{r['false_alarms_per_hour']:.2f}" if r["false_alarms_per_hour"] is not None else r["false_alarms_note"]))
    return "\n".join(L) + "\n"


def plot_cm(cm, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_LABELS)), CLASS_LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_LABELS)), CLASS_LABELS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--tflite", default=None)
    ap.add_argument("--tag", default="keras")
    a = ap.parse_args()
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text())
    arr = np.load(d / "arrays.npz", allow_pickle=True)
    X, y, ids = arr["Xte"], arr["yte"], arr["idte"]
    if len(y) == 0:
        raise SystemExit("No test split (cross-door run without test door?)")
    if a.tflite:
        probs = predict_tflite(a.tflite, X)
    else:
        import tensorflow as tf
        probs = tf.keras.models.load_model(d / "model.keras").predict(X, verbose=0)
    r = evaluate(probs, y, ids)
    (d / f"evaluation_{a.tag}.json").write_text(json.dumps(r, indent=2))
    md = to_markdown(r, f"Evaluation — {a.run} ({a.tag})", cfg)
    (d / f"evaluation_{a.tag}.md").write_text(md, encoding="utf-8")
    plot_cm(r["confusion_matrix"], d / f"confusion_{a.tag}.png", f"{a.run} ({a.tag})")
    print(md)


if __name__ == "__main__":
    main()
