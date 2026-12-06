"""Train the HearDeLock CNN on validated Android recordings.

Split policy (no leakage between windows of the same recording):
  * --test-door D        : cross-door test (train/val on other doors, test on door D)
  * >= 3 sessions        : grouped split by session_id (random seeds tried until every class is present)
  * otherwise            : clip-level stratified split (windows of one clip never cross splits), flagged
                           as OPTIMISTIC because clips from one session share conditions.
Outputs to models/<run>/: model.keras, best.keras, config.json, split.json, history.csv, curves.png, arrays.npz

Usage: python -m src.training.train --root dataset/raw --run run1 [--epochs 60] [--test-door door_B]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from src.dataset.validate import validate
from src.preprocessing.features import CLASS_LABELS


def set_seed(s: int):
    import tensorflow as tf
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)


def split_rows(rows, seed, test_door=None, test_frac=0.2, val_frac=0.2):
    from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
    labels = np.array([r["label"] for r in rows])
    if test_door:
        test = [r for r in rows if r.get("door_id") == test_door]
        rest = [r for r in rows if r.get("door_id") != test_door]
        tr, va = split_rows(rest, seed, None, test_frac=val_frac, val_frac=0)[:2]
        return tr, va, test, f"cross-door (test door = {test_door})"
    groups = np.array([r.get("session_id", r["id"]) for r in rows])
    need = set(labels)
    if len(set(groups)) >= 3:
        for k in range(200):
            gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed + k)
            a, b = next(gss.split(rows, labels, groups))
            if set(labels[b]) != need:
                continue
            if val_frac == 0:
                return [rows[i] for i in a], [rows[i] for i in b], [], "grouped by session"
            sub = [rows[i] for i in a]
            sl, sg = labels[a], groups[a]
            if len(set(sg)) < 2:
                break
            gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed + k)
            c, d = next(gss2.split(sub, sl, sg))
            if set(sl[d]) == need and set(sl[c]) == need:
                return [sub[i] for i in c], [sub[i] for i in d], [rows[i] for i in b], "grouped by session"
    # Fallback: clip-level stratified split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    a, b = next(sss.split(np.zeros(len(rows)), labels))
    if val_frac == 0:
        return [rows[i] for i in a], [rows[i] for i in b], [], "clip-level (OPTIMISTIC)"
    sub = [rows[i] for i in a]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    c, d = next(sss2.split(np.zeros(len(sub)), labels[a]))
    return [sub[i] for i in c], [sub[i] for i in d], [rows[i] for i in b], "clip-level (OPTIMISTIC: sessions shared across splits)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/raw")
    ap.add_argument("--run", default="run1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-aug", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-door", default=None)
    a = ap.parse_args()

    set_seed(a.seed)
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    from src.training.model import build_model
    from src.training.prepare import build_windows, load_audio

    rep = validate(Path(a.root))
    from src.dataset.validate import load_metadata
    bad = set()
    for k, v in rep["issues"].items():
        if k in ("clipping_warning", "label_folder_mismatch", "wav_without_metadata"):
            continue
        bad.update(str(x).split(":")[0].split(" ==")[0] for x in v)
    rows = [r for r in load_metadata(Path(a.root)) if r["filename"] not in bad and r.get("label") in CLASS_LABELS and Path(r["_path"]).exists()]
    synthetic = bool(rep["synthetic"])
    if rep.get("legacy_label_counts"):
        print(f"excluded clips with legacy labels (not relabelled): {rep['legacy_label_counts']}")
    present = sorted({r["label"] for r in rows}, key=CLASS_LABELS.index)
    if len(rows) < 10 or len(present) < 2:
        raise SystemExit(f"Not enough valid clips to train ({len(rows)} clips, classes {present}).")
    tr, va, te, split_type = split_rows(rows, a.seed, a.test_door)
    print(f"split: {split_type}; clips train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    audio = load_audio(rows)
    rng = np.random.default_rng(a.seed)
    noise_pool = [audio[r["id"]] for r in tr if r["label"] == "other"]
    Xtr, ytr, _, _ = build_windows(tr, audio, rng, train=True, n_aug=a.n_aug, noise_pool=noise_pool)
    Xva, yva, _, idva = build_windows(va, audio, rng, train=False)
    Xte, yte, _, idte = build_windows(te, audio, rng, train=False) if te else (np.zeros((0, 98, 64, 1), np.float32), np.zeros(0, int), None, np.array([]))
    Xrep, _, _, _ = build_windows(tr, audio, rng, train=False)

    mean, var = float(Xtr.mean()), float(Xtr.var())
    model = build_model(mean, var, n_classes=len(CLASS_LABELS))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    classes_present = np.unique(ytr)
    cw = compute_class_weight("balanced", classes=classes_present, y=ytr)
    class_weight = {int(c): float(w) for c, w in zip(classes_present, cw)}

    out = Path("models") / a.run
    out.mkdir(parents=True, exist_ok=True)
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs, batch_size=a.batch,
                     class_weight=class_weight, callbacks=cbs, verbose=2)
    model.save(out / "model.keras")
    np.savez_compressed(out / "arrays.npz", Xte=Xte, yte=yte, idte=idte, Xva=Xva, yva=yva, idva=idva,
                        Xrep=Xrep[np.random.default_rng(0).permutation(len(Xrep))[:300]])

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = hist.history
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h["val_accuracy"], label="val"); ax[1].set_title("accuracy"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=120)

    cfg = {
        "run": a.run, "seed": a.seed, "epochs_requested": a.epochs, "epochs_trained": len(h["loss"]), "batch": a.batch,
        "n_aug": a.n_aug, "split_type": split_type, "test_door": a.test_door, "synthetic_data": synthetic,
        "class_order": CLASS_LABELS, "class_weight": class_weight, "norm_mean": mean, "norm_var": var,
        "params": int(model.count_params()), "dataset_root": a.root,
        "clips": {"train": len(tr), "val": len(va), "test": len(te)},
        "windows": {"train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte))},
        "dataset_counts": rep["class_counts"], "excluded_legacy_labels": rep.get("legacy_label_counts", {}), "sessions": rep["sessions"],
        "feature_spec": "16 kHz, 1 s, 400/160/512, periodic Hann, 64 HTK mel 0-8 kHz, ln(x+1e-6); see MODEL_DEVELOPMENT.md",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "split.json").write_text(json.dumps({"train": [r["id"] for r in tr], "val": [r["id"] for r in va], "test": [r["id"] for r in te]}, indent=1))
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
