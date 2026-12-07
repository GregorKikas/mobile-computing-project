"""Train the binary lock / not_lock classifier on real recordings with honest model selection.

1. Recordings are loaded non-destructively (dataset/labels.py: binary mapping, annotations, exclusions). Lock
   recordings without a melody interval are excluded ("needs annotation"); nothing is padded.
2. Final TEST set = one whole collection occasion (default: the latest occasion that has both classes), so test
   recordings share neither recording nor occasion with training. It is used ONLY by evaluate.py, never for selection.
   Alternatives: --test-position P (hold out a phone position) or --test-occasion none (no test set).
3. Model selection on the development set: StratifiedGroupKFold grouped by RECORDING (all windows of a recording in
   one fold). For every candidate (model.py) and fold the model is trained for --max-epochs with p(lock) of every
   validation window recorded after each epoch. Training length = epoch with the best mean validation macro-F1 over
   folds (this replaces early stopping on one tiny validation set, which failed in runs real1/real2); candidate = best
   mean validation macro-F1 at its epoch.
4. Decision rule (threshold T, consecutive windows K) = best event-level F1 of the complete-session replay
   (evaluation/session.py) on the out-of-fold predictions of the selected candidate.
5. Final model = selected candidate trained on ALL development recordings for the selected number of epochs.
Class imbalance: balanced class weights in the loss; at most --cap-neg not_lock windows per recording.

Writes models/<run>/: model.keras, config.json, cv_report.md, arrays.npz (test windows, all test session windows,
representative training windows for int8 calibration).

Usage: python -m src.training.train --root dataset/raw/<export> --run bin1 --exclude <json> --annotations <json> ...
       [--candidates linear,cnn_small,cnn] [--folds 5] [--max-epochs 40] [--test-position pocket] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from src.preprocessing.features import (CLASS_LABELS, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, STREAM_HOP_SAMPLES,
                                        WIN_LENGTH, WINDOW_SAMPLES)

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CONSECUTIVE = [1, 2]


def set_seed(s: int):
    import tensorflow as tf
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)


def usable(recs):
    out = []
    for r in recs:
        if r.excluded:
            continue
        if r.num_samples < WINDOW_SAMPLES:
            r.excluded = "shorter than one 1 s window"; continue
        if r.label == "lock" and r.melody is None:
            r.excluded = "lock recording without a melody interval (needs annotation)"; continue
        out.append(r)
    return out


def split_dev_test(recs, test_occasion: str = "auto", test_position: str | None = None):
    if test_position:
        te = [r for r in recs if r.position == test_position]
        return [r for r in recs if r.position != test_position], te, f"test = phone position '{test_position}'"
    if test_occasion == "none":
        return recs, [], "no test set"
    occs = sorted({r.occasion for r in recs}, key=lambda o: max(r.timestamp_ms for r in recs if r.occasion == o))

    def ok(o):
        te = [r for r in recs if r.occasion == o]; dev = [r for r in recs if r.occasion != o]
        return {r.label for r in te} == set(CLASS_LABELS) and {r.label for r in dev} == set(CLASS_LABELS)
    choice = next((o for o in reversed(occs) if ok(o)), None) if test_occasion == "auto" else test_occasion
    if choice is None or not ok(choice):
        raise SystemExit(f"no collection occasion can be held out with both classes on both sides (occasions: {occs})")
    return ([r for r in recs if r.occasion != choice], [r for r in recs if r.occasion == choice],
            f"test = collection occasion {choice} (held out; not used for model selection)")


USED_EVALUATION_FILE = Path("dataset/raw/evaluation_history.json")


def check_test_not_used(test, history: Path = USED_EVALUATION_FILE) -> None:
    """Refuses a final test set that contains recordings of an already-used evaluation occasion
    (dataset/raw/evaluation_history.json): such data is development data and cannot be an independent test again."""
    if not test or not history.exists():
        return
    used = {Path(f).name for v in json.loads(history.read_text(encoding="utf-8")).values() for f in v.get("recordings", [])}
    hit = sorted(Path(r.filename).name for r in test if Path(r.filename).name in used)
    if hit:
        raise SystemExit(f"refused: {len(hit)} test recording(s) belong to an already-used evaluation occasion ({history}); "
                         f"they are development data now. Hold out a NEW collection occasion, or use --test-occasion none "
                         f"(e.g. {hit[:3]})")


def macro_f1(y, p_lock, t=0.5):
    from sklearn.metrics import f1_score
    pred = np.where(p_lock >= t, 0, 1)
    return float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0))


def class_weights(y):
    from sklearn.utils.class_weight import compute_class_weight
    cl = np.unique(y)
    return {int(c): float(w) for c, w in zip(cl, compute_class_weight("balanced", classes=cl, y=y))}


def session_inputs(recs, audio):
    """All windows (including ambiguous ones) of every recording, as the phone would see them."""
    from src.preprocessing.features import log_mel
    from src.training.prepare import crop
    from src.training.windows import window_starts
    X, rid, st = [], [], []
    for r in recs:
        for s in window_starts(r.num_samples):
            X.append(log_mel(crop(audio[r.id], s))[..., None]); rid.append(r.id); st.append(s / SAMPLE_RATE)
    return (np.stack(X).astype(np.float32) if X else np.zeros((0, 98, 64, 1), np.float32)), np.array(rid), np.array(st)


def rec_table(recs):
    return [{"id": r.id, "filename": r.filename, "label": r.label, "original_label": r.original_label, "subtype": r.subtype,
             "position": r.position, "occasion": r.occasion, "duration_s": r.duration_s,
             "melody": list(r.melody) if r.melody else None, "melody_source": r.melody_source} for r in recs]


def choose_decision(recs, rid, st, p):
    from src.evaluation.session import evaluate_sessions
    table = rec_table(recs)
    by = {r["id"]: (st[rid == r["id"]], p[rid == r["id"]]) for r in table}
    best, grid = None, []
    for k in CONSECUTIVE:
        for t in THRESHOLDS:
            ev = evaluate_sessions(table, by, t, k)
            key = (ev["event_f1"] or 0.0, -(ev["negative_recordings_with_false_event"] + ev["false_early_events"]), t, -k)
            grid.append({"threshold": t, "consecutive": k, "event_f1": ev["event_f1"], "detected": ev["detected"],
                         "positives": ev["positive_recordings"], "false_events": ev["negative_recordings_with_false_event"],
                         "false_early": ev["false_early_events"]})
            if best is None or key > best[0]:
                best = (key, t, k)
    return best[1], best[2], grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", default="bin1")
    ap.add_argument("--exclude", action="append", default=[], help='JSON {"<filename>": "<reason>"} (repeatable)')
    ap.add_argument("--annotations", action="append", default=[], help="annotation sidecar JSON (repeatable; later wins)")
    ap.add_argument("--test-occasion", default="auto")
    ap.add_argument("--test-position", default=None)
    ap.add_argument("--candidates", default="linear,cnn_small,cnn")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-aug", type=int, default=2)
    ap.add_argument("--cap-neg", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from src.dataset.labels import load_recordings, summary
    from src.dataset.validate import validate
    rep = validate(Path(a.root))
    if rep["synthetic"]:
        print("NOTE: SYNTHETIC smoke-test data: the run is flagged and can never be exported.")
    all_recs = load_recordings(a.root, a.exclude, a.annotations)
    bad = {str(x).split(":")[0] for k, v in rep["issues"].items() if k not in ("clipping_warning", "label_folder_mismatch", "wav_without_metadata") for x in v}
    for r in all_recs:
        if r.filename in bad and not r.excluded:
            r.excluded = "failed validation"
    recs = usable(all_recs)
    dev, test, split_type = split_dev_test(recs, a.test_occasion, a.test_position)
    check_test_not_used(test)
    print(json.dumps(summary(all_recs), indent=1))
    print(f"split: {split_type}; recordings dev/test = {len(dev)}/{len(test)}")
    for name, part in (("dev", dev), ("test", test)):
        print(f"  {name}: {dict(Counter(r.label for r in part))} positions {dict(Counter(r.position for r in part))} occasions {sorted({r.occasion for r in part})}")

    from src.training.prepare import build_windows, load_audio
    audio = load_audio(dev + test)
    rng = np.random.default_rng(a.seed)
    if a.dry_run:
        for name, part in (("dev", dev), ("test", test)):
            w = build_windows(part, audio, rng, train=False)
            print(f"  {name} windows: lock {int((w.y == 0).sum())}, not_lock {int((w.y == 1).sum())}, ambiguous dropped {w.ambiguous_dropped}")
        print("dry run: no model trained"); return

    set_seed(a.seed)
    import tensorflow as tf
    from sklearn.model_selection import StratifiedGroupKFold
    from src.training.model import build_model

    out = Path("models") / a.run
    out.mkdir(parents=True, exist_ok=True)
    noise = [audio[r.id] for r in dev if r.label == "not_lock"]
    folds = min(a.folds, sum(r.label == "lock" for r in dev))
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=a.seed)
    dev_y = np.array([r.y for r in dev]); dev_g = np.array([r.id for r in dev])
    fold_idx = list(sgkf.split(np.zeros(len(dev)), dev_y, dev_g))
    sx, srid, sst = session_inputs(dev, audio)                     # every window of every dev recording

    cv = {}
    for cand in a.candidates.split(","):
        curves, oof = [], {}
        for f, (tri, vai) in enumerate(fold_idx):
            set_seed(a.seed + f)
            tr = [dev[i] for i in tri]; va = [dev[i] for i in vai]
            wtr = build_windows(tr, audio, np.random.default_rng(a.seed + f), train=True, n_aug=a.n_aug, cap_negatives=a.cap_neg, noise_pool=noise)
            wva = build_windows(va, audio, rng, train=False)
            vmask = np.isin(srid, [r.id for r in va])
            model = build_model(float(wtr.X.mean()), float(wtr.X.var()), cand)
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
            cw = class_weights(wtr.y)
            f1s, sess = [], []
            for _ in range(a.max_epochs):
                model.fit(wtr.X, wtr.y, epochs=1, batch_size=a.batch, class_weight=cw, verbose=0, shuffle=True)
                f1s.append(macro_f1(wva.y, model.predict(wva.X, verbose=0)[:, 0]) if len(wva.y) else 0.0)
                sess.append(model.predict(sx[vmask], verbose=0)[:, 0])
            curves.append(f1s)
            oof[f] = (vmask, sess)
            print(f"  {cand} fold {f + 1}/{folds}: best val macro-F1 {max(f1s):.3f} at epoch {int(np.argmax(f1s)) + 1}", flush=True)
        mean = np.mean(curves, axis=0)
        best_ep = int(np.argmax(mean))
        p_oof = np.zeros(len(srid), np.float32)
        for vmask, sess in oof.values():
            p_oof[vmask] = sess[best_ep]
        cv[cand] = {"mean_val_macro_f1_curve": [round(float(v), 4) for v in mean], "best_epoch": best_ep + 1,
                    "cv_macro_f1": float(mean[best_ep]), "fold_macro_f1_at_best": [round(float(c[best_ep]), 4) for c in curves],
                    "params": int(build_model(0.0, 1.0, cand).count_params()), "_oof": p_oof}
        print(f"{cand}: CV macro-F1 {mean[best_ep]:.3f} at epoch {best_ep + 1}", flush=True)

    selected = max(cv, key=lambda c: (round(cv[c]["cv_macro_f1"], 3), -cv[c]["params"]))
    T, K, grid = choose_decision(dev, srid, sst, cv[selected]["_oof"])
    print(f"selected {selected} ({cv[selected]['best_epoch']} epochs); decision rule p(lock) >= {T}, {K} consecutive window(s)")

    set_seed(a.seed)
    wdev = build_windows(dev, audio, np.random.default_rng(a.seed), train=True, n_aug=a.n_aug, cap_negatives=a.cap_neg, noise_pool=noise)
    mean_, var_ = float(wdev.X.mean()), float(wdev.X.var())
    model = build_model(mean_, var_, selected)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = class_weights(wdev.y)
    model.fit(wdev.X, wdev.y, epochs=cv[selected]["best_epoch"], batch_size=a.batch, class_weight=cw, verbose=0, shuffle=True)
    model.save(out / "model.keras")

    wte = build_windows(test, audio, rng, train=False)
    tx, trid, tst = session_inputs(test, audio)
    rep_idx = np.random.default_rng(0).permutation(len(wdev.X))[:300]
    np.savez_compressed(out / "arrays.npz", Xte=wte.X, yte=wte.y, rte=wte.rec, ste=wte.start, subte=wte.subtype, poste=wte.position,
                        Xs=tx, rs=trid, ss=tst, Xrep=wdev.X[rep_idx])
    for c in cv.values():
        c.pop("_oof")
    cfg = {
        "run": a.run, "task": "binary: does the window contain the locking melody?", "class_order": CLASS_LABELS,
        "synthetic_data": bool(rep["synthetic"]), "dataset_root": a.root, "exclusions": a.exclude, "annotations": a.annotations,
        "split_type": split_type, "seed": a.seed,
        "window": {"samples": WINDOW_SAMPLES, "hop_samples": STREAM_HOP_SAMPLES, "sample_rate": SAMPLE_RATE},
        "feature_spec": f"{SAMPLE_RATE} Hz, 1 s window every 0.5 s; log-mel {WIN_LENGTH}/{HOP_LENGTH}/{N_FFT}, {N_MELS} HTK mel 0-8 kHz, ln(x+1e-6)",
        "selected_model": selected, "epochs": cv[selected]["best_epoch"], "params": int(model.count_params()),
        "decision": {"threshold": T, "consecutive": K, "selected_on": "out-of-fold complete-session replay of the development set"},
        "cv": cv, "decision_grid": grid, "norm_mean": mean_, "norm_var": var_, "class_weight": cw, "n_aug": a.n_aug, "cap_negatives": a.cap_neg,
        "recordings": {"dev": rec_table(dev), "test": rec_table(test),
                       "excluded": {r.filename: r.excluded for r in all_recs if r.excluded}},
        "windows": {"dev_train": int(len(wdev.y)), "dev_train_lock": int((wdev.y == 0).sum()), "test": int(len(wte.y)),
                    "test_lock": int((wte.y == 0).sum()), "test_ambiguous_dropped": wte.ambiguous_dropped, "test_session_windows": int(len(trid))},
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    L = [f"# Model selection — {a.run}\n", f"Split: {split_type}. Development recordings: {len(dev)}; CV folds: {folds} (grouped by recording).\n",
         "| Candidate | Params | Best epoch | CV macro-F1 (window, mean over folds) | Per fold |", "|---|---|---|---|---|"]
    for c, v in cv.items():
        L.append(f"| {c}{' **(selected)**' if c == selected else ''} | {v['params']} | {v['best_epoch']} | {v['cv_macro_f1']:.3f} | {v['fold_macro_f1_at_best']} |")
    L.append(f"\nDecision rule (out-of-fold session replay): p(lock) ≥ {T}, {K} consecutive window(s).\n")
    L.append("| T | K | event F1 | detected / positives | negatives with false event | false early events |\n|---|---|---|---|---|---|")
    for g in grid:
        L.append(f"| {g['threshold']} | {g['consecutive']} | {g['event_f1'] if g['event_f1'] is None else round(g['event_f1'], 3)} | {g['detected']}/{g['positives']} | {g['false_events']} | {g['false_early']} |")
    (out / "cv_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
