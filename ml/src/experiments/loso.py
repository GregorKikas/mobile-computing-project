"""Controlled experiments (2026-12-07): volume augmentation, real-background mixing at melody-to-background ratios,
and input normalisation, all compared with LEAVE-ONE-SESSION-OUT cross-validation.

Nothing here touches bin1/bin2, the production monitoring assets or the original data. Every configuration writes
to models/exp_loso_20261207/<config>/. No final test exists: the 2026-12-06 23:22-23:54 occasion was used as bin2's
held-out test and for the error analysis (dataset/raw/evaluation_history.json), so it is DEVELOPMENT data here. Its
fold is reported separately and flagged "design-informed": the new augmentations were designed after inspecting its
errors, so its fold favours them. The next final test must be a new collection occasion.

Protocol (identical for every configuration; only the factor under test changes):
* Data: export heardelock_dataset_20261206_235403 with the bin2 sidecars + the reviewed 23:41:04 interval; Door 1 only.
* Folds: one per collection occasion (session). Train on the other sessions, validate on the held-out one. Session
  occ0 has no lock recording (its fold measures only false positives); occ3 has 2 lock + 2 not_lock recordings.
* Model: the four-block CNN (bin2's architecture), --max-epochs per fold, predictions of every validation window
  (labelled windows and all session windows) after every epoch.
* Epoch = best pooled out-of-fold window macro-F1 (p >= 0.5); threshold T and K = best event-level F1 of the pooled
  out-of-fold session replay (train.choose_decision). Results are reported at that T and at bin2's fixed T = 0.80.
  T is chosen on the same out-of-fold predictions it is reported on (all configurations alike), so absolute
  numbers are optimistic; the COMPARISON between configurations is the purpose.
* Augmentation sources come from the training sessions of each fold only.
* Stress tests per fold, built from the VALIDATION session only, identical for every configuration (fixed seed):
  validation lock windows mixed with that session's own background at 5/10/15/20 dB melody-to-background ratio,
  validation not_lock windows with the same background levels, and both scaled by -20/-10/0/+10/+20 dB (peak-limited).

Usage:  python -m src.experiments.loso --config E0_baseline [--max-epochs 30] [--threads 4]
        python -m src.experiments.loso --report
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("models/exp_loso_20261207")
RAW = "dataset/raw/"
DATA = {
    "root": RAW + "heardelock_dataset_20261206_235403",
    "exclude": [RAW + "exclusions_20261206_235403.json"],
    "annotations": [RAW + a for a in ("annotations_auto_20261206_200728.json", "annotations_subtypes_20261206_200728.json",
                                       "annotations_reviewed_20261207.json", "annotations_quality_20261206_235403.json")],
}
SNR_LEVELS = [5, 10, 15, 20]
GAINS = [-20, -10, 0, 10, 20]
CONFIGS = {
    "E0_baseline":            {"gain_db": 6,  "snr": False, "norm": "global", "what": "bin2 recipe (gain +-6 dB, global normalisation)"},
    "E1_gain12":              {"gain_db": 12, "snr": False, "norm": "global", "what": "gain +-12 dB"},
    "E2_gain20":              {"gain_db": 20, "snr": False, "norm": "global", "what": "gain +-20 dB"},
    "E3_bgsnr":               {"gain_db": 6,  "snr": True,  "norm": "global", "what": "+ real background at 5/10/15/20 dB"},
    "E4_norm_window":         {"gain_db": 6,  "snr": False, "norm": "window", "what": "per-window level normalisation"},
    "E5_norm_band":           {"gain_db": 6,  "snr": False, "norm": "band",   "what": "per-band (time-mean) normalisation"},
    "E6_gain20_bgsnr":        {"gain_db": 20, "snr": True,  "norm": "global", "what": "gain +-20 dB + background mixing"},
    "E7_gain20_bgsnr_window": {"gain_db": 20, "snr": True,  "norm": "window", "what": "gain +-20 dB + background mixing + per-window norm"},
}
BG_SUBTYPES = (None, "unspecified", "background", "door_open")


def has_tone_group(x) -> bool:
    from src.dataset.annotate_lock import tone_groups, tone_notes
    return any(len(g) >= 3 for g in tone_groups(tone_notes(x)))


def load():
    from src.dataset.labels import load_recordings
    from src.training.prepare import load_audio
    from src.training.train import usable
    recs = usable(load_recordings(DATA["root"], DATA["exclude"], DATA["annotations"]))
    audio = load_audio(recs)
    used = {Path(f).name for f in json.loads(Path(RAW + "evaluation_history.json").read_text(encoding="utf-8")).popitem()[1]["recordings"]}
    tonal = {r.id: has_tone_group(audio[r.id]) for r in recs if r.label == "not_lock"}
    return recs, audio, tonal, used


def bg_ok(r, tonal) -> bool:
    """Real background usable for mixing: not_lock, no ambiguous (lock-tone) region, no keypad/door-close, no tone group."""
    return r.label == "not_lock" and not r.ambiguous and r.subtype in BG_SUBTYPES and not tonal[r.id]


def stress_inputs(val, audio, tonal, train_mel_powers, seed):
    """Validation-session-only stress windows (identical for every configuration)."""
    from src.preprocessing.features import log_mel
    from src.training.prepare import apply_gain, crop, melody_power, mix_background
    from src.training.windows import labelled_windows
    rng = np.random.default_rng(seed)
    lockw = [(r, s) for r in val if r.label == "lock" for s, lab in labelled_windows(r) if lab == "lock"]
    negw = [(r, s) for r in val if r.label == "not_lock" for s, lab in labelled_windows(r) if lab == "not_lock"]
    if len(negw) > 200:
        negw = [negw[i] for i in sorted(rng.choice(len(negw), 200, replace=False))]
    pool = [audio[r.id] for r in val if bg_ok(r, tonal)]
    val_mp = [melody_power(audio[r.id], r.melody) for r in val if r.label == "lock"]
    neg_ref = float(np.median(val_mp or train_mel_powers))
    X, meta = [], []
    def add(w, kind, cond, r):
        X.append(log_mel(np.asarray(w, np.float32))[..., None]); meta.append((kind, cond, r.position, r.subtype or "", r.id))
    for kind, wins in (("lock", lockw), ("neg", negw)):
        for r, s in wins:
            base = crop(audio[r.id], s).astype(np.float64)
            for g in GAINS:
                add(apply_gain(base, g, True), kind, f"gain{g:+d}", r)
            if pool:
                ref = melody_power(audio[r.id], r.melody) if kind == "lock" else neg_ref
                for lv in SNR_LEVELS:
                    n = pool[rng.integers(len(pool))]; n = crop(n, int(rng.integers(0, max(1, len(n) - 16000))))
                    add(apply_gain(mix_background(base, ref, n, lv), 0, True), kind, f"snr{lv}", r)
    Xs = np.stack(X).astype(np.float32) if X else np.zeros((0, 98, 64, 1), np.float32)
    return Xs, meta, len(pool)


def run(config: str, max_epochs: int, threads: int):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads); tf.config.threading.set_inter_op_parallelism_threads(2)
    from src.training.model import build_model, pre_normalise
    from src.training.prepare import build_windows, melody_power
    from src.training.train import class_weights, session_inputs, set_seed
    cfg = CONFIGS[config]; out = OUT / config; out.mkdir(parents=True, exist_ok=True)
    recs, audio, tonal, used = load()
    sessions = sorted({r.occasion for r in recs}, key=lambda o: min(r.timestamp_ms for r in recs if r.occasion == o))
    t0 = time.time(); folds = []
    for fi, s in enumerate(sessions):
        tr = [r for r in recs if r.occasion != s]; va = [r for r in recs if r.occasion == s]
        seed = 42 + fi; set_seed(seed)
        aug = {"gain_db": cfg["gain_db"], "avoid_clipping": True}
        mp = [melody_power(audio[r.id], r.melody) for r in tr if r.label == "lock"]
        if cfg["snr"]:
            aug.update(snr_levels=SNR_LEVELS, snr_pool=[audio[r.id] for r in tr if bg_ok(r, tonal)], mel_powers=mp)
        noise = [audio[r.id] for r in tr if r.label == "not_lock"]
        wtr = build_windows(tr, audio, np.random.default_rng(seed), train=True, n_aug=2, cap_negatives=40, noise_pool=noise, aug=aug)
        wva = build_windows(va, audio, np.random.default_rng(0), train=False)
        sx, srid, sst = session_inputs(va, audio)
        stx, stmeta, npool = stress_inputs(va, audio, tonal, mp, 1000 + fi)
        Xn = pre_normalise(wtr.X, cfg["norm"])
        model = build_model(float(Xn.mean()), float(Xn.var()), "cnn", norm=cfg["norm"])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
        cw = class_weights(wtr.y)
        pv, ps, pst = [], [], []
        for _ in range(max_epochs):
            model.fit(wtr.X, wtr.y, epochs=1, batch_size=32, class_weight=cw, verbose=0, shuffle=True)
            pv.append(model.predict(wva.X, verbose=0)[:, 0] if len(wva.y) else np.zeros(0))
            ps.append(model.predict(sx, verbose=0)[:, 0])
            pst.append(model.predict(stx, verbose=0)[:, 0] if len(stx) else np.zeros(0))
        folds.append({"session": s, "train_windows": int(len(wtr.y)), "train_lock_windows": int((wtr.y == 0).sum()),
                      "val": {"y": wva.y, "sub": wva.subtype, "pos": wva.position, "rec": wva.rec, "p": np.array(pv)},
                      "sess": {"rid": srid, "st": sst, "p": np.array(ps)},
                      "stress": {"meta": stmeta, "p": np.array(pst), "pool_recordings": npool},
                      "val_recs": [r.id for r in va]})
        print(f"{config} fold {fi + 1}/{len(sessions)} ({s}): {len(wtr.y)} training windows "
              f"({int((wtr.y == 0).sum())} lock), {time.time() - t0:.0f} s", flush=True)
        if fi == len(sessions) - 1:
            cost = model_cost(model, wtr.X, wva.X if len(wva.y) else sx)
    np.save(out / "folds.npy", np.array(folds, dtype=object), allow_pickle=True)
    res = summarise(config, recs, used, folds)
    res["model_cost"] = cost; res["max_epochs"] = max_epochs; res["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("config", "epoch", "decision", "headline")}, indent=1, default=float))


def model_cost(model, Xtrain, Xval) -> dict:
    """FP32 / INT8 TFLite size, INT8 agreement and host (PC, NOT phone) latency of one fold's final model."""
    import tempfile
    from src.evaluation.evaluate import predict_tflite
    from src.quantization.quantize import convert
    import tensorflow as tf
    rep = Xtrain[np.random.default_rng(0).permutation(len(Xtrain))[:300]]
    sample = Xval[:200]
    res = {"params": int(model.count_params())}
    pk = model.predict(sample, verbose=0)[:, 0]
    for mode in ("fp32", "int8"):
        b = convert(model, mode, rep)
        p = Path(tempfile.mkdtemp()) / f"m_{mode}.tflite"; p.write_bytes(b)
        q = predict_tflite(str(p), sample)[:, 0]
        it = tf.lite.Interpreter(model_path=str(p), num_threads=2); it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        x = sample[:1]
        if i["dtype"] == np.int8:
            sc, zp = i["quantization"]; x = np.clip(np.round(x / sc + zp), -128, 127).astype(np.int8)
        for _ in range(20):
            it.set_tensor(i["index"], x); it.invoke()
        ts = []
        for _ in range(200):
            t = time.perf_counter(); it.set_tensor(i["index"], x); it.invoke(); ts.append((time.perf_counter() - t) * 1e3)
        res[mode] = {"size_bytes": len(b), "host_latency_ms_median": round(float(np.median(ts)), 3), "host_latency_ms_p95": round(float(np.percentile(ts, 95)), 3),
                     "agreement_with_keras": round(float(np.mean((q >= 0.5) == (pk >= 0.5))), 4), "max_abs_diff": round(float(np.max(np.abs(q - pk))), 4)}
    return res


def _window_block(p, y, sub, pos, T):
    from src.evaluation.evaluate import window_metrics
    w = window_metrics(p, y, T, sub, pos)
    lk = y == 0
    w["lock_recall_by_position"] = {ps: (int(((p >= T) & lk & (pos == ps)).sum()), int((lk & (pos == ps)).sum())) for ps in sorted(set(pos[lk]))}
    return w


def summarise(config, recs, used, folds, fixed_T: float = 0.8) -> dict:
    from src.evaluation.evaluate import window_metrics
    from src.evaluation.session import evaluate_sessions
    from src.training.train import choose_decision, rec_table
    E = len(folds[0]["val"]["p"])
    y = np.concatenate([f["val"]["y"] for f in folds]); sub = np.concatenate([f["val"]["sub"] for f in folds])
    pos = np.concatenate([f["val"]["pos"] for f in folds]); rec = np.concatenate([f["val"]["rec"] for f in folds])
    curve = [window_metrics(np.concatenate([f["val"]["p"][e] for f in folds]), y, 0.5)["macro_f1"] for e in range(E)]
    e = int(np.argmax(curve))
    pw = np.concatenate([f["val"]["p"][e] for f in folds])
    rid = np.concatenate([f["sess"]["rid"] for f in folds]); st = np.concatenate([f["sess"]["st"] for f in folds])
    ps = np.concatenate([f["sess"]["p"][e] for f in folds])
    T, K, grid = choose_decision(recs, rid, st, ps)
    table = rec_table(recs); by = {r["id"]: (st[rid == r["id"]], ps[rid == r["id"]]) for r in table}
    fn_of = {r.id: Path(r.filename).name for r in recs}
    def block(T_, K_, keep=None):
        m = np.ones(len(y), bool) if keep is None else np.isin(rec, list(keep))
        tb = table if keep is None else [r for r in table if r["id"] in keep]
        sess = evaluate_sessions(tb, {r["id"]: by[r["id"]] for r in tb}, T_, K_)
        return {"window": _window_block(pw[m], y[m], sub[m], pos[m], T_), "session": sess}
    not_used = {r.id for r in recs if fn_of[r.id] not in used}
    per_fold = []
    for f in folds:
        fy = f["val"]["y"]; fp = f["val"]["p"][e]
        tb = [r for r in table if r["id"] in set(f["val_recs"])]
        se = evaluate_sessions(tb, {r["id"]: by[r["id"]] for r in tb}, T, K)
        per_fold.append({"session": f["session"], "design_informed": all(fn_of[i] in used for i in f["val_recs"]),
                         "lock_recordings": sum(r["label"] == "lock" for r in tb), "not_lock_recordings": sum(r["label"] == "not_lock" for r in tb),
                         "lock_windows": int((fy == 0).sum()), "not_lock_windows": int((fy == 1).sum()),
                         "lock_windows_detected": int(((fp >= T) & (fy == 0)).sum()), "false_positive_windows": int(((fp >= T) & (fy == 1)).sum()),
                         "lock_recordings_detected": se["detected"], "negatives_with_false_event": se["negative_recordings_with_false_event"],
                         "train_windows": f["train_windows"], "train_lock_windows": f["train_lock_windows"]})
    # stress: pooled over folds at T
    st_rows = [(m, f["stress"]["p"][e][i]) for f in folds for i, m in enumerate(f["stress"]["meta"])]
    stress = {}
    for cond in [f"gain{g:+d}" for g in GAINS] + [f"snr{lv}" for lv in SNR_LEVELS]:
        lk = [(m, p) for m, p in st_rows if m[0] == "lock" and m[1] == cond]; ng = [(m, p) for m, p in st_rows if m[0] == "neg" and m[1] == cond]
        stress[cond] = {"lock_detected": sum(p >= T for _, p in lk), "lock_windows": len(lk),
                        "lock_by_position": {ps_: (sum(p >= T for m, p in lk if m[2] == ps_), sum(1 for m, p in lk if m[2] == ps_)) for ps_ in ("hand", "pocket")},
                        "neg_false_positives": sum(p >= T for _, p in ng), "neg_windows": len(ng)}
    main = block(T, K); excl = block(T, K, not_used); fixed = block(fixed_T, 1)
    sp = main["session"]["by_position"]
    headline = {"T": T, "K": K,
                "pocket_recordings_detected": f"{sp.get('pocket', {}).get('detected', 0)}/{sp.get('pocket', {}).get('positives', 0)}",
                "hand_recordings_detected": f"{sp.get('hand', {}).get('detected', 0)}/{sp.get('hand', {}).get('positives', 0)}",
                "window_precision": main["window"]["precision"], "window_recall": main["window"]["recall"], "macro_f1": main["window"]["macro_f1"],
                "false_positive_windows": main["window"]["false_positives"], "negatives_with_false_event": main["session"]["negative_recordings_with_false_event"]}
    return {"config": config, "what": CONFIGS[config]["what"], "epoch": e + 1, "curve": [round(c, 4) for c in curve],
            "decision": {"threshold": T, "consecutive": K, "grid": grid}, "headline": headline, "all_sessions": main,
            "excluding_design_informed_session": excl, "at_fixed_T_0.80": fixed, "per_fold": per_fold, "stress": stress}


def report():
    rows = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/results.json"))}
    f = lambda v: "–" if v is None else f"{v:.3f}"
    pr = lambda d: f"{d[0]}/{d[1]}"
    L = ["# Controlled LOSO experiments (2026-12-07): EXPERIMENTAL, no model selected for production\n",
         "Leave-one-session-out cross-validation on development data only (5 sessions, Door 1). The 23:22-23:54 session (occ4) was "
         "bin2's held-out test and was used for the error analysis: here it is a development fold, flagged *design-informed*. "
         "Epoch and threshold are chosen on the pooled out-of-fold predictions they are reported on (same for every "
         "configuration): absolute numbers are optimistic, comparisons are the purpose. No independent final test exists yet.\n"]
    any_r = next(iter(rows.values()))
    L.append("## Folds\n\n| Session | Lock rec. | Not_lock rec. | Lock windows | Not_lock windows | Note |\n|---|---|---|---|---|---|")
    for pf in any_r["per_fold"]:
        note = "no lock recording: measures false positives only" if pf["lock_recordings"] == 0 else ("design-informed (bin2 test + error analysis)" if pf["design_informed"] else ("very small" if pf["lock_recordings"] + pf["not_lock_recordings"] < 10 else ""))
        L.append(f"| {pf['session']} | {pf['lock_recordings']} | {pf['not_lock_recordings']} | {pf['lock_windows']} | {pf['not_lock_windows']} | {note} |")
    L.append("\n## Main comparison (all 5 folds pooled, threshold chosen per configuration)\n")
    L.append("| Config | Change | Epoch | T, K | Pocket rec. detected | Hand rec. detected | Window precision | Window recall | Macro-F1 | FP windows | Neg. rec. with false event | CM [[TP,FN],[FP,TN]] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        h = r["headline"]; w = r["all_sessions"]["window"]; s = r["all_sessions"]["session"]
        L.append(f"| {k} | {r['what']} | {r['epoch']} | {h['T']}, {h['K']} | {h['pocket_recordings_detected']} | {h['hand_recordings_detected']} | {f(w['precision'])} | "
                 f"{f(w['recall'])} | {f(w['macro_f1'])} | {w['false_positives']} | {s['negative_recordings_with_false_event']}/{s['negative_recordings']} | {w['confusion_matrix']} |")
    L.append("\n## Same metrics WITHOUT the design-informed session (occ4)\n")
    L.append("| Config | Pocket rec. | Hand rec. | Window precision | Window recall | Macro-F1 | FP windows | CM |\n|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        b = r["excluding_design_informed_session"]; sp = b["session"]["by_position"]; w = b["window"]
        L.append(f"| {k} | {sp.get('pocket', {}).get('detected', 0)}/{sp.get('pocket', {}).get('positives', 0)} | {sp.get('hand', {}).get('detected', 0)}/{sp.get('hand', {}).get('positives', 0)} | "
                 f"{f(w['precision'])} | {f(w['recall'])} | {f(w['macro_f1'])} | {w['false_positives']} | {w['confusion_matrix']} |")
    L.append("\n## At bin2's fixed threshold p >= 0.80, K = 1\n")
    L.append("| Config | Pocket rec. | Hand rec. | Window precision | Window recall | Macro-F1 | FP windows |\n|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        b = r["at_fixed_T_0.80"]; sp = b["session"]["by_position"]; w = b["window"]
        L.append(f"| {k} | {sp.get('pocket', {}).get('detected', 0)}/{sp.get('pocket', {}).get('positives', 0)} | {sp.get('hand', {}).get('detected', 0)}/{sp.get('hand', {}).get('positives', 0)} | "
                 f"{f(w['precision'])} | {f(w['recall'])} | {f(w['macro_f1'])} | {w['false_positives']} |")
    L.append("\n## False-positive windows by negative subtype (all folds, chosen T)\n")
    subs = sorted({s for r in rows.values() for s in r["all_sessions"]["window"]["by_subtype"] if s})
    L.append("| Config | " + " | ".join(subs) + " |\n|---|" + "---|" * len(subs))
    for k, r in rows.items():
        bs = r["all_sessions"]["window"]["by_subtype"]
        L.append(f"| {k} | " + " | ".join(f"{bs[s]['false_positives']}/{bs[s]['windows']}" if s in bs else "–" for s in subs) + " |")
    L.append("\n## Stress tests (validation sessions only; lock windows detected / FP on not_lock windows, at the chosen T)\n")
    conds = [f"snr{lv}" for lv in SNR_LEVELS] + [f"gain{g:+d}" for g in GAINS]
    L.append("| Config | " + " | ".join(c.replace("snr", "SNR ").replace("gain", "gain ") + " dB" for c in conds) + " |\n|---|" + "---|" * len(conds))
    for k, r in rows.items():
        L.append(f"| {k} | " + " | ".join(f"{r['stress'][c]['lock_detected']}/{r['stress'][c]['lock_windows']} · FP {r['stress'][c]['neg_false_positives']}/{r['stress'][c]['neg_windows']}" for c in conds) + " |")
    L.append("\nPocket lock windows only:\n")
    L.append("| Config | " + " | ".join(c.replace("snr", "SNR ").replace("gain", "gain ") + " dB" for c in conds) + " |\n|---|" + "---|" * len(conds))
    for k, r in rows.items():
        L.append(f"| {k} | " + " | ".join(pr(r['stress'][c]['lock_by_position']['pocket']) for c in conds) + " |")
    L.append("\n## Per-fold results (chosen T)\n")
    L.append("| Config | " + " | ".join(pf["session"] for pf in any_r["per_fold"]) + " |\n|---|" + "---|" * len(any_r["per_fold"]))
    for k, r in rows.items():
        L.append(f"| {k} | " + " | ".join(f"lock rec {pf['lock_recordings_detected']}/{pf['lock_recordings']}, FP win {pf['false_positive_windows']}" for pf in r["per_fold"]) + " |")
    L.append("\n## Model size and inference cost (one fold's final model; latency on the development PC, NOT the phone)\n")
    L.append("| Config | Params | FP32 size | INT8 size | INT8 agreement | PC FP32 median / p95 ms | PC INT8 median / p95 ms | Training time (min) |\n|---|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        c = r["model_cost"]
        L.append(f"| {k} | {c['params']} | {c['fp32']['size_bytes']} | {c['int8']['size_bytes']} | {c['int8']['agreement_with_keras']} (max Δp {c['int8']['max_abs_diff']}) | "
                 f"{c['fp32']['host_latency_ms_median']} / {c['fp32']['host_latency_ms_p95']} | {c['int8']['host_latency_ms_median']} / {c['int8']['host_latency_ms_p95']} | {r['minutes']} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS)); ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=30); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(OUT), help="output root (default models/exp_loso_20261207)")
    a = ap.parse_args()
    OUT = Path(a.out)
    if a.report:
        report()
    else:
        run(a.config, a.max_epochs, a.threads)


if __name__ == "__main__":
    main()
