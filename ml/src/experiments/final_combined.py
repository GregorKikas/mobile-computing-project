"""Final training on the COMBINED dataset (both doors, both devices): E0 (baseline) vs E3 (real-background mixing).

Data (originals untouched; sidecars as for bin2):
* Door 1 / Pixel 7a: export heardelock_dataset_20261207_134029 with the existing exclusions and annotations (the
  reviewed 23:41:04 interval and the exact-zero quality regions are applied last).
* Door 2 / iPhone: dataset/raw/iphone_door2_16k_20261207 (src/dataset/import_iphone.py: resampled 22.05 -> 16 kHz,
  folder labels; unidentified "in hand"/"in pocket" files skipped). Its 12:48 background is from an iPhone archive
  whose door is not verified.
* Sessions = collection occasions (>30 min apart) per device, e.g. pixel_occ4, iphone_occ0.

Protocol (no test data is used for selection, thresholds, calibration or augmentation):
1. FINAL TEST = genuinely new sessions never used for design or evaluation (FINAL_TEST below). The used
   23:22-23:54 Door 1 session (pixel_occ4) is development data; train.check_test_not_used enforces it.
2. DEVELOPMENT = all other sessions. Leave-one-session-out CV over development sessions (identical folds and seeds
   for E0 and E3) records every validation window's p(lock) after every epoch. Epoch = best pooled out-of-fold window
   macro-F1; decision rule (T, K) = best event-level F1 of the pooled out-of-fold session replay. Both are frozen.
3. Final model = the configuration retrained on ALL development sessions for the frozen epoch count; background
   for E3 mixing comes from development sessions only.
4. One evaluation on the final test sessions, by door, device, phone position and negative source.
E0 and E3 differ ONLY in real-background mixing (5/10/15/20 dB melody-to-background ratio).

Usage: python -m src.experiments.final_combined --config E0 | E3 [--threads 8]
       python -m src.experiments.final_combined --report
Writes models/final_combined_20261207/<config>/ (model.keras, results.json; E3 also model_fp32/int8.tflite).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("models/final_combined_20261207")
RAW = "dataset/raw/"
PIXEL = {"root": RAW + "heardelock_dataset_20261207_134029", "exclude": [RAW + "exclusions_20261206_235403.json"],
         "annotations": [RAW + a for a in ("annotations_auto_20261206_200728.json", "annotations_subtypes_20261206_200728.json",
                                            "annotations_reviewed_20261207.json", "annotations_quality_20261206_235403.json")]}
IPHONE = {"root": RAW + "iphone_door2_16k_20261207", "exclude": [], "annotations": []}
FINAL_TEST = ("pixel_occ5", "pixel_occ6", "iphone_occ1")
CONFIGS = {"E0": {"snr": False, "what": "baseline: gain +-6 dB, global normalisation, no background mixing"},
           "E3": {"snr": True, "what": "E0 + real background at 5/10/15/20 dB melody-to-background ratio"}}
SNR_LEVELS = [5, 10, 15, 20]
MAX_EPOCHS = 30


def load():
    from src.dataset.labels import load_recordings
    from src.training.prepare import load_audio
    from src.training.train import usable
    from src.experiments.loso import has_tone_group
    recs, info = [], {}
    for dev, spec, door_of in (("pixel", PIXEL, {"door_A": "door1"}), ("iphone", IPHONE, {"door_B": "door2"})):
        meta = {m["filename"]: m for m in json.loads((Path(spec["root"]) / "metadata.json").read_text(encoding="utf-8"))}
        for r in usable(load_recordings(spec["root"], spec["exclude"], spec["annotations"])):
            m = meta[r.filename]
            r.id = f"{dev}:{r.id}"
            r.occasion = f"{dev}_{r.occasion}"
            door = door_of.get(m.get("door_id"), m.get("door_id"))
            if dev == "iphone" and "hand-pocket-audio" in (m.get("source_file") or ""):
                door = "door2?"                       # iPhone archive without a verified door
            info[r.id] = {"device": dev, "door": door, "filename": r.filename}
            recs.append(r)
    assert len({r.id for r in recs}) == len(recs), "duplicate recording ids"
    audio = load_audio(recs)
    tonal = {r.id: has_tone_group(audio[r.id]) for r in recs if r.label == "not_lock"}
    return recs, audio, tonal, info


def split(recs):
    from src.training.train import check_test_not_used
    test = [r for r in recs if r.occasion in FINAL_TEST]; dev = [r for r in recs if r.occasion not in FINAL_TEST]
    check_test_not_used(test)
    return dev, test


def bg_pool(recs, audio, tonal):
    from src.experiments.loso import bg_ok
    return [audio[r.id] for r in recs if bg_ok(r, tonal)]


def train_model(cfg, tr, audio, tonal, seed, epochs, val=None, val_sess=None):
    """Trains on [tr]; if val/val_sess are given, returns per-epoch predictions for them."""
    import tensorflow as tf
    from src.training.model import build_model, pre_normalise
    from src.training.prepare import build_windows, melody_power
    from src.training.train import class_weights, set_seed
    set_seed(seed)
    aug = {"gain_db": 6, "avoid_clipping": True}
    if cfg["snr"]:
        aug.update(snr_levels=SNR_LEVELS, snr_pool=bg_pool(tr, audio, tonal),
                   mel_powers=[melody_power(audio[r.id], r.melody) for r in tr if r.label == "lock"])
    noise = [audio[r.id] for r in tr if r.label == "not_lock"]
    w = build_windows(tr, audio, np.random.default_rng(seed), train=True, n_aug=2, cap_negatives=40, noise_pool=noise, aug=aug)
    Xn = pre_normalise(w.X, "global")
    model = build_model(float(Xn.mean()), float(Xn.var()), "cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    cw = class_weights(w.y); pv, ps = [], []
    for _ in range(epochs):
        model.fit(w.X, w.y, epochs=1, batch_size=32, class_weight=cw, verbose=0, shuffle=True)
        if val is not None:
            pv.append(model.predict(val, verbose=0)[:, 0] if len(val) else np.zeros(0))
            ps.append(model.predict(val_sess, verbose=0)[:, 0])
    return model, w, np.array(pv), np.array(ps)


def breakdown(recs, info, rid, st, ps, T, K, y=None, pw=None, wrec=None, sub=None, pos=None):
    """Window + session metrics overall and by door / device."""
    from src.evaluation.evaluate import window_metrics
    from src.evaluation.session import evaluate_sessions
    from src.training.train import rec_table
    table = rec_table(recs); by = {r["id"]: (st[rid == r["id"]], ps[rid == r["id"]]) for r in table}
    def block(keep):
        tb = [r for r in table if keep(r["id"])]
        if not tb:
            return None
        sess = evaluate_sessions(tb, {r["id"]: by[r["id"]] for r in tb}, T, K)
        neg = [x for x in sess["recordings"] if x["label"] == "not_lock"]
        neg_h = sum(x["duration_s"] for x in neg) / 3600
        fe = [(info[x["id"]]["filename"].split("/")[-1], x["subtype"] or "unspecified", x["events_continuing"]) for x in neg if x["events_continuing"]]
        out = {"recordings": dict(Counter(r["label"] for r in tb)), "session": {k: v for k, v in sess.items() if k != "recordings"},
               "false_events": sum(e for *_, e in fe), "false_event_sources": fe, "negative_audio_min": round(neg_h * 60, 1),
               "false_events_per_hour": round(sum(e for *_, e in fe) / neg_h, 2) if neg_h else None,
               "lock_missed": [info[x["id"]]["filename"].split("/")[-1] for x in sess["recordings"] if x["label"] == "lock" and x["outcome"] != "detected"]}
        if y is not None:
            m = np.array([keep(i) for i in wrec])
            if m.any():
                wm = window_metrics(pw[m], y[m], T, sub[m], pos[m])
                out["window"] = {k: wm[k] for k in ("accuracy", "precision", "recall", "f1", "macro_f1", "confusion_matrix", "false_positives", "false_negatives", "n_lock", "n_not_lock", "by_subtype")}
        return out
    res = {"all": block(lambda i: True)}
    for d in sorted({v["door"] for k, v in info.items() if k in by}):
        res[f"door={d}"] = block(lambda i, d=d: info[i]["door"] == d)
    for dv in ("pixel", "iphone"):
        res[f"device={dv}"] = block(lambda i, dv=dv: info[i]["device"] == dv)
    return {k: v for k, v in res.items() if v is not None}


def run(name: str, threads: int):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads); tf.config.threading.set_inter_op_parallelism_threads(2)
    from src.evaluation.evaluate import predict_tflite, window_metrics
    from src.quantization.quantize import convert
    from src.training.prepare import build_windows
    from src.training.train import choose_decision, session_inputs
    cfg = CONFIGS[name]; out = OUT / name; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    recs, audio, tonal, info = load()
    dev, test = split(recs)
    sessions = sorted({r.occasion for r in dev}, key=lambda o: min(r.timestamp_ms for r in dev if r.occasion == o))
    print(f"{name}: dev sessions {sessions}; test sessions {sorted({r.occasion for r in test})}", flush=True)
    # 1. leave-one-session-out on development data
    Y, P, REC, SUB, POS, RID, ST, PS = [], [], [], [], [], [], [], []
    for fi, s in enumerate(sessions):
        tr = [r for r in dev if r.occasion != s]; va = [r for r in dev if r.occasion == s]
        wva = build_windows(va, audio, np.random.default_rng(0), train=False)
        sx, srid, sst = session_inputs(va, audio)
        _, _, pv, ps = train_model(cfg, tr, audio, tonal, 42 + fi, MAX_EPOCHS, wva.X, sx)
        Y.append(wva.y); P.append(pv); REC.append(wva.rec); SUB.append(wva.subtype); POS.append(wva.position); RID.append(srid); ST.append(sst); PS.append(ps)
        print(f"{name} LOSO fold {fi + 1}/{len(sessions)} ({s}) done, {time.time() - t0:.0f} s", flush=True)
    y = np.concatenate(Y); rec = np.concatenate(REC); sub = np.concatenate(SUB); pos = np.concatenate(POS)
    rid = np.concatenate(RID); st = np.concatenate(ST)
    curve = [window_metrics(np.concatenate([p[e] for p in P]), y, 0.5)["macro_f1"] for e in range(MAX_EPOCHS)]
    ep = int(np.argmax(curve)) + 1
    pw = np.concatenate([p[ep - 1] for p in P]); ps = np.concatenate([p[ep - 1] for p in PS])
    T, K, grid = choose_decision(dev, rid, st, ps)
    loso = breakdown(dev, info, rid, st, ps, T, K, y, pw, rec, sub, pos)
    loso_folds = {}
    for s in sessions:
        keep = {r.id for r in dev if r.occasion == s}
        b = breakdown([r for r in dev if r.id in keep], info, rid, st, ps, T, K, y, pw, rec, sub, pos)["all"]
        loso_folds[s] = {"recordings": b["recordings"], "detected": b["session"]["detected"], "positives": b["session"]["positive_recordings"],
                         "false_events": b["false_events"], "window_fp": b.get("window", {}).get("false_positives")}
    print(f"{name}: frozen epoch {ep}, decision p >= {T}, K = {K}", flush=True)
    # 2. final model on all development data, frozen epoch count
    model, wdev, _, _ = train_model(cfg, dev, audio, tonal, 42, ep)
    model.save(out / "model.keras")
    # 3. one evaluation on the final test sessions
    wte = build_windows(test, audio, np.random.default_rng(0), train=False)
    tx, trid, tst = session_inputs(test, audio)
    pte = model.predict(wte.X, verbose=0)[:, 0]; pts = model.predict(tx, verbose=0)[:, 0]
    final = breakdown(test, info, trid, tst, pts, T, K, wte.y, pte, wte.rec, wte.subtype, wte.position)
    res = {"config": name, "what": cfg["what"], "epoch": ep, "curve": [round(c, 4) for c in curve], "decision": {"threshold": T, "consecutive": K, "grid": grid},
           "dev_sessions": sessions, "test_sessions": sorted({r.occasion for r in test}),
           "data": {"dev": dict(Counter(f"{info[r.id]['device']}/{r.label}" for r in dev)), "test": dict(Counter(f"{info[r.id]['device']}/{r.label}" for r in test)),
                    "dev_train_windows": int(len(wdev.y)), "dev_train_lock_windows": int((wdev.y == 0).sum()),
                    "test_windows": {"lock": int((wte.y == 0).sum()), "not_lock": int((wte.y == 1).sum()), "ambiguous_dropped": wte.ambiguous_dropped}},
           "loso_dev": loso, "loso_folds": loso_folds, "final_test": final,
           "test_positions": dict(Counter(f"{r.label}/{r.position}" for r in test))}
    # 4. export FP32 + INT8 (separate from the app's monitoring assets)
    rep = wdev.X[np.random.default_rng(0).permutation(len(wdev.X))[:300]]
    for mode in ("fp32", "int8"):
        p = out / f"model_{mode}.tflite"; p.write_bytes(convert(model, mode, rep))
        q = predict_tflite(str(p), wte.X)[:, 0]; qs = predict_tflite(str(p), tx)[:, 0]
        res[mode] = {"size_bytes": p.stat().st_size, "agreement_with_keras_at_T": round(float(np.mean((q >= T) == (pte >= T))), 4),
                     "max_abs_diff": round(float(np.max(np.abs(q - pte))), 4),
                     "final_test": breakdown(test, info, trid, tst, qs, T, K, wte.y, q, wte.rec, wte.subtype, wte.position)["all"]}
    (out / "model_metadata.json").write_text(json.dumps({
        "run": f"final_combined_20261207/{name}", "class_order": ["lock", "not_lock"], "experimental": True,
        "note": "Candidate model trained on Door 1 (Pixel) + Door 2 (iPhone). NOT installed for monitoring; needs approval.",
        "decision": {"threshold": T, "consecutive": K, "selected_on": "pooled leave-one-session-out development predictions"},
        "window": {"samples": 16000, "hop_samples": 8000, "sample_rate": 16000}, "feature_spec": "log-mel 400/160/512, 64 HTK mel 0-8 kHz, ln(x+1e-6)",
        "epochs": ep, "augmentation": cfg["what"]}, indent=1), encoding="utf-8")
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("epoch", "decision")}, default=float)[:300], flush=True)


def report():
    f = lambda v: "–" if v is None else f"{v:.3f}"
    R = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/results.json"))}
    L = ["# Final combined training (Door 1 / Pixel + Door 2 / iPhone): E0 vs E3\n"]
    r0 = next(iter(R.values()))
    L.append(f"Development sessions (leave-one-session-out for epoch and threshold): {', '.join(r0['dev_sessions'])}. "
             f"Final test sessions (new, untouched): {', '.join(r0['test_sessions'])}.\n")
    L.append(f"Development recordings: {r0['data']['dev']}; final test recordings: {r0['data']['test']}; test windows {r0['data']['test_windows']}; test positions {r0['test_positions']}.\n")
    for part, title in (("final_test", "FINAL TEST (frozen epoch and threshold)"), ("loso_dev", "Leave-one-session-out on development data (selection data; optimistic)")):
        L.append(f"## {title}\n")
        L.append("| Config | Subset | Lock rec. detected | Pocket | Hand | Window P / R / F1 | Macro-F1 | CM | False events (neg. min) | Per hour | Delay median (s) | Missed |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, r in R.items():
            for sk, b in r[part].items():
                s = b["session"]; bp = s.get("by_position", {}); w = b.get("window", {})
                pp = lambda q: f"{bp[q]['detected']}/{bp[q]['positives']}" if q in bp and bp[q]["positives"] else "–"
                L.append(f"| {k} (T {r['decision']['threshold']}, K {r['decision']['consecutive']}, ep {r['epoch']}) | {sk} | {s['detected']}/{s['positive_recordings']} | {pp('pocket')} | {pp('hand')} | "
                         f"{f(w.get('precision'))} / {f(w.get('recall'))} / {f(w.get('f1'))} | {f(w.get('macro_f1'))} | {w.get('confusion_matrix', '–')} | "
                         f"{b['false_events']} ({b['negative_audio_min']}) | {b['false_events_per_hour']} | {(s.get('delay_s') or {}).get('median', '–')} | {', '.join(x[:40] for x in b['lock_missed']) or '–'} |")
        L.append("")
        L.append("False-event sources and false-positive windows by negative subtype:\n")
        for k, r in R.items():
            b = r[part]["all"]
            L.append(f"- {k}: false events {b['false_event_sources'] or 'none'}; FP windows by subtype "
                     + ", ".join(f"{s or 'lock'}: {v['false_positives']}/{v['windows']}" for s, v in b.get("window", {}).get("by_subtype", {}).items() if s))
        L.append("")
    L.append("## Leave-one-session-out per development session\n")
    for k, r in R.items():
        L.append(f"- {k}: " + "; ".join(f"{s}: lock {v['detected']}/{v['positives']}, false events {v['false_events']}" for s, v in r["loso_folds"].items()))
    L.append("\n## Exported models (separate from the app's monitoring assets)\n")
    for k, r in R.items():
        if "fp32" in r:
            L.append(f"- {k}: FP32 {r['fp32']['size_bytes']} B, INT8 {r['int8']['size_bytes']} B; INT8 decision agreement with Keras on test windows "
                     f"{r['int8']['agreement_with_keras_at_T']} (max |Δp| {r['int8']['max_abs_diff']}); INT8 final test: lock {r['int8']['final_test']['session']['detected']}/"
                     f"{r['int8']['final_test']['session']['positive_recordings']}, false events {r['int8']['final_test']['false_events']}")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=list(CONFIGS)); ap.add_argument("--report", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    report() if a.report else run(a.config, a.threads)


if __name__ == "__main__":
    main()
