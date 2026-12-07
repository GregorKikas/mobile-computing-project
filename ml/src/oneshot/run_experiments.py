"""Full 6-experiment evaluation suite for One-Shot Audio Enrollment in HearDeLock.

All detectors are 100% sound-agnostic (zero door-specific frequencies or priors).
Results are saved to reports/oneshot/results.json alongside figures fig2..fig5.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.oneshot.audio_utils import (
    load_wav,
    sim_add_noise,
    sim_gain,
    sim_lowpass,
    sim_pitch_shift,
    sim_time_stretch,
    slice_seconds,
)
from src.oneshot.encoders import (
    extract_ast_stream,
    extract_clap_stream,
    extract_clap_text_embeddings,
    extract_dsp_features,
    extract_mert_stream,
    extract_yamnet_stream,
    get_cached,
)
from src.oneshot.matchers import (
    calibrate_threshold,
    center_and_normalize,
    detect_events,
    enroll_constellation,
    enroll_sequences,
    enroll_vectors,
    l2_normalize,
    score_chroma_dtw,
    score_constellation,
    score_sequence_stream,
    score_vector_stream,
    span_max_score,
    summarize_binary_scores,
    z_normalize_against_bg,
)

OUT_DIR = Path("reports/oneshot")


# ---------------------------------------------------------------------------
# Cache access helpers
# ---------------------------------------------------------------------------

def load_all_caches(manifest: dict, has_clap: bool = True) -> dict:
    cache: dict[str, dict] = {"dsp": {}, "yamnet": {}, "ast": {}, "mert": {}}
    if has_clap:
        cache["clap"] = {}
    keys = [c["id"] for c in manifest["clips"]] + [f"{c['id']}_trimmed" for c in manifest["clips"] if c.get("trim_s")]
    keys += [b["id"] for b in manifest["backgrounds"]]
    for enc in list(cache.keys()):
        for k in keys:
            p = OUT_DIR / "cache" / enc / f"{k}.npz"
            if p.exists():
                with np.load(p, allow_pickle=False) as z:
                    cache[enc][k] = {f: z[f] for f in z.files}
    return cache


def _slice_stream(emb: np.ndarray, ts: np.ndarray, span: tuple[float, float], min_frames: int = 1) -> np.ndarray:
    m = (ts >= span[0]) & (ts <= span[1])
    if np.sum(m) >= min_frames:
        return emb[m]
    # Pick closest frames around midpoint
    mid = 0.5 * (span[0] + span[1])
    order = np.argsort(np.abs(ts - mid))[:min_frames]
    return emb[np.sort(order)]


def _pool_span(emb: np.ndarray, ts: np.ndarray, span: tuple[float, float], window_s: float | None = None) -> np.ndarray:
    if window_s is not None:
        mid = 0.5 * (span[0] + span[1])
        span = (mid - 0.5 * window_s, mid + 0.5 * window_s)
    seg = _slice_stream(emb, ts, span, min_frames=1)
    # Return unnormalized mean so enroll_vectors can subtract raw bg_mean before L2-normalizing.
    return seg.mean(axis=0).astype(np.float32)


def _const_peaks_in_span(peaks_arr: np.ndarray, t_const: np.ndarray, span: tuple[float, float]) -> tuple[list[tuple[int, int]], int]:
    if len(peaks_arr) == 0:
        return [], 10
    i0 = int(np.searchsorted(t_const, span[0]))
    i1 = int(np.searchsorted(t_const, span[1]))
    sub = [(int(t - i0), int(f)) for t, f in peaks_arr if i0 <= t < i1]
    return sub, max(4, i1 - i0)


def _auto_crop_span(x16: np.ndarray, dur_s: float, crop_s: float = 0.8) -> tuple[float, float]:
    """Automatic energy-peak enrollment crop (zero human annotation)."""
    hop = int(0.05 * 16000)
    rms = np.array([np.mean(x16[i : i + hop] ** 2) for i in range(0, len(x16) - hop + 1, hop)])
    t_peak = (int(np.argmax(rms)) * 0.05) + 0.025
    t0 = max(0.0, t_peak - 0.3 * crop_s)
    t1 = min(dur_s, t0 + crop_s)
    return (t0, t1)


# ---------------------------------------------------------------------------
# Unified detector scoring on cached streams
# ---------------------------------------------------------------------------

def score_method_on_items(
    method: str,
    ref_specs: list[tuple[str, tuple[float, float]]],
    target_items: list[tuple[str, tuple[float, float] | None]],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache: dict,
    enroll_mode: str = "mean",
    pool_window_s: float | None = None,
) -> dict:
    """Enroll on ref_specs=[(clip_id, span), ...] and score all target_items + cal/eval bg_ids.

    bg_mean for centered cosine is computed STRICTLY from cal_bg_ids only (zero leakage).
    """
    centered = method.endswith("_centered")
    base = method[:-9] if centered else method

    # Determine encoder stream
    if base in ("yamnet_pooled", "yamnet_subseq"):
        enc = "yamnet"
    elif base in ("ast_pooled", "ast_frame"):
        enc = "ast"
    elif base in ("mert_pooled", "mert_frame"):
        enc = "mert"
    elif base == "clap_htsat":
        enc = "clap"
    else:
        enc = "dsp"

    # Ambient mean STRICTLY from calibration bg_ids (for centered cosine)
    bg_mean = None
    if centered and cal_bg_ids:
        bg_embs = np.concatenate([cache[enc][bid]["emb"] for bid in cal_bg_ids], axis=0)
        bg_mean = bg_embs.mean(axis=0).astype(np.float32)

    # Enroll
    if base == "constellation":
        ref_banks = enroll_constellation(
            [_const_peaks_in_span(cache["dsp"][cid]["const_peaks"], cache["dsp"][cid]["const_t"], sp) for cid, sp in ref_specs]
        )
    elif base in ("chroma_dtw", "chroma_dtw_shift"):
        ref_seqs = [
            _slice_stream(cache["dsp"][cid]["chroma"], cache["dsp"][cid]["chroma_t"], sp, min_frames=3)
            for cid, sp in ref_specs
        ]
        # Re-normalize non-zero chroma frames; keep raw exemplars for DTW
        ref_seqs = [r for r in ref_seqs]
    elif base == "logmel_subseq":
        # Whiten each clip's log-mel by its median (matching ToneDetector/constellation causal/local whitening)
        ref_seqs = []
        for cid, sp in ref_specs:
            lm = cache["dsp"][cid]["logmel"]
            lm_w = lm - np.median(lm, axis=0, keepdims=True)
            ref_seqs.append(_slice_stream(lm_w, cache["dsp"][cid]["logmel_t"], sp, min_frames=3))
        ref_tpl = enroll_sequences(ref_seqs, mode=enroll_mode)
    elif base in ("yamnet_pooled", "ast_pooled", "mert_pooled", "clap_htsat"):
        w = pool_window_s if pool_window_s is not None else (1.0 if base != "yamnet_pooled" else None)
        ref_vecs = [_pool_span(cache[enc][cid]["emb"], cache[enc][cid]["t"], sp, window_s=w) for cid, sp in ref_specs]
        ref_tpl = enroll_vectors(ref_vecs, mode=enroll_mode, bg_mean=bg_mean)
    elif base in ("yamnet_subseq", "ast_frame", "mert_frame"):
        min_f = 3 if base != "yamnet_subseq" else 2
        ref_seqs = [_slice_stream(cache[enc][cid]["emb"], cache[enc][cid]["t"], sp, min_frames=min_f) for cid, sp in ref_specs]
        ref_tpl = enroll_sequences(ref_seqs, mode=enroll_mode, bg_mean=bg_mean)
    else:
        raise ValueError(f"Unknown method: {method}")

    def _score_one(item_id: str) -> tuple[np.ndarray, np.ndarray]:
        if base == "constellation":
            d = cache["dsp"][item_id]
            peaks = [(int(t), int(f)) for t, f in d["const_peaks"]]
            from src.oneshot.matchers import build_constellation_hashes
            sh = build_constellation_hashes(peaks)
            sc = score_constellation(sh, len(d["const_t"]), ref_banks)
            return d["const_t"], sc
        if base in ("chroma_dtw", "chroma_dtw_shift"):
            d = cache["dsp"][item_id]
            sc = score_chroma_dtw(d["chroma"], ref_seqs, shift_invariant=(base == "chroma_dtw_shift"))
            return d["chroma_t"], sc
        if base == "logmel_subseq":
            d = cache["dsp"][item_id]
            lm = d["logmel"]
            lm_w = lm - np.median(lm, axis=0, keepdims=True)
            sc = score_sequence_stream(lm_w, ref_tpl, metric="cosine_slide")
            return d["logmel_t"], sc
        d = cache[enc][item_id]
        if base in ("yamnet_pooled", "ast_pooled", "mert_pooled", "clap_htsat"):
            sc = score_vector_stream(d["emb"], ref_tpl, bg_mean=bg_mean)
            return d["t"], sc
        sc = score_sequence_stream(d["emb"], ref_tpl, metric="cosine_slide", bg_mean=bg_mean)
        return d["t"], sc

    target_out = []
    for tid, sp in target_items:
        ts, sc = _score_one(tid)
        val = span_max_score(ts, sc, sp, tol_s=0.6) if sp is not None else float(np.max(sc))
        target_out.append({"id": tid, "score": val, "times": ts, "curve": sc})

    all_bg_ids = list(dict.fromkeys(cal_bg_ids + eval_bg_ids))
    bg_out = []
    for bid in all_bg_ids:
        ts, sc = _score_one(bid)
        bg_out.append({"id": bid, "times": ts, "curve": sc})

    return {"targets": target_out, "bgs": bg_out}


def score_npu_fusion(
    branches: tuple[str, str],
    ref_specs: list[tuple[str, tuple[float, float]]],
    target_items: list[tuple[str, tuple[float, float] | None]],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache: dict,
    enroll_mode: str = "mean",
) -> dict:
    """Equal-weight Z-normalized fusion (0.5*Z1 + 0.5*Z2) calibrated strictly on cal_bg_ids."""
    r1 = score_method_on_items(branches[0], ref_specs, target_items, cal_bg_ids, eval_bg_ids, cache, enroll_mode=enroll_mode)
    r2 = score_method_on_items(branches[1], ref_specs, target_items, cal_bg_ids, eval_bg_ids, cache, enroll_mode=enroll_mode)

    def _cal_stats(res):
        bg_map = {b["id"]: b["curve"] for b in res["bgs"]}
        cal_cat = np.concatenate([bg_map[bid] for bid in cal_bg_ids], axis=0)
        return float(np.mean(cal_cat)), max(1e-4, float(np.std(cal_cat)))

    mu1, sd1 = _cal_stats(r1)
    mu2, sd2 = _cal_stats(r2)

    # Interpolate branch 2 onto branch 1 timestamps per item
    targets = []
    for t1, t2, (tid, sp) in zip(r1["targets"], r2["targets"], target_items):
        z1 = (t1["curve"] - mu1) / sd1
        c2_interp = np.interp(t1["times"], t2["times"], t2["curve"])
        z2 = (c2_interp - mu2) / sd2
        zf = 0.5 * (z1 + z2)
        val = span_max_score(t1["times"], zf, sp, tol_s=0.6) if sp is not None else float(np.max(zf))
        targets.append({"id": tid, "score": val, "times": t1["times"], "curve": zf})

    bgs = []
    b2_map = {b["id"]: b for b in r2["bgs"]}
    for b1 in r1["bgs"]:
        b2 = b2_map[b1["id"]]
        z1 = (b1["curve"] - mu1) / sd1
        c2_interp = np.interp(b1["times"], b2["times"], b2["curve"])
        z2 = (c2_interp - mu2) / sd2
        bgs.append({"id": b1["id"], "times": b1["times"], "curve": 0.5 * (z1 + z2)})
    return {"targets": targets, "bgs": bgs}


# ---------------------------------------------------------------------------
# Supervised CNN few-shot baseline (same K shots + calibration background)
# ---------------------------------------------------------------------------

_WAV16_MEMO: dict[str, np.ndarray] = {}


def _load_16k_memo(path: str) -> np.ndarray:
    if path not in _WAV16_MEMO:
        _WAV16_MEMO[path] = load_wav(path, target_sr=16_000)[0]
    return _WAV16_MEMO[path]


def run_cnn_fewshot(
    ref_clips: list[dict],
    cal_bg_clips: list[dict],
    eval_pos: list[tuple[dict, tuple[float, float]]],
    eval_hneg: list[dict],
    eval_bg: list[dict],
    seed: int = 42,
    use_trim: bool = False,
    return_raw: bool = False,
) -> dict:
    """Train HearDeLock's 98k CNN from scratch on K positive clips + calibration background ONLY."""
    import tensorflow as tf
    from src.preprocessing.features import SAMPLE_RATE, WINDOW_SAMPLES, log_mel
    from src.training.model import build_model
    from src.training.prepare import augment, crop

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    # Load background pool
    bg_waves = [_load_16k_memo(b["path"]) for b in cal_bg_clips]
    X, y = [], []
    for c in ref_clips:
        x16 = _load_16k_memo(c["path"])
        s0, s1 = c["spans"]["lock_melody"]
        mid = 0.5 * (s0 + s1)
        start = int(round((mid - 0.35) * SAMPLE_RATE))
        w = crop(x16, start)
        X.append(log_mel(w)[..., None])
        y.append(1)
        for _ in range(24):
            jitter_s = start + int(rng.integers(-1600, 1601))
            X.append(log_mel(augment(crop(x16, jitter_s), rng, bg_waves))[..., None])
            y.append(1)

    # Negatives strictly from calibration background
    n_neg = len(X) * 2
    for _ in range(n_neg):
        bg = bg_waves[int(rng.integers(len(bg_waves)))]
        off = int(rng.integers(0, max(1, len(bg) - WINDOW_SAMPLES)))
        X.append(log_mel(crop(bg, off))[..., None])
        y.append(0)

    X_arr = np.stack(X, axis=0).astype(np.float32)
    y_arr = np.array(y, dtype=np.int32)
    mean, var = float(X_arr.mean()), max(1e-4, float(X_arr.var()))
    model = build_model(mean, var, n_classes=2)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    model.fit(X_arr, y_arr, epochs=25, batch_size=32, verbose=0)

    def _score_clip(path: str, trim_s: list[float] | None = None, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        x16 = _load_16k_memo(path)
        if trim_s:
            from src.oneshot.audio_utils import trim_clip
            x16 = trim_clip(x16, SAMPLE_RATE, trim_s[0], trim_s[1])
        hop = int(hop_s * SAMPLE_RATE)
        starts = list(range(0, max(1, len(x16) - WINDOW_SAMPLES + 1), hop))
        wins = np.stack([log_mel(crop(x16, s))[..., None] for s in starts], axis=0).astype(np.float32)
        probs = model.predict(wins, batch_size=128, verbose=0)[:, 1]
        ts = np.array([(s + WINDOW_SAMPLES // 2) / float(SAMPLE_RATE) for s in starts], dtype=np.float32)
        return ts, probs.astype(np.float32)

    pos_scores = []
    for c, sp in eval_pos:
        ts, sc = _score_clip(c["path"], c.get("trim_s") if use_trim else None)
        pos_scores.append(span_max_score(ts, sc, sp, tol_s=0.6))

    hneg_scores = [float(np.max(_score_clip(c["path"])[1])) for c in eval_hneg]
    bg_t, bg_s, bg_peaks = [], [], []
    for b in eval_bg:
        ts, sc = _score_clip(b["path"], hop_s=0.50)
        bg_t.append(ts)
        bg_s.append(sc)
        bg_peaks.extend([p[1] for p in detect_events(ts, sc, 0.0, refractory_s=1.5)][:50] or [float(np.max(sc))])
    bg_min = sum(b["duration_s"] for b in eval_bg) / 60.0
    tf.keras.backend.clear_session()
    summ = summarize_binary_scores(pos_scores, hneg_scores, bg_peaks, bg_s, bg_t, bg_min, threshold=0.6)
    if return_raw:
        summ["_raw"] = {"pos": pos_scores, "hneg": hneg_scores, "bg_peaks": bg_peaks, "bg_s": bg_s, "bg_t": bg_t, "bg_min": bg_min}
    return summ


# ---------------------------------------------------------------------------
# Fold evaluator across methods
# ---------------------------------------------------------------------------

def eval_fold_protocol(
    method: str,
    folds: list[dict],
    cache: dict,
    enroll_mode: str = "mean",
    cal_k: float = 4.5,
    pool_window_s: float | None = None,
) -> dict:
    """Evaluate a method across deterministic folds and aggregate honest metrics."""
    pos_scores, hneg_scores, bg_peak_scores = [], [], []
    bg_streams_s, bg_streams_t = [], []
    eval_bg_min = 0.0
    thresholds = []

    is_fusion = method.startswith("npu_dual_")
    for f in folds:
        cal_bgs = f["cal_bg_ids"]
        eval_bgs = f["eval_bg_ids"]
        all_targets = f["eval_pos"] + f["eval_hneg"]
        if is_fusion:
            branches = ("ast_frame_centered", "mert_frame_centered") if method == "npu_dual_ast_mert" else ("ast_frame_centered", "logmel_subseq")
            res = score_npu_fusion(branches, f["refs"], all_targets, cal_bgs, eval_bgs, cache, enroll_mode=enroll_mode)
        else:
            res = score_method_on_items(method, f["refs"], all_targets, cal_bgs, eval_bgs, cache, enroll_mode=enroll_mode, pool_window_s=pool_window_s)

        bg_map = {b["id"]: b for b in res["bgs"]}
        cal_cat = np.concatenate([bg_map[bid]["curve"] for bid in cal_bgs], axis=0)
        th = calibrate_threshold(cal_cat, method="std_k", k=cal_k)
        thresholds.append(th)

        n_pos = len(f["eval_pos"])
        for t in res["targets"][:n_pos]:
            pos_scores.append(t["score"])
        for t in res["targets"][n_pos:]:
            hneg_scores.append(t["score"])

        for bid in eval_bgs:
            b = bg_map[bid]
            bg_streams_t.append(b["times"])
            bg_streams_s.append(b["curve"])
            eval_bg_min += f["bg_durations"][bid] / 60.0
            # Collect background window peaks (for ROC/PR AUC calculation)
            pks = detect_events(b["times"], b["curve"], float(np.min(b["curve"])), refractory_s=1.5)
            bg_peak_scores.extend([s for _, s in pks] if pks else [float(np.max(b["curve"]))])

    # Use fold-specific thresholds for binary hit/FA counts, and mean threshold for summary display
    # Recompute exact binary metrics using per-fold thresholds when folds have distinct cal sets
    # (Wait: for constant k=4.5, per-fold threshold is almost identical; let's compute exact per-fold hits!)
    exact_pos_hits = 0
    exact_hneg_fps = 0
    exact_bg_fas = 0
    # Re-evaluate per-fold binary decisions cleanly
    idx_p, idx_h, idx_b = 0, 0, 0
    for fi, f in enumerate(folds):
        th = thresholds[fi]
        np_ = len(f["eval_pos"])
        nh_ = len(f["eval_hneg"])
        nb_ = len(f["eval_bg_ids"])
        exact_pos_hits += sum(1 for s in pos_scores[idx_p : idx_p + np_] if s >= th)
        exact_hneg_fps += sum(1 for s in hneg_scores[idx_h : idx_h + nh_] if s >= th)
        for bi in range(nb_):
            exact_bg_fas += len(detect_events(bg_streams_t[idx_b + bi], bg_streams_s[idx_b + bi], th, refractory_s=1.5))
        idx_p += np_
        idx_h += nh_
        idx_b += nb_

    summary = summarize_binary_scores(
        pos_scores, hneg_scores, bg_peak_scores, bg_streams_s, bg_streams_t, eval_bg_min, float(np.mean(thresholds))
    )
    from scipy.stats import chi2
    upper_count_95 = 0.5 * float(chi2.ppf(0.95, 2 * (exact_bg_fas + 1)))
    summary["pos_hits"] = int(exact_pos_hits)
    summary["recall"] = round(exact_pos_hits / max(1, len(pos_scores)), 4)
    summary["hard_neg_fps"] = int(exact_hneg_fps)
    summary["hard_neg_fp_rate"] = round(exact_hneg_fps / max(1, len(hneg_scores)), 4)
    summary["bg_fa_count"] = int(exact_bg_fas)
    summary["bg_fa_per_h"] = round(exact_bg_fas / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
    summary["bg_fa_per_h_95_upper"] = round(upper_count_95 / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
    summary["_raw"] = {
        "pos": pos_scores,
        "hneg": hneg_scores,
        "thresholds": thresholds,
    }
    return summary


# ---------------------------------------------------------------------------
# Main Experiment Suite
# ---------------------------------------------------------------------------

def main():
    t0_all = time.perf_counter()
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    has_clap = (OUT_DIR / "cache" / "clap").exists()
    print(f"Loaded manifest: {len(manifest['clips'])} clips, {len(manifest['backgrounds'])} bgs, has_clap={has_clap}")
    cache = load_all_caches(manifest, has_clap=has_clap)

    s1_lock = [c for c in manifest["clips"] if c["category"] == "locking_sound"]
    s1_open = [c for c in manifest["clips"] if c["category"] == "opening_the_door"]
    s1_door = [c for c in manifest["clips"] if c["category"] == "door_sounds"]
    s2_hand = [c for c in manifest["clips"] if c["category"] == "s2_in_hand"]
    s2_pocket = [c for c in manifest["clips"] if c["category"] == "s2_in_pocket"]
    s1_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session1_midnight"]
    s2_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session2_daytime"]
    bg_durs = {b["id"]: b["duration_s"] for b in manifest["backgrounds"]}

    METHODS = [
        "constellation",
        "chroma_dtw",
        "chroma_dtw_shift",
        "logmel_subseq",
        "yamnet_pooled",
        "yamnet_pooled_centered",
        "yamnet_subseq_centered",
        "ast_pooled",
        "ast_pooled_centered",
        "ast_frame",
        "ast_frame_centered",
        "mert_pooled_centered",
        "mert_frame",
        "mert_frame_centered",
    ]
    if has_clap:
        METHODS += ["clap_htsat", "clap_htsat_centered"]
    METHODS += ["npu_dual_ast_mert", "npu_dual_ast_logmel"]

    # =========================================================================
    # EXP 1A: Session 1 Within-Session Lock Melody Detection (K=1 and K=3)
    # =========================================================================
    print("\n=== Experiment 1A: Session 1 Lock Melody (K=1, K=3, mean vs max) ===")
    folds_1a_k1 = []
    for i in range(10):
        bi = i % len(s1_bgs)
        cal_ids = [b["id"] for j, b in enumerate(s1_bgs) if j != bi]
        eval_ids = [s1_bgs[bi]["id"]]
        folds_1a_k1.append({
            "refs": [(s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"]))],
            "eval_pos": [(c["id"], tuple(c["spans"]["lock_melody"])) for j, c in enumerate(s1_lock) if j != i],
            "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
            "cal_bg_ids": cal_ids,
            "eval_bg_ids": eval_ids,
            "bg_durations": bg_durs,
        })

    rng = np.random.default_rng(42)
    folds_1a_k3 = []
    for i in range(10):
        bi = i % len(s1_bgs)
        cal_ids = [b["id"] for j, b in enumerate(s1_bgs) if j != bi]
        eval_ids = [s1_bgs[bi]["id"]]
        ref_idxs = sorted(rng.choice(10, size=3, replace=False).tolist())
        folds_1a_k3.append({
            "refs": [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in ref_idxs],
            "eval_pos": [(c["id"], tuple(c["spans"]["lock_melody"])) for j, c in enumerate(s1_lock) if j not in ref_idxs],
            "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
            "cal_bg_ids": cal_ids,
            "eval_bg_ids": eval_ids,
            "bg_durations": bg_durs,
        })

    exp1a = {"k1": {}, "k3_mean": {}, "k3_max": {}}
    for m in METHODS:
        r1 = eval_fold_protocol(m, folds_1a_k1, cache, enroll_mode="mean")
        r3m = eval_fold_protocol(m, folds_1a_k3, cache, enroll_mode="mean")
        r3x = eval_fold_protocol(m, folds_1a_k3, cache, enroll_mode="max")
        for d in (r1, r3m, r3x):
            d.pop("_raw", None)
        exp1a["k1"][m] = r1
        exp1a["k3_mean"][m] = r3m
        exp1a["k3_max"][m] = r3x
        print(f"  {m:24s} | K=1 PR-AUC={r1['pr_auc']} Rec={r1['recall']} HNegFP={r1['hard_neg_fp_rate']} BgFA/h={r1['bg_fa_per_h']} | K=3(mean) PR-AUC={r3m['pr_auc']} Rec={r3m['recall']}")

    # Supervised CNN few-shot comparison (K=1, K=3, K=5 on same S1 data, aggregated across all 3 bg folds)
    exp1a["cnn_fewshot"] = {}
    for k_shot in (1, 3, 5):
        p_all, h_all, bp_all, bs_all, bt_all = [], [], [], [], []
        tot_bg_m = 0.0
        for bi in range(3):
            refs = s1_lock[:k_shot]
            ev_pos = [(c, tuple(c["spans"]["lock_melody"])) for c in s1_lock[k_shot:]]
            cal_bg = [b for j, b in enumerate(s1_bgs) if j != bi]
            ev_bg = [s1_bgs[bi]]
            res_cnn = run_cnn_fewshot(refs, cal_bg, ev_pos, s1_open + s1_door, ev_bg, seed=42 + bi, return_raw=True)
            rw = res_cnn["_raw"]
            p_all.extend(rw["pos"])
            h_all.extend(rw["hneg"])
            bp_all.extend(rw["bg_peaks"])
            bs_all.extend(rw["bg_s"])
            bt_all.extend(rw["bg_t"])
            tot_bg_m += rw["bg_min"]
        exp1a["cnn_fewshot"][f"k{k_shot}"] = summarize_binary_scores(p_all, h_all, bp_all, bs_all, bt_all, tot_bg_m, threshold=0.6)
        print(f"  cnn_fewshot K={k_shot}: {exp1a['cnn_fewshot'][f'k{k_shot}']}")

    # CLAP zero-shot text baseline
    if has_clap:
        prompts = [
            "electronic digital door lock chime melody beep",
            "keypad button beeps unlocking a door",
            "wooden door opening and closing thud",
            "quiet room ambient background noise",
        ]
        t_embs = l2_normalize(extract_clap_text_embeddings(prompts), axis=-1)
        pos_txt_emb = t_embs[0:1]
        # Score S1 lock vs S1 open+door vs S1 bg
        cal_bg_emb = np.concatenate([cache["clap"][b["id"]]["emb"] for b in s1_bgs[:2]], axis=0)
        cal_sc = score_vector_stream(cal_bg_emb, pos_txt_emb)
        th_txt = calibrate_threshold(cal_sc, k=4.5)
        pos_sc = [span_max_score(cache["clap"][c["id"]]["t"], score_vector_stream(cache["clap"][c["id"]]["emb"], pos_txt_emb), tuple(c["spans"]["lock_melody"]), 0.6) for c in s1_lock]
        hneg_sc = [float(np.max(score_vector_stream(cache["clap"][c["id"]]["emb"], pos_txt_emb))) for c in s1_open + s1_door]
        b3 = cache["clap"][s1_bgs[2]["id"]]
        b3_sc = score_vector_stream(b3["emb"], pos_txt_emb)
        b3_pks = [s for _, s in detect_events(b3["times"] if "times" in b3 else b3["t"], b3_sc, float(b3_sc.min()), 1.5)]
        exp1a["clap_zeroshot_text"] = summarize_binary_scores(pos_sc, hneg_sc, b3_pks, [b3_sc], [b3["t"]], s1_bgs[2]["duration_s"] / 60.0, th_txt)
        print(f"  clap_zeroshot_text: {exp1a['clap_zeroshot_text']}")

    # =========================================================================
    # EXP 1B: REAL Cross-Session Blind Transfer (S1 Midnight -> S2 Daytime Hand & Pocket)
    # =========================================================================
    print("\n=== Experiment 1B: REAL Blind Cross-Session (S1 -> S2 Hand, Pocket Trimmed, Pocket Untrimmed) ===")
    s1_bg_ids = [b["id"] for b in s1_bgs]
    s2_bg_ids = [b["id"] for b in s2_bgs]

    def _run_1b(subset_name: str, eval_pos_specs: list[tuple[str, tuple[float, float]]]) -> dict:
        out = {}
        # K=1 across all 10 S1 locking clips; K=3 across 5 draws
        folds_1b_k1 = [{
            "refs": [(s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"]))],
            "eval_pos": eval_pos_specs,
            "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
            "cal_bg_ids": s1_bg_ids,
            "eval_bg_ids": s2_bg_ids,
            "bg_durations": bg_durs,
        } for i in range(10)]
        folds_1b_k3 = [{
            "refs": [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in sorted(rng.choice(10, 3, replace=False))],
            "eval_pos": eval_pos_specs,
            "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
            "cal_bg_ids": s1_bg_ids,
            "eval_bg_ids": s2_bg_ids,
            "bg_durations": bg_durs,
        } for _ in range(5)]
        for m in METHODS:
            r1 = eval_fold_protocol(m, folds_1b_k1, cache, enroll_mode="mean")
            r3 = eval_fold_protocol(m, folds_1b_k3, cache, enroll_mode="mean")
            r1.pop("_raw", None); r3.pop("_raw", None)
            out[m] = {"k1": r1, "k3": r3}
        return out

    exp1b = {
        "s2_in_hand": _run_1b("s2_in_hand", [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_hand]),
        "s2_in_pocket_trimmed": _run_1b("s2_in_pocket_trimmed", [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket]),
        "s2_in_pocket_untrimmed": _run_1b("s2_in_pocket_untrimmed", [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_pocket]),
    }
    # Pocket-handling false positive check on untrimmed pocket clips ([0, 4.5s] and [dur-3.5s, dur])
    handling_fp_check = {}
    refs_3_s1 = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]
    untrimmed_items = [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_pocket]
    for m in ("constellation", "chroma_dtw", "logmel_subseq", "yamnet_subseq_centered", "ast_frame_centered", "mert_frame_centered", "npu_dual_ast_mert"):
        if m == "npu_dual_ast_mert":
            r_u = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, cache)
        else:
            r_u = score_method_on_items(m, refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, cache)
        cal_cat = np.concatenate([b["curve"] for b in r_u["bgs"] if b["id"] in s1_bg_ids], axis=0)
        th_u = calibrate_threshold(cal_cat, k=4.5)
        n_hand_clips_fp = 0
        n_hand_events = 0
        for t_out, c_meta in zip(r_u["targets"], s2_pocket):
            dur = c_meta["duration_s"]
            evts = detect_events(t_out["times"], t_out["curve"], th_u, refractory_s=1.5)
            h_evts = [e for e in evts if (e[0] < 4.5) or (e[0] > dur - 3.5)]
            if h_evts:
                n_hand_clips_fp += 1
                n_hand_events += len(h_evts)
        handling_fp_check[m] = {"clips_with_handling_fp": n_hand_clips_fp, "total_clips": len(s2_pocket), "handling_fp_events": n_hand_events}
    exp1b["pocket_handling_fp_check"] = handling_fp_check

    # Supervised CNN blind transfer S1 K=3 -> S2
    exp1b["cnn_fewshot_k3_s2_hand"] = run_cnn_fewshot(
        s1_lock[:3], s1_bgs, [(c, tuple(c["spans"]["lock_melody"])) for c in s2_hand], s1_open + s1_door, s2_bgs, seed=42, use_trim=False
    )
    exp1b["cnn_fewshot_k3_s2_pocket_trimmed"] = run_cnn_fewshot(
        s1_lock[:3], s1_bgs, [(c, tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket], s1_open + s1_door, s2_bgs, seed=42, use_trim=True
    )
    for m in ("constellation", "chroma_dtw", "logmel_subseq", "yamnet_subseq_centered", "ast_frame_centered", "mert_frame_centered", "npu_dual_ast_mert", "npu_dual_ast_logmel"):
        rh = exp1b["s2_in_hand"][m]["k3"]
        rp = exp1b["s2_in_pocket_trimmed"][m]["k3"]
        ru = exp1b["s2_in_pocket_untrimmed"][m]["k3"]
        print(f"  {m:24s} | Hand PR={rh['pr_auc']} Rec={rh['recall']} | Pocket(trim) PR={rp['pr_auc']} Rec={rp['recall']} | Pocket(raw) Rec={ru['recall']} | S2_BG_FA/h={rp['bg_fa_per_h']}")

    # =========================================================================
    # EXP 1C: REAL Hand -> Pocket (K=1) & Diverse 3-Shot Prototype (S1 + Hand + Pocket)
    # =========================================================================
    print("\n=== Experiment 1C: Hand->Pocket (K=1) & Diverse 3-Shot Real Prototype ===")
    folds_hand2pocket = [{
        "refs": [(s2_hand[i]["id"], tuple(s2_hand[i]["spans"]["lock_melody"]))],
        "eval_pos": [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket],
        "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
        "cal_bg_ids": s1_bg_ids,
        "eval_bg_ids": s2_bg_ids,
        "bg_durations": bg_durs,
    } for i in range(5)]

    folds_diverse3 = [{
        "refs": [
            (s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"])),
            (s2_hand[i]["id"], tuple(s2_hand[i]["spans"]["lock_melody"])),
            (f"{s2_pocket[(i + 1) % 5]['id']}_trimmed", tuple(s2_pocket[(i + 1) % 5]["trimmed_spans"]["lock_melody"])),
        ],
        "eval_pos": [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for j, c in enumerate(s2_pocket) if j != (i + 1) % 5],
        "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
        "cal_bg_ids": s1_bg_ids,
        "eval_bg_ids": s2_bg_ids,
        "bg_durations": bg_durs,
    } for i in range(5)]

    exp1c = {"hand_to_pocket_k1": {}, "diverse_3shot_pocket": {}}
    for m in METHODS:
        r_hp = eval_fold_protocol(m, folds_hand2pocket, cache, enroll_mode="mean")
        r_d3 = eval_fold_protocol(m, folds_diverse3, cache, enroll_mode="mean")
        r_hp.pop("_raw", None); r_d3.pop("_raw", None)
        exp1c["hand_to_pocket_k1"][m] = r_hp
        exp1c["diverse_3shot_pocket"][m] = r_d3
        print(f"  {m:24s} | Hand->Pocket PR={r_hp['pr_auc']} Rec={r_hp['recall']} | Diverse3->Pocket PR={r_d3['pr_auc']} Rec={r_d3['recall']} BgFA/h={r_d3['bg_fa_per_h']}")

    # =========================================================================
    # EXP 2: Anti-Overfitting Cross-Target Matrix (4 Distinct Real Targets, Zero Changes)
    # =========================================================================
    print("\n=== Experiment 2: Cross-Target Matrix (Lock vs Unlock vs 2390Hz Beeps vs Mechanical Door) ===")
    all_bg_ids = s1_bg_ids + s2_bg_ids
    # Target A: Lock melody (S1, K=1) [already in exp1a['k1']]
    # Target B: Unlock melody (S1 opening_the_door, K=1 leave-one-in) vs S1 lock + S1 door + bg
    folds_unlock = [{
        "refs": [(s1_open[i]["id"], tuple(s1_open[i]["spans"]["unlock_melody"]))],
        "eval_pos": [(c["id"], tuple(c["spans"]["unlock_melody"])) for j, c in enumerate(s1_open) if j != i],
        "eval_hneg": [(c["id"], None) for c in s1_lock + s1_door],
        "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != (i % 3)],
        "eval_bg_ids": [s1_bgs[i % 3]["id"]],
        "bg_durations": bg_durs,
    } for i in range(10)]

    # Target C: 2390 Hz double-beep (S2 hand+pocket trimmed, K=1 leave-one-in) vs S1 lock + S1 open + S1 door + bg
    s2_beep_items = [(c["id"], tuple(c["spans"]["double_beep"])) for c in s2_hand] + [
        (f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["double_beep"])) for c in s2_pocket
    ]
    folds_beep = [{
        "refs": [s2_beep_items[i]],
        "eval_pos": [x for j, x in enumerate(s2_beep_items) if j != i],
        "eval_hneg": [(c["id"], None) for c in s1_lock + s1_open + s1_door],
        "cal_bg_ids": s1_bg_ids,
        "eval_bg_ids": s2_bg_ids,
        "bg_durations": bg_durs,
    } for i in range(len(s2_beep_items))]

    # Target D: Broadband Mechanical Door Sounds (S1 door_sounds, 5-fold K=1) vs S1 lock + bg
    folds_door = [{
        "refs": [(s1_door[i]["id"], tuple(s1_door[i]["spans"]["mechanical_door"]))],
        "eval_pos": [(c["id"], tuple(c["spans"]["mechanical_door"])) for j, c in enumerate(s1_door) if j != i],
        "eval_hneg": [(c["id"], None) for c in s1_lock],
        "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != (i % 3)],
        "eval_bg_ids": [s1_bgs[i % 3]["id"]],
        "bg_durations": bg_durs,
    } for i in range(5)]

    exp2 = {"lock_melody": exp1a["k1"], "unlock_melody": {}, "double_beep": {}, "mechanical_door": {}}
    for m in METHODS:
        for tname, flist in [("unlock_melody", folds_unlock), ("double_beep", folds_beep), ("mechanical_door", folds_door)]:
            r = eval_fold_protocol(m, flist, cache, enroll_mode="mean")
            r.pop("_raw", None)
            exp2[tname][m] = r
        print(f"  {m:24s} | Lock={exp2['lock_melody'][m]['pr_auc']} | Unlock={exp2['unlock_melody'][m]['pr_auc']} | Beep={exp2['double_beep'][m]['pr_auc']} | MechDoor={exp2['mechanical_door'][m]['pr_auc']}")

    # =========================================================================
    # EXP 3: Bottleneck #1 — Duration Mismatch & Auto-Cropping Ablation
    # =========================================================================
    print("\n=== Experiment 3: Duration Mismatch & Auto-Cropping Ablation ===")
    exp3 = {}
    dur_configs = [
        ("ast_pooled_0.55s", "ast_pooled_centered", None, False),
        ("ast_pooled_1.0s", "ast_pooled_centered", 1.0, False),
        ("ast_pooled_3.0s", "ast_pooled_centered", 3.0, False),
        ("ast_pooled_fullclip", "ast_pooled_centered", 30.0, False),
        ("ast_frame_gt", "ast_frame_centered", None, False),
        ("ast_frame_autocrop", "ast_frame_centered", None, True),
        ("yamnet_pooled_1.0s", "yamnet_pooled_centered", 1.0, False),
        ("yamnet_pooled_3.0s", "yamnet_pooled_centered", 3.0, False),
        ("yamnet_subseq_gt", "yamnet_subseq_centered", None, False),
        ("yamnet_subseq_autocrop", "yamnet_subseq_centered", None, True),
        ("mert_pooled_1.0s", "mert_pooled_centered", 1.0, False),
        ("mert_pooled_3.0s", "mert_pooled_centered", 3.0, False),
        ("mert_frame_gt", "mert_frame_centered", None, False),
        ("logmel_subseq_gt", "logmel_subseq", None, False),
        ("logmel_subseq_autocrop", "logmel_subseq", None, True),
    ]
    # Precompute auto-crops for S1 locking clips
    auto_spans = {}
    for c in s1_lock:
        x16, _ = load_wav(c["path"], target_sr=16_000)
        auto_spans[c["id"]] = _auto_crop_span(x16, len(x16) / 16000.0, crop_s=0.8)

    for label, mname, pw, use_auto in dur_configs:
        flist = []
        for i in range(10):
            bi = i % 3
            sp = auto_spans[s1_lock[i]["id"]] if use_auto else tuple(s1_lock[i]["spans"]["lock_melody"])
            flist.append({
                "refs": [(s1_lock[i]["id"], sp)],
                "eval_pos": [(c["id"], tuple(c["spans"]["lock_melody"])) for j, c in enumerate(s1_lock) if j != i],
                "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
                "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != bi],
                "eval_bg_ids": [s1_bgs[bi]["id"]],
                "bg_durations": bg_durs,
            })
        r = eval_fold_protocol(mname, flist, cache, enroll_mode="mean", pool_window_s=pw)
        r.pop("_raw", None)
        exp3[label] = r
        print(f"  {label:24s} | PR-AUC={r['pr_auc']} Rec={r['recall']} Margin={r['separation_margin']}")

    # =========================================================================
    # EXP 4: Bottleneck #2 — Ambient Calibration & Cross-Session Drift (18.93 min)
    # =========================================================================
    print("\n=== Experiment 4: Ambient Threshold Calibration (18.93 min) ===")
    cal_methods = ["ast_frame", "ast_frame_centered", "mert_frame", "mert_frame_centered", "yamnet_subseq_centered", "logmel_subseq", "npu_dual_ast_mert"]
    exp4 = {"methods": {}, "cross_session_drift": {}, "cal_durations_s": [10, 30, 60, 180, 360]}
    # Use K=3 S1 refs -> score ALL 35 fg (split into S1 lock, S2 hand, S2 pocket, open, door) + S1 bg + S2 bg
    refs_3 = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]
    eval_items_all = (
        [(c["id"], tuple(c["spans"]["lock_melody"])) for j, c in enumerate(s1_lock) if j not in (0, 3, 7)]
        + [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_hand]
        + [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket]
        + [(c["id"], None) for c in s1_open]
        + [(c["id"], None) for c in s1_door]
    )
    for m in cal_methods:
        if m.startswith("npu_dual_"):
            res = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), refs_3, eval_items_all, s1_bg_ids, s2_bg_ids, cache)
            res_rev = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), refs_3, eval_items_all, s2_bg_ids, s1_bg_ids, cache)
        else:
            res = score_method_on_items(m, refs_3, eval_items_all, s1_bg_ids, s2_bg_ids, cache)
            res_rev = score_method_on_items(m, refs_3, eval_items_all, s2_bg_ids, s1_bg_ids, cache)
        s1_bg_cat = np.concatenate([b["curve"] for b in res["bgs"] if b["id"] in s1_bg_ids], axis=0)
        s2_bg_cat = np.concatenate([b["curve"] for b in res["bgs"] if b["id"] in s2_bg_ids], axis=0)
        dt_s1 = float(np.median(np.diff(res["bgs"][0]["times"])))
        # Calibration duration curve: calibrate on first D sec of S1 bg, test FA/h on unseen S2 bg (9.84 min)
        dur_curve = {}
        for dur_s in exp4["cal_durations_s"]:
            n_frm = max(5, int(round(dur_s / dt_s1)))
            sub_cal = s1_bg_cat[:n_frm]
            th_std = calibrate_threshold(sub_cal, method="std_k", k=4.5)
            th_p99 = calibrate_threshold(sub_cal, method="percentile", q=99.9, margin=0.05)
            th_max = calibrate_threshold(sub_cal, method="max_margin", margin=0.05)
            s2_b = [b for b in res["bgs"] if b["id"] in s2_bg_ids][0]
            fa_std = len(detect_events(s2_b["times"], s2_b["curve"], th_std, 1.5))
            fa_p99 = len(detect_events(s2_b["times"], s2_b["curve"], th_p99, 1.5))
            fa_max = len(detect_events(s2_b["times"], s2_b["curve"], th_max, 1.5))
            dur_curve[str(dur_s)] = {
                "std_4.5_th": round(th_std, 4), "std_4.5_s2_fa": fa_std,
                "p99.9_th": round(th_p99, 4), "p99.9_s2_fa": fa_p99,
                "max_m_th": round(th_max, 4), "max_m_s2_fa": fa_max,
            }
        # Reverse cross-session calibration: calibrate on S2 daytime bg -> eval on S1 midnight bg (9.09 min)
        s2_bg_rev_cat = np.concatenate([b["curve"] for b in res_rev["bgs"] if b["id"] in s2_bg_ids], axis=0)
        th_rev = calibrate_threshold(s2_bg_rev_cat, method="std_k", k=4.5)
        rev_s1_fa = sum(len(detect_events(b["times"], b["curve"], th_rev, 1.5)) for b in res_rev["bgs"] if b["id"] in s1_bg_ids)
        # Forward full S1 -> S2
        th_fwd = calibrate_threshold(s1_bg_cat, method="std_k", k=4.5)
        fwd_s2_fa = sum(len(detect_events(b["times"], b["curve"], th_fwd, 1.5)) for b in res["bgs"] if b["id"] in s2_bg_ids)
        exp4["cross_session_drift"][m] = {
            "s1_to_s2_th": round(th_fwd, 4), "s1_to_s2_fa_9.84m": fwd_s2_fa,
            "s2_to_s1_th": round(th_rev, 4), "s2_to_s1_fa_9.09m": rev_s1_fa,
        }
        exp4["methods"][m] = {
            "s1_bg_mean": round(float(np.mean(s1_bg_cat)), 4),
            "s1_bg_std": round(float(np.std(s1_bg_cat)), 4),
            "s2_bg_mean": round(float(np.mean(s2_bg_cat)), 4),
            "s2_bg_std": round(float(np.std(s2_bg_cat)), 4),
            "bg_mean_shift": round(float(np.mean(s2_bg_cat) - np.mean(s1_bg_cat)), 4),
            "dur_curve": dur_curve,
            "scores_s1_lock": [t["score"] for t in res["targets"][:7]],
            "scores_s2_hand": [t["score"] for t in res["targets"][7:12]],
            "scores_s2_pocket": [t["score"] for t in res["targets"][12:17]],
            "scores_open": [t["score"] for t in res["targets"][17:27]],
            "scores_door": [t["score"] for t in res["targets"][27:32]],
        }
        print(f"  {m:24s} | S1_bg={exp4['methods'][m]['s1_bg_mean']:.3f}±{exp4['methods'][m]['s1_bg_std']:.3f} | S2_bg={exp4['methods'][m]['s2_bg_mean']:.3f}±{exp4['methods'][m]['s2_bg_std']:.3f} | shift={exp4['methods'][m]['bg_mean_shift']:+.4f}")

    # =========================================================================
    # EXP 5: Bottleneck #3 — Simulated Domain Shift + Real Pocket & Prototype Recovery
    # =========================================================================
    print("\n=== Experiment 5: Simulated Domain Shift & Prototype Recovery ===")
    # Test on 5 held-out S1 lock clips (indices 5..9), enrolling on 0 (K=1 clean), [0,1,2] (K=3 clean),
    # and [0, lp2500(1), noise5db(2)] (K=3 diverse)
    test_clips = s1_lock[5:]
    cal_bg_wave, _ = load_wav(s1_bgs[0]["path"], target_sr=16_000)
    shift_bg_wave, _ = load_wav(s1_bgs[2]["path"], target_sr=16_000)
    rng_sh = np.random.default_rng(123)

    shift_fns = {
        "clean": lambda x, sp: x,
        "sim_lp_4000Hz": lambda x, sp: sim_lowpass(x, 16_000, 4000.0),
        "sim_lp_2500Hz": lambda x, sp: sim_lowpass(x, 16_000, 2500.0),
        "sim_lp_1500Hz": lambda x, sp: sim_lowpass(x, 16_000, 1500.0),
        "sim_noise_10dB": lambda x, sp: sim_add_noise(x, 16_000, shift_bg_wave, 10.0, sp, rng_sh),
        "sim_noise_5dB": lambda x, sp: sim_add_noise(x, 16_000, shift_bg_wave, 5.0, sp, rng_sh),
        "sim_noise_0dB": lambda x, sp: sim_add_noise(x, 16_000, shift_bg_wave, 0.0, sp, rng_sh),
        "sim_gain_-12dB": lambda x, sp: sim_gain(x, -12.0),
        "sim_pitch_+2st": lambda x, sp: sim_pitch_shift(x, 16_000, 2.0),
        "sim_tempo_0.85x": lambda x, sp: sim_time_stretch(x, 0.85),
    }

    # Pre-extract shifted features on a 4.0s window around each test clip's lock melody (keeps real context, 4x faster)
    sim_feats = {}
    for sname, sfn in shift_fns.items():
        sim_feats[sname] = {}
        for c in test_clips:
            x16_full, _ = load_wav(c["path"], target_sr=16_000)
            orig_sp = tuple(c["spans"]["lock_melody"])
            mid = 0.5 * (orig_sp[0] + orig_sp[1])
            w0 = max(0.0, mid - 2.0)
            w1 = min(len(x16_full) / 16_000.0, w0 + 4.0)
            x16 = slice_seconds(x16_full, 16_000, w0, w1)
            local_sp = (orig_sp[0] - w0, orig_sp[1] - w0)
            xs = sfn(x16, local_sp)
            sp = local_sp
            if sname == "sim_tempo_0.85x":
                sp = (sp[0] / 0.85, sp[1] / 0.85)
            from src.oneshot.audio_utils import resample_audio
            sim_feats[sname][c["id"]] = {
                "span": sp,
                "dsp": extract_dsp_features(xs, 16_000),
                "yamnet": extract_yamnet_stream(xs, 16_000),
                "ast": extract_ast_stream(xs, 16_000),
                "mert": extract_mert_stream(resample_audio(xs, 16_000, 24_000), 24_000),
            }
    # Diverse enrollment clips: clip 1 LP2500, clip 2 Noise5dB
    x_c1, _ = load_wav(s1_lock[1]["path"], target_sr=16_000)
    x_c1_lp = sim_lowpass(x_c1, 16_000, 2500.0)
    x_c2, _ = load_wav(s1_lock[2]["path"], target_sr=16_000)
    x_c2_n5 = sim_add_noise(x_c2, 16_000, shift_bg_wave, 5.0, tuple(s1_lock[2]["spans"]["lock_melody"]), rng_sh)
    from src.oneshot.audio_utils import resample_audio
    for tag, x_mod, c_orig in [("div_lp2500", x_c1_lp, s1_lock[1]), ("div_n5db", x_c2_n5, s1_lock[2])]:
        cid = f"{c_orig['id']}_{tag}"
        cache["dsp"][cid] = extract_dsp_features(x_mod, 16_000)
        cache["yamnet"][cid] = extract_yamnet_stream(x_mod, 16_000)
        cache["ast"][cid] = extract_ast_stream(x_mod, 16_000)
        cache["mert"][cid] = extract_mert_stream(resample_audio(x_mod, 16_000, 24_000), 24_000)

    shift_methods = ["chroma_dtw", "chroma_dtw_shift", "logmel_subseq", "yamnet_subseq_centered", "ast_frame_centered", "mert_frame_centered", "npu_dual_ast_mert"]
    proto_configs = {
        "k1_clean": [(s1_lock[0]["id"], tuple(s1_lock[0]["spans"]["lock_melody"]))],
        "k3_clean": [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 1, 2)],
        "k3_diverse_sim": [
            (s1_lock[0]["id"], tuple(s1_lock[0]["spans"]["lock_melody"])),
            (f"{s1_lock[1]['id']}_div_lp2500", tuple(s1_lock[1]["spans"]["lock_melody"])),
            (f"{s1_lock[2]['id']}_div_n5db", tuple(s1_lock[2]["spans"]["lock_melody"])),
        ],
    }

    exp5 = {}
    for pname, refs in proto_configs.items():
        exp5[pname] = {}
        for m in shift_methods:
            exp5[pname][m] = {}
            # Calibrate threshold on S1 bg 0..1
            for sname in shift_fns.keys():
                # Temporarily inject shifted items into cache under synthetic keys
                t_items = []
                for c in test_clips:
                    sk = f"{c['id']}__{sname}"
                    for enc in ("dsp", "yamnet", "ast", "mert"):
                        cache[enc][sk] = sim_feats[sname][c["id"]][enc]
                    t_items.append((sk, sim_feats[sname][c["id"]]["span"]))
                if m == "npu_dual_ast_mert":
                    res = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), refs, t_items, s1_bg_ids[:2], [s1_bg_ids[2]], cache)
                else:
                    res = score_method_on_items(m, refs, t_items, s1_bg_ids[:2], [s1_bg_ids[2]], cache)
                cal_cat = np.concatenate([b["curve"] for b in res["bgs"] if b["id"] in s1_bg_ids[:2]], axis=0)
                th = calibrate_threshold(cal_cat, k=4.5)
                sc = [t["score"] for t in res["targets"]]
                rec = float(np.mean(np.array(sc) >= th))
                exp5[pname][m][sname] = {"recall": round(rec, 3), "mean_score": round(float(np.mean(sc)), 4), "threshold": round(th, 4)}
                for c in test_clips:
                    sk = f"{c['id']}__{sname}"
                    for enc in ("dsp", "yamnet", "ast", "mert"):
                        cache[enc].pop(sk, None)
        print(f"  Prototype {pname}: AST clean={exp5[pname]['ast_frame_centered']['clean']['recall']} lp1.5k={exp5[pname]['ast_frame_centered']['sim_lp_1500Hz']['recall']} n0dB={exp5[pname]['ast_frame_centered']['sim_noise_0dB']['recall']} pitch+2={exp5[pname]['ast_frame_centered']['sim_pitch_+2st']['recall']}")

    # =========================================================================
    # EXP 6: YAMNet TFLite int8 vs fp32 Downstream One-Shot Accuracy
    # =========================================================================
    exp6 = {}
    ym_dir = Path("models/oneshot_yamnet")
    if (ym_dir / "yamnet_backbone_int8.tflite").exists() and (ym_dir / "yamnet_backbone_fp32.tflite").exists():
        print("\n=== Experiment 6: YAMNet TFLite fp32 vs int8 Downstream One-Shot Delta ===")
        import tensorflow_hub as hub
        from src.oneshot.yamnet_tflite import run_tflite_embeddings, yamnet_patches_from_hub_spec
        hub_m = hub.load("https://tfhub.dev/google/yamnet/1")

        def _extract_tflite_stream(tflite_path: Path, x16: np.ndarray) -> dict:
            offsets_s = [0.0, 0.16, 0.32]
            all_t, all_e = [], []
            min_s = int(0.96 * 16_000)
            for off_s in offsets_s:
                seg = x16[int(round(off_s * 16_000)) :]
                if len(seg) < min_s:
                    seg = np.pad(seg, (0, min_s - len(seg)))
                patches, _ = yamnet_patches_from_hub_spec(hub_m, seg)
                emb = run_tflite_embeddings(tflite_path, patches)
                ts = off_s + np.arange(len(emb), dtype=np.float32) * 0.48 + 0.48
                all_t.append(ts); all_e.append(emb)
            tc = np.concatenate(all_t); ec = np.concatenate(all_e, axis=0)
            ord_i = np.argsort(tc)
            ord_i = ord_i[tc[ord_i] <= len(x16) / 16_000.0 + 0.24]
            return {"emb": ec[ord_i].astype(np.float32), "t": tc[ord_i].astype(np.float32)}

        for variant in ("fp32", "int8"):
            tp = ym_dir / f"yamnet_backbone_{variant}.tflite"
            tmp_cache = {"yamnet": {}}
            for c in manifest["clips"]:
                x16, _ = load_wav(c["path"], target_sr=16_000)
                tmp_cache["yamnet"][c["id"]] = _extract_tflite_stream(tp, x16)
                if c.get("trim_s"):
                    from src.oneshot.audio_utils import trim_clip
                    xt = trim_clip(x16, 16_000, c["trim_s"][0], c["trim_s"][1])
                    tmp_cache["yamnet"][f"{c['id']}_trimmed"] = _extract_tflite_stream(tp, xt)
            for b in manifest["backgrounds"]:
                xb, _ = load_wav(b["path"], target_sr=16_000)
                tmp_cache["yamnet"][b["id"]] = _extract_tflite_stream(tp, xb)
            r_1a = eval_fold_protocol("yamnet_subseq_centered", folds_1a_k1, tmp_cache)
            r_1a.pop("_raw", None)
            folds_1b_p = [{
                "refs": [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)],
                "eval_pos": [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket],
                "eval_hneg": [(c["id"], None) for c in s1_open + s1_door],
                "cal_bg_ids": s1_bg_ids,
                "eval_bg_ids": s2_bg_ids,
                "bg_durations": bg_durs,
            }]
            r_1b_p = eval_fold_protocol("yamnet_subseq_centered", folds_1b_p, tmp_cache)
            r_1b_p.pop("_raw", None)
            exp6[variant] = {"s1_k1": r_1a, "s1_to_s2_pocket_k3": r_1b_p}
            print(f"  YAMNet TFLite {variant}: S1_K1 PR={r_1a['pr_auc']} Rec={r_1a['recall']} | S1->Pocket PR={r_1b_p['pr_auc']} Rec={r_1b_p['recall']}")

    # Save results JSON
    results = {
        "exp1a_within_session": exp1a,
        "exp1b_cross_session_blind": exp1b,
        "exp1c_hand_pocket_diverse": exp1c,
        "exp2_cross_target_matrix": exp2,
        "exp3_duration_mismatch": exp3,
        "exp4_ambient_calibration": exp4,
        "exp5_domain_shift": exp5,
        "exp6_yamnet_tflite_downstream": exp6,
        "runtime_s": round(time.perf_counter() - t0_all, 1),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _generate_plots(results, has_clap)
    print(f"\nAll experiments finished in {results['runtime_s']}s. Saved results.json and fig2..fig5.")


# ---------------------------------------------------------------------------
# Plot generation (fig2..fig5)
# ---------------------------------------------------------------------------

def _generate_plots(res: dict, has_clap: bool) -> None:
    # Fig 2: Cross-Target Generalization Matrix (Exp 2) + Blind S1->S2 Hand/Pocket Transfer (Exp 1B)
    targets = ["lock_melody", "unlock_melody", "double_beep", "mechanical_door"]
    t_labels = ["Lock Melody\n(3-note, S1)", "Unlock Melody\n(2-note, S1)", "2390Hz Double-Beep\n(S2 Hand+Pocket)", "Mechanical Door\n(Broadband, S1)"]
    methods_plot = [
        ("constellation", "Constellation (Exact)"),
        ("chroma_dtw", "Chroma DTW"),
        ("chroma_dtw_shift", "Chroma DTW (Shift-Inv)"),
        ("logmel_subseq", "Log-Mel Subseq"),
        ("yamnet_subseq_centered", "YAMNet Subseq (3.7M)"),
        ("ast_frame_centered", "AST Frame (86M)"),
        ("mert_frame_centered", "MERT Frame (95M)"),
    ]
    if has_clap:
        methods_plot.append(("clap_htsat_centered", "CLAP-HTSAT"))
    methods_plot.append(("npu_dual_ast_mert", "NPU Dual (AST+MERT)"))

    mat = np.zeros((len(methods_plot), len(targets)))
    for i, (m, _) in enumerate(methods_plot):
        for j, t in enumerate(targets):
            mat[i, j] = res["exp2_cross_target_matrix"][t][m]["pr_auc"] or 0.0

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = ax0.imshow(mat, cmap="YlGnBu", vmin=0.25, vmax=1.0, aspect="auto")
    ax0.set_xticks(range(len(targets)), t_labels, fontsize=8.5)
    ax0.set_yticks(range(len(methods_plot)), [lbl for _, lbl in methods_plot], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax0.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 0.65 else "black", fontsize=8.5, fontweight="bold")
    ax0.set_title("Exp 2: Sound-Agnostic Generality (1-Shot PR-AUC Across 4 Targets)", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax0, fraction=0.04, pad=0.03)

    # Panel B: Blind S1->S2 Transfer (K=3): S1 Within vs S2 Hand vs S2 Pocket (Trimmed) vs S2 Pocket (Untrimmed)
    x = np.arange(len(methods_plot))
    w = 0.20
    s1_rec = [res["exp1a_within_session"]["k3_mean"][m]["recall"] for m, _ in methods_plot]
    hand_rec = [res["exp1b_cross_session_blind"]["s2_in_hand"][m]["k3"]["recall"] for m, _ in methods_plot]
    pock_rec = [res["exp1b_cross_session_blind"]["s2_in_pocket_trimmed"][m]["k3"]["recall"] for m, _ in methods_plot]
    raw_rec = [res["exp1b_cross_session_blind"]["s2_in_pocket_untrimmed"][m]["k3"]["recall"] for m, _ in methods_plot]
    ax1.barh(x - 1.5 * w, s1_rec, height=w, label="S1 Midnight (Within)", color="#4c72b0")
    ax1.barh(x - 0.5 * w, hand_rec, height=w, label="S2 Daytime Hand (Blind)", color="#55a868")
    ax1.barh(x + 0.5 * w, pock_rec, height=w, label="S2 Pocket Trimmed (Blind)", color="#c44e52")
    ax1.barh(x + 1.5 * w, raw_rec, height=w, label="S2 Pocket Untrimmed (Blind)", color="#8172b3")
    ax1.set_yticks(x, [""] * len(methods_plot))
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("Lock Melody Recall @ Calibrated Ambient Threshold (k=4.5)")
    ax1.set_title("Exp 1B: Real Cross-Session Blind Transfer (S1 -> S2)", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_doors_vs_melodies.png", dpi=140)
    plt.close(fig)

    # Fig 3: Duration Mismatch & Auto-Crop Ablation (Exp 3)
    e3 = res["exp3_duration_mismatch"]
    groups = [
        ("AST (86M)", ["ast_pooled_0.55s", "ast_pooled_1.0s", "ast_pooled_3.0s", "ast_pooled_fullclip", "ast_frame_gt", "ast_frame_autocrop"], ["0.55s\nPool", "1.0s\nPool", "3.0s\nPool", "Full Clip\n(~15s)", "Frame\n(GT)", "Frame\n(AutoCrop)"]),
        ("YAMNet (3.7M)", ["yamnet_pooled_1.0s", "yamnet_pooled_3.0s", "yamnet_subseq_gt", "yamnet_subseq_autocrop"], ["1.0s\nPool", "3.0s\nPool", "Frame\n(GT)", "Frame\n(AutoCrop)"]),
        ("MERT (95M)", ["mert_pooled_1.0s", "mert_pooled_3.0s", "mert_frame_gt"], ["1.0s\nPool", "3.0s\nPool", "Frame\n(GT)"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, (title, keys, xlbls) in zip(axes, groups):
        prs = [e3[k]["pr_auc"] for k in keys]
        recs = [e3[k]["recall"] for k in keys]
        xx = np.arange(len(keys))
        ax.bar(xx - 0.18, prs, width=0.36, label="PR-AUC", color="#1f77b4")
        ax.bar(xx + 0.18, recs, width=0.36, label="Recall @ Calib", color="#ff7f0e")
        for idx, (p, r) in enumerate(zip(prs, recs)):
            ax.text(idx - 0.18, p + 0.02, f"{p:.2f}", ha="center", fontsize=7.5)
            ax.text(idx + 0.18, r + 0.02, f"{r:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(xx, xlbls, fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score (1-Shot S1 Lock)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Exp 3: Bottleneck #1 — Window Pooling vs Frame-Level Subsequence Matching", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_duration_mismatch.png", dpi=140)
    plt.close(fig)

    # Fig 4: Score Distributions & Ambient Calibration Shift (Exp 4)
    e4 = res["exp4_ambient_calibration"]["methods"]
    show_m = [
        ("ast_frame", "AST Frame (Raw Cosine)"),
        ("ast_frame_centered", "AST Frame (Ambient-Centered)"),
        ("yamnet_subseq_centered", "YAMNet Subseq (Centered)"),
        ("npu_dual_ast_mert", "NPU Dual (AST+MERT Z-Score)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.0))
    for ax, (m, title) in zip(axes.ravel(), show_m):
        d = e4[m]
        cats = [
            ("S1 Lock", d["scores_s1_lock"], "#2ca02c"),
            ("S2 Hand", d["scores_s2_hand"], "#1f77b4"),
            ("S2 Pocket", d["scores_s2_pocket"], "#9467bd"),
            ("Open/Unlock", d["scores_open"], "#ff7f0e"),
            ("Mech Door", d["scores_door"], "#d62728"),
        ]
        for ci, (clbl, vals, col) in enumerate(cats):
            yy = np.full(len(vals), ci) + np.linspace(-0.15, 0.15, len(vals))
            ax.scatter(vals, yy, color=col, s=42, alpha=0.85, label=clbl)
        # Overlay S1 & S2 background mean +- 4.5 std band
        th_s1 = d["s1_bg_mean"] + 4.5 * d["s1_bg_std"]
        th_s2 = d["s2_bg_mean"] + 4.5 * d["s2_bg_std"]
        ax.axvspan(d["s1_bg_mean"] - d["s1_bg_std"], d["s1_bg_mean"] + d["s1_bg_std"], color="gray", alpha=0.25, label="S1 BG mean±1σ")
        ax.axvline(th_s1, color="black", ls="--", lw=1.4, label=f"S1 Calib (μ+4.5σ={th_s1:.2f})")
        ax.axvline(th_s2, color="red", ls=":", lw=1.4, label=f"S2 Calib (μ+4.5σ={th_s2:.2f})")
        ax.set_yticks(range(len(cats)), [c[0] for c in cats], fontsize=8.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Similarity / Fusion Score")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=6.8, ncol=2)
    fig.suptitle("Exp 4: Bottleneck #2 — Score Separation & Cross-Session Ambient Calibration", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_score_distributions.png", dpi=140)
    plt.close(fig)

    # Fig 5: Simulated Domain Shift + Real Pocket + Prototype Recovery (Exp 5 & Exp 1C)
    e5 = res["exp5_domain_shift"]
    shifts = ["clean", "sim_lp_4000Hz", "sim_lp_2500Hz", "sim_lp_1500Hz", "sim_noise_10dB", "sim_noise_5dB", "sim_noise_0dB", "sim_gain_-12dB", "sim_pitch_+2st", "sim_tempo_0.85x"]
    sh_lbls = ["Clean", "LP 4k", "LP 2.5k", "LP 1.5k", "SNR 10", "SNR 5", "SNR 0", "-12 dB", "+2 Semi", "0.85x Spd"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    for m, lbl, col, mk in [
        ("ast_frame_centered", "AST Frame (Centered)", "#1f77b4", "o"),
        ("mert_frame_centered", "MERT Frame (Centered)", "#2ca02c", "s"),
        ("yamnet_subseq_centered", "YAMNet Subseq", "#ff7f0e", "^"),
        ("chroma_dtw_shift", "Chroma DTW (Shift-Inv)", "#9467bd", "D"),
        ("npu_dual_ast_mert", "NPU Dual (AST+MERT)", "#d62728", "*"),
    ]:
        recs = [e5["k1_clean"][m][s]["recall"] for s in shifts]
        ax0.plot(range(len(shifts)), recs, marker=mk, lw=1.8, label=lbl, color=col)
    ax0.set_xticks(range(len(shifts)), sh_lbls, rotation=28, ha="right", fontsize=8)
    ax0.set_ylim(-0.05, 1.08)
    ax0.set_ylabel("Recall @ Calibrated Threshold")
    ax0.set_title("Exp 5: Simulated Domain Shift (1-Shot Clean Enrollment)", fontsize=10, fontweight="bold")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=7.5)

    # Panel B: Prototype Recovery (K=1 Clean vs K=3 Clean vs K=3 Diverse) on Hard Shifts + REAL Pocket
    hard_cats = ["sim_lp_1500Hz", "sim_noise_0dB", "sim_pitch_+2st", "real_pocket"]
    hard_lbls = ["SIM: LP 1.5kHz", "SIM: Noise 0dB", "SIM: +2 Semitones", "REAL: S2 In-Pocket"]
    m_comp = "ast_frame_centered"
    xx = np.arange(len(hard_cats))
    w = 0.25
    k1_vals = [e5["k1_clean"][m_comp][s]["recall"] for s in hard_cats[:3]] + [res["exp1b_cross_session_blind"]["s2_in_pocket_trimmed"][m_comp]["k1"]["recall"]]
    k3c_vals = [e5["k3_clean"][m_comp][s]["recall"] for s in hard_cats[:3]] + [res["exp1b_cross_session_blind"]["s2_in_pocket_trimmed"][m_comp]["k3"]["recall"]]
    k3d_vals = [e5["k3_diverse_sim"][m_comp][s]["recall"] for s in hard_cats[:3]] + [res["exp1c_hand_pocket_diverse"]["diverse_3shot_pocket"][m_comp]["recall"]]
    ax1.bar(xx - w, k1_vals, width=w, label="K=1 Clean", color="#aec7e8")
    ax1.bar(xx, k3c_vals, width=w, label="K=3 Clean", color="#1f77b4")
    ax1.bar(xx + w, k3d_vals, width=w, label="K=3 Diverse (incl. shifted/real)", color="#2ca02c")
    for idx, (v1, v2, v3) in enumerate(zip(k1_vals, k3c_vals, k3d_vals)):
        ax1.text(idx - w, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=8)
        ax1.text(idx, v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=8)
        ax1.text(idx + w, v3 + 0.02, f"{v3:.2f}", ha="center", fontsize=8)
    ax1.set_xticks(xx, hard_lbls, fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Recall @ Calibrated Threshold")
    ax1.set_title("Bottleneck #3: Prototype Diversity Recovery (AST Frame)", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_domain_shift_and_prototypes.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
