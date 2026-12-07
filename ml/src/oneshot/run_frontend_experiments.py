"""Experiment 8: Causal, door-agnostic front-ends & Hybrid NPU (AST + Prominence) evaluation.

Reuses existing disk caches intelligently:
  - raw: cache/{yamnet,ast,mert} already complete (44 items) + extracts cache/fe_raw/{pcen_int16,prom_128m}
  - hp500: cache/fe_hp500/yamnet (44/44) & cache/fe_hp500/ast (42/44 -> finishes last 2 BGs)
  - wiener_causal & whiten_causal: yamnet (44/44 complete), skips slow AST on Wiener (proven -6.7 dB S2 SNR attenuation)
  - hp200 & prom_wave: extracts yamnet, pcen_int16, prom_128m + fast AST screen on prom_wave

Evaluates at both k=3.5 and k=4.5:
  - Exp 8A: User's Door S1->S2 Hand & Pocket (S1 cal + non-leaky S2 60s ambient cal), Diverse 3-Shot,
            Pocket-Handling FPs, and 4-Target S1 Sanity (Lock, Unlock, Double-Beep, Mechanical Door),
            including unified NPU Hybrid detectors: npu_hybrid_ast_prom_avg, npu_hybrid_ast_prom_max,
            and npu_hybrid_ast_mert_prom_max.
  - Exp 8B: Public ESC-50 non-overfitting verification (240 clips = 20.0 min: Exp 7A & Exp 7C K=3).

Outputs:
  - reports/oneshot/frontend_results.json
  - reports/oneshot/fig7_frontend_ablation.png
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, roc_auc_score

from src.oneshot.audio_utils import load_wav, trim_clip
from src.oneshot.encoders import (
    _get_ast,
    extract_ast_stream,
    extract_yamnet_stream,
)
from src.oneshot.frontend import (
    FRONTEND_NAMES,
    apply_frontend,
    enroll_patch_templates,
    enrollment_tonality_weight,
    extract_pcen_stream,
    extract_prominence_stream,
    fit_standardizer,
    score_coherent_prominence_stream,
    score_patch_cosine_stream,
)
from src.oneshot.matchers import (
    calibrate_threshold,
    detect_events,
    enroll_sequences,
    score_sequence_stream,
    span_max_score,
    summarize_binary_scores,
)
from src.oneshot.public_benchmark import (
    DISTRACTOR_CLASSES,
    ESC50_AUDIO_DIR,
    TARGET_CLASSES,
    _score_esc_items,
    download_esc50_subset,
)
from src.oneshot.run_experiments import (
    _slice_stream,
    score_method_on_items,
    score_npu_fusion,
)

torch.set_num_threads(8)

OUT_DIR = Path("reports/oneshot")
CACHE_ROOT = OUT_DIR / "cache"

_RAW_16K_MEMO: dict[str, np.ndarray] = {}


def _get_item_wave_16k(item: dict, is_trimmed: bool = False) -> np.ndarray:
    p = item["path"]
    if p not in _RAW_16K_MEMO:
        _RAW_16K_MEMO[p] = load_wav(p, target_sr=16_000)[0].astype(np.float32)
    x = _RAW_16K_MEMO[p]
    if is_trimmed and item.get("trim_s"):
        t0, t1 = item["trim_s"]
        x = trim_clip(x, 16_000, t0, t1).astype(np.float32)
    return x


def _fe_cache_dir(fe_name: str, enc: str) -> Path:
    if fe_name == "raw" and enc in ("yamnet", "ast", "mert"):
        return CACHE_ROOT / enc
    return CACHE_ROOT / f"fe_{fe_name}" / enc


def _cache_npz(path: Path, compute_fn) -> dict[str, np.ndarray]:
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    path.parent.mkdir(parents=True, exist_ok=True)
    data = compute_fn()
    np.savez_compressed(path, **data)
    return data


def _build_user_items(manifest: dict) -> list[tuple[str, dict, bool, bool]]:
    items: list[tuple[str, dict, bool, bool]] = []
    for c in manifest["clips"]:
        items.append((c["id"], c, False, False))
        if c.get("trim_s"):
            items.append((f"{c['id']}_trimmed", c, True, False))
    for b in manifest["backgrounds"]:
        items.append((b["id"], b, False, b.get("session") == "session2_daytime"))
    return items


def _ensure_user_encoder_cache(
    fe_name: str,
    enc: str,
    user_items: list[tuple[str, dict, bool, bool]],
    wave_cache: dict[str, np.ndarray],
    screen_s2_only_180s: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()
    n_new = 0
    for key, item, is_trimmed, is_s2_bg in user_items:
        sub_enc = "ast_screen" if (enc == "ast" and screen_s2_only_180s and is_s2_bg) else enc
        p = _fe_cache_dir(fe_name, sub_enc) / f"{key}.npz"
        if not p.exists():
            n_new += 1
            if key not in wave_cache:
                wave_cache[key] = apply_frontend(_get_item_wave_16k(item, is_trimmed), fe_name, sr=16_000)
            y16 = wave_cache[key]
            if enc == "ast" and screen_s2_only_180s and is_s2_bg:
                y16 = y16[: int(180.0 * 16_000)]

            def _run(_y=y16):
                if enc == "pcen_int16":
                    return extract_pcen_stream(_y, sr=16_000)
                if enc == "prom_128m":
                    return extract_prominence_stream(_y, sr=16_000)
                if enc == "yamnet":
                    return extract_yamnet_stream(_y, sr=16_000)
                if enc == "ast":
                    return extract_ast_stream(_y, sr=16_000)
                raise ValueError(enc)

            out[key] = _cache_npz(p, _run)
        else:
            out[key] = _cache_npz(p, lambda: {})
    if n_new > 0:
        print(f"    [cache fe={fe_name:13s} enc={enc:10s}{' screen' if screen_s2_only_180s else ''}] {n_new} items in {time.perf_counter() - t0:.1f}s")
    return out


# ---------------------------------------------------------------------------
# Physical SNR Audit across Front-Ends
# ---------------------------------------------------------------------------

def compute_snr_audit(manifest: dict) -> dict:
    s1_0 = [c for c in manifest["clips"] if c["category"] == "locking_sound"][0]
    s2_h = [c for c in manifest["clips"] if c["category"] == "s2_in_hand"][0]
    s2_p = [c for c in manifest["clips"] if c["category"] == "s2_in_pocket"][0]

    def _band_db(seg: np.ndarray, sr: int, f0: float, f1: float) -> float:
        X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2 / max(1, len(seg))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        m = (freqs >= f0) & (freqs <= f1)
        return float(10.0 * np.log10(np.mean(X[m]) + 1e-14))

    out = {}
    for label, item, do_trim in [("s1_lock", s1_0, False), ("s2_hand", s2_h, False), ("s2_pocket_trimmed", s2_p, True)]:
        x = _get_item_wave_16k(item, is_trimmed=do_trim)
        sp = item["trimmed_spans"]["lock_melody"] if do_trim else item["spans"]["lock_melody"]
        i0, i1 = int(sp[0] * 16_000), int(sp[1] * 16_000)
        b0, b1 = max(0, i0 - 32_000), max(4000, i0 - 4000)
        out[label] = {}
        for fe in FRONTEND_NAMES:
            y = apply_frontend(x, fe, sr=16_000)
            s_all = float(10.0 * np.log10(np.mean(y[i0:i1] ** 2) + 1e-14))
            b_all = float(10.0 * np.log10(np.mean(y[b0:b1] ** 2) + 1e-14))
            s_hi = _band_db(y[i0:i1], 16_000, 2000.0, 6000.0)
            b_hi = _band_db(y[b0:b1], 16_000, 2000.0, 6000.0)
            b_lo = _band_db(y[b0:b1], 16_000, 50.0, 1000.0)
            out[label][fe] = {
                "total_snr_db": round(s_all - b_all, 2),
                "band_2_6k_snr_db": round(s_hi - b_hi, 2),
                "bg_lt1k_db": round(b_lo, 2),
            }
    return out


# ---------------------------------------------------------------------------
# Scoring Engines: PCEN, Prominence 128-mel, and NPU Hybrid (AST + Prominence)
# ---------------------------------------------------------------------------

def _score_pcen_on_items(
    ref_specs: list[tuple[str, tuple[float, float]]],
    target_items: list[tuple[str, tuple[float, float] | None]],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache: dict,
    enroll_mode: str = "mean",
    centered: bool = True,
) -> dict:
    bg_mean = None
    if centered and cal_bg_ids:
        bg_mean = np.concatenate([cache["pcen_int16"][bid]["pcen"] for bid in cal_bg_ids], axis=0).mean(axis=0).astype(np.float32)
    ref_seqs = [_slice_stream(cache["pcen_int16"][cid]["pcen"], cache["pcen_int16"][cid]["t"], sp, 3) for cid, sp in ref_specs]
    tpl = enroll_sequences(ref_seqs, mode=enroll_mode, bg_mean=bg_mean)

    targets = []
    for tid, sp in target_items:
        d = cache["pcen_int16"][tid]
        sc = score_sequence_stream(d["pcen"], tpl, metric="cosine_slide", bg_mean=bg_mean)
        val = span_max_score(d["t"], sc, sp, tol_s=0.6) if sp is not None else float(np.max(sc))
        targets.append({"id": tid, "score": val, "times": d["t"], "curve": sc})

    bgs = []
    for bid in list(dict.fromkeys(cal_bg_ids + eval_bg_ids)):
        d = cache["pcen_int16"][bid]
        bgs.append({"id": bid, "times": d["t"], "curve": score_sequence_stream(d["pcen"], tpl, metric="cosine_slide", bg_mean=bg_mean)})
    return {"targets": targets, "bgs": bgs}


def _score_prom_on_items(
    ref_specs: list[tuple[str, tuple[float, float]]],
    target_items: list[tuple[str, tuple[float, float] | None]],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache: dict,
    enroll_mode: str = "mean",
    coherent: bool = False,
) -> dict:
    mu, sd = fit_standardizer([cache["prom_128m"][bid]["prom"] for bid in cal_bg_ids], min_std=0.05)

    def _std(feat: np.ndarray) -> np.ndarray:
        return ((feat - mu) / sd).astype(np.float32)

    ref_seqs = [_std(_slice_stream(cache["prom_128m"][cid]["prom"], cache["prom_128m"][cid]["t"], sp, 3)) for cid, sp in ref_specs]
    w_tonal = enrollment_tonality_weight(ref_seqs)
    tpl = enroll_patch_templates(ref_seqs, mode=enroll_mode)
    scorer = score_coherent_prominence_stream if coherent else score_patch_cosine_stream

    targets = []
    for tid, sp in target_items:
        d = cache["prom_128m"][tid]
        sc = scorer(_std(d["prom"]), tpl)
        val = span_max_score(d["t"], sc, sp, tol_s=0.6) if sp is not None else float(np.max(sc))
        targets.append({"id": tid, "score": val, "times": d["t"], "curve": sc})

    bgs = []
    for bid in list(dict.fromkeys(cal_bg_ids + eval_bg_ids)):
        d = cache["prom_128m"][bid]
        bgs.append({"id": bid, "times": d["t"], "curve": scorer(_std(d["prom"]), tpl)})
    return {"targets": targets, "bgs": bgs, "w_tonal": w_tonal}


def _stream_cal_stats(res: dict, cal_bgs: list[str]) -> tuple[float, float]:
    bg_map = {b["id"]: b["curve"] for b in res["bgs"]}
    cat = np.concatenate([bg_map[bid] for bid in cal_bgs], axis=0)
    return float(np.mean(cat)), max(1e-4, float(np.std(cat)))


def _fuse_adaptive(mode_name: str, z_ast: np.ndarray, z_prom: np.ndarray, w_tonal: float) -> np.ndarray:
    if mode_name == "npu_hybrid_ast_prom_adaptive":
        return np.maximum(z_ast, w_tonal * z_prom).astype(np.float32)
    if mode_name == "npu_hybrid_ast_prom_boost":
        return (z_ast + 0.90 * w_tonal * np.maximum(0.0, z_prom - 2.5)).astype(np.float32)
    raise ValueError(mode_name)


def _score_hybrid_on_items(
    mode_name: str,
    ref_specs: list[tuple[str, tuple[float, float]]],
    target_items: list[tuple[str, tuple[float, float] | None]],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache_neural: dict,
    cache_prom: dict,
    enroll_mode: str = "mean",
) -> dict:
    """Fuse AST (and optional MERT) with causal 128-mel prominence on the 50 Hz prominence grid."""
    is_adaptive = mode_name in ("npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost")
    r_ast = score_method_on_items("ast_frame_centered", ref_specs, target_items, cal_bg_ids, eval_bg_ids, cache_neural, enroll_mode=enroll_mode)
    r_prm = _score_prom_on_items(
        ref_specs, target_items, cal_bg_ids, eval_bg_ids, cache_prom, enroll_mode=enroll_mode, coherent=is_adaptive
    )
    w_tonal = float(r_prm["w_tonal"])
    branches = [r_ast, r_prm]
    if "mert" in mode_name:
        r_mrt = score_method_on_items("mert_frame_centered", ref_specs, target_items, cal_bg_ids, eval_bg_ids, cache_neural, enroll_mode=enroll_mode)
        branches.append(r_mrt)

    stats = [_stream_cal_stats(r, cal_bg_ids) for r in branches]
    use_max = mode_name.endswith("_max")

    # Interpolate neural branches onto the 50 Hz prom grid (r_prm) to prevent 10 Hz subsampling loss
    targets = []
    for idx, (tid, sp) in enumerate(target_items):
        ref_t = r_prm["targets"][idx]["times"]
        zs = []
        for br, (mu, sd) in zip(branches, stats):
            c = br["targets"][idx]["curve"]
            if len(br["targets"][idx]["times"]) != len(ref_t):
                c = np.interp(ref_t, br["targets"][idx]["times"], c)
            zs.append((c - mu) / sd)
        if is_adaptive:
            fused = _fuse_adaptive(mode_name, zs[0], zs[1], w_tonal)
        else:
            fused = (np.maximum.reduce(zs) if use_max else (np.sum(zs, axis=0) / len(zs))).astype(np.float32)
        val = span_max_score(ref_t, fused, sp, tol_s=0.6) if sp is not None else float(np.max(fused))
        targets.append({"id": tid, "score": val, "times": ref_t, "curve": fused})

    b_maps = [{b["id"]: b for b in br["bgs"]} for br in branches]
    bgs = []
    for bid in list(dict.fromkeys(cal_bg_ids + eval_bg_ids)):
        ref_t = b_maps[1][bid]["times"]
        zs = []
        for bm, (mu, sd) in zip(b_maps, stats):
            c = bm[bid]["curve"]
            if len(bm[bid]["times"]) != len(ref_t):
                c = np.interp(ref_t, bm[bid]["times"], c)
            zs.append((c - mu) / sd)
        if is_adaptive:
            fused = _fuse_adaptive(mode_name, zs[0], zs[1], w_tonal)
        else:
            fused = (np.maximum.reduce(zs) if use_max else (np.sum(zs, axis=0) / len(zs))).astype(np.float32)
        bgs.append({"id": bid, "times": ref_t, "curve": fused})
    return {"targets": targets, "bgs": bgs}


def eval_fold_ks(
    method: str,
    folds: list[dict],
    cache: dict,
    prom_cache: dict | None = None,
    enroll_mode: str = "mean",
    ks: tuple[float, ...] = (3.5, 4.5),
) -> dict[str, dict]:
    """Compute fold scores once and return exact summary dicts for each calibration k."""
    p_cache = prom_cache if prom_cache is not None else cache
    pos_scores, hneg_scores, bg_peak_scores = [], [], []
    bg_streams_s, bg_streams_t = [], []
    eval_bg_min = 0.0
    th_by_k: dict[float, list[float]] = {k: [] for k in ks}
    fold_counts: list[tuple[int, int, int]] = []

    for f in folds:
        cal_bgs = f["cal_bg_ids"]
        eval_bgs = f["eval_bg_ids"]
        all_targets = f["eval_pos"] + f["eval_hneg"]

        if method == "pcen_int16_centered":
            res = _score_pcen_on_items(f["refs"], all_targets, cal_bgs, eval_bgs, cache, enroll_mode=enroll_mode, centered=True)
        elif method in ("prom_128m_zncc", "prom_128m_coherent"):
            res = _score_prom_on_items(
                f["refs"], all_targets, cal_bgs, eval_bgs, p_cache, enroll_mode=enroll_mode, coherent=(method == "prom_128m_coherent")
            )
        elif method.startswith("npu_hybrid_"):
            res = _score_hybrid_on_items(method, f["refs"], all_targets, cal_bgs, eval_bgs, cache, p_cache, enroll_mode=enroll_mode)
        elif method == "npu_dual_ast_mert":
            res = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), f["refs"], all_targets, cal_bgs, eval_bgs, cache, enroll_mode=enroll_mode)
        else:
            res = score_method_on_items(method, f["refs"], all_targets, cal_bgs, eval_bgs, cache, enroll_mode=enroll_mode)

        bg_map = {b["id"]: b for b in res["bgs"]}
        cal_cat = np.concatenate([bg_map[bid]["curve"] for bid in cal_bgs], axis=0)
        for k in ks:
            th_by_k[k].append(calibrate_threshold(cal_cat, method="std_k", k=k))

        n_pos = len(f["eval_pos"])
        n_hneg = len(f["eval_hneg"])
        fold_counts.append((n_pos, n_hneg, len(eval_bgs)))
        for t in res["targets"][:n_pos]:
            pos_scores.append(t["score"])
        for t in res["targets"][n_pos:]:
            hneg_scores.append(t["score"])

        for bid in eval_bgs:
            b = bg_map[bid]
            bg_streams_t.append(b["times"])
            bg_streams_s.append(b["curve"])
            eval_bg_min += f["bg_durations"][bid] / 60.0
            pks = detect_events(b["times"], b["curve"], float(np.min(b["curve"])), refractory_s=1.5)
            bg_peak_scores.extend([s for _, s in pks] if pks else [float(np.max(b["curve"]))])

    out: dict[str, dict] = {}
    for k in ks:
        ths = th_by_k[k]
        exact_pos_hits = 0
        exact_hneg_fps = 0
        exact_bg_fas = 0
        ip = ih = ib = 0
        for fi, (np_, nh_, nb_) in enumerate(fold_counts):
            th = ths[fi]
            exact_pos_hits += sum(1 for s in pos_scores[ip : ip + np_] if s >= th)
            exact_hneg_fps += sum(1 for s in hneg_scores[ih : ih + nh_] if s >= th)
            for bi in range(nb_):
                exact_bg_fas += len(detect_events(bg_streams_t[ib + bi], bg_streams_s[ib + bi], th, refractory_s=1.5))
            ip += np_; ih += nh_; ib += nb_
        summary = summarize_binary_scores(
            pos_scores, hneg_scores, bg_peak_scores, bg_streams_s, bg_streams_t, eval_bg_min, float(np.mean(ths))
        )
        upper_count_95 = 0.5 * float(chi2.ppf(0.95, 2 * (exact_bg_fas + 1)))
        summary["pos_hits"] = int(exact_pos_hits)
        summary["recall"] = round(exact_pos_hits / max(1, len(pos_scores)), 4)
        summary["hard_neg_fps"] = int(exact_hneg_fps)
        summary["hard_neg_fp_rate"] = round(exact_hneg_fps / max(1, len(hneg_scores)), 4)
        summary["bg_fa_count"] = int(exact_bg_fas)
        summary["bg_fa_per_h"] = round(exact_bg_fas / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
        summary["bg_fa_per_h_95_upper"] = round(upper_count_95 / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
        summary["eval_bg_min"] = round(float(eval_bg_min), 2)
        out[f"k{k}"] = summary
    return out


# ---------------------------------------------------------------------------
# Fold Builders (B1, B2, B3, S2 Cal60)
# ---------------------------------------------------------------------------

def _make_s2_split_cache(cache: dict, s2_bg_id: str, split_s: float = 60.0, total_s: float = 590.47) -> tuple[dict, dict[str, float]]:
    split_cache = {enc: dict(d) for enc, d in cache.items()}
    for enc in list(split_cache.keys()):
        if s2_bg_id not in split_cache[enc]:
            continue
        item = split_cache[enc][s2_bg_id]
        ts = item["t"]
        m_cal = ts <= split_s
        m_ev = ts > split_s
        feat_key = "prom" if "prom" in item else ("pcen" if "pcen" in item else "emb")
        split_cache[enc][f"{s2_bg_id}_cal60"] = {feat_key: item[feat_key][m_cal], "t": ts[m_cal]}
        split_cache[enc][f"{s2_bg_id}_eval"] = {feat_key: item[feat_key][m_ev], "t": ts[m_ev]}
    return split_cache, {f"{s2_bg_id}_cal60": split_s, f"{s2_bg_id}_eval": max(1.0, total_s - split_s)}


def _build_b1_b2_b3_folds(manifest: dict, s2_split_durs: dict[str, float], s2_screen_dur_s: float | None = None):
    s1_lock = [c for c in manifest["clips"] if c["category"] == "locking_sound"]
    s1_open = [c for c in manifest["clips"] if c["category"] == "opening_the_door"]
    s1_door = [c for c in manifest["clips"] if c["category"] == "door_sounds"]
    s2_hand = [c for c in manifest["clips"] if c["category"] == "s2_in_hand"]
    s2_pocket = [c for c in manifest["clips"] if c["category"] == "s2_in_pocket"]
    s1_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session1_midnight"]
    s2_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session2_daytime"]
    bg_durs = {b["id"]: b["duration_s"] for b in manifest["backgrounds"]}
    bg_durs.update(s2_split_durs)

    s1_bg_ids = [b["id"] for b in s1_bgs]
    s2_bg_ids = [b["id"] for b in s2_bgs]
    s2_id = s2_bg_ids[0]
    if s2_screen_dur_s is not None:
        bg_durs[s2_id] = s2_screen_dur_s
        bg_durs[f"{s2_id}_eval"] = max(1.0, s2_screen_dur_s - 60.0)

    rng = np.random.default_rng(42)
    ref_sets_k3 = [[(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in sorted(rng.choice(10, 3, replace=False))] for _ in range(5)]

    hand_pos = [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_hand]
    pocket_pos = [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for c in s2_pocket]
    pocket_raw_pos = [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_pocket]
    hneg_s1 = [(c["id"], None) for c in s1_open + s1_door]

    def _b1_folds(pos_specs, cal_mode: str, k_shot: int) -> list[dict]:
        cal_ids = s1_bg_ids if cal_mode == "s1_cal" else [f"{s2_id}_cal60"]
        eval_ids = s2_bg_ids if cal_mode == "s1_cal" else [f"{s2_id}_eval"]
        if k_shot == 1:
            return [{
                "refs": [(s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"]))],
                "eval_pos": pos_specs,
                "eval_hneg": hneg_s1,
                "cal_bg_ids": cal_ids,
                "eval_bg_ids": eval_ids,
                "bg_durations": bg_durs,
            } for i in range(10)]
        return [{
            "refs": refs,
            "eval_pos": pos_specs,
            "eval_hneg": hneg_s1,
            "cal_bg_ids": cal_ids,
            "eval_bg_ids": eval_ids,
            "bg_durations": bg_durs,
        } for refs in ref_sets_k3]

    folds_diverse3 = [{
        "refs": [
            (s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"])),
            (s2_hand[i]["id"], tuple(s2_hand[i]["spans"]["lock_melody"])),
            (f"{s2_pocket[(i + 1) % 5]['id']}_trimmed", tuple(s2_pocket[(i + 1) % 5]["trimmed_spans"]["lock_melody"])),
        ],
        "eval_pos": [(f"{c['id']}_trimmed", tuple(c["trimmed_spans"]["lock_melody"])) for j, c in enumerate(s2_pocket) if j != (i + 1) % 5],
        "eval_hneg": hneg_s1,
        "cal_bg_ids": s1_bg_ids,
        "eval_bg_ids": s2_bg_ids,
        "bg_durations": bg_durs,
    } for i in range(5)]

    folds_s1_lock = [{
        "refs": [(s1_lock[i]["id"], tuple(s1_lock[i]["spans"]["lock_melody"]))],
        "eval_pos": [(c["id"], tuple(c["spans"]["lock_melody"])) for j, c in enumerate(s1_lock) if j != i],
        "eval_hneg": hneg_s1,
        "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != (i % 3)],
        "eval_bg_ids": [s1_bgs[i % 3]["id"]],
        "bg_durations": bg_durs,
    } for i in range(10)]

    folds_s1_unlock = [{
        "refs": [(s1_open[i]["id"], tuple(s1_open[i]["spans"]["unlock_melody"]))],
        "eval_pos": [(c["id"], tuple(c["spans"]["unlock_melody"])) for j, c in enumerate(s1_open) if j != i],
        "eval_hneg": [(c["id"], None) for c in s1_lock + s1_door],
        "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != (i % 3)],
        "eval_bg_ids": [s1_bgs[i % 3]["id"]],
        "bg_durations": bg_durs,
    } for i in range(10)]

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

    folds_mech_door = [{
        "refs": [(s1_door[i]["id"], tuple(s1_door[i]["spans"]["mechanical_door"]))],
        "eval_pos": [(c["id"], tuple(c["spans"]["mechanical_door"])) for j, c in enumerate(s1_door) if j != i],
        "eval_hneg": [(c["id"], None) for c in s1_lock],
        "cal_bg_ids": [b["id"] for j, b in enumerate(s1_bgs) if j != (i % 3)],
        "eval_bg_ids": [s1_bgs[i % 3]["id"]],
        "bg_durations": bg_durs,
    } for i in range(5)]

    return {
        "b1_hand_k1_s1cal": _b1_folds(hand_pos, "s1_cal", 1),
        "b1_hand_k3_s1cal": _b1_folds(hand_pos, "s1_cal", 3),
        "b1_pocket_k1_s1cal": _b1_folds(pocket_pos, "s1_cal", 1),
        "b1_pocket_k3_s1cal": _b1_folds(pocket_pos, "s1_cal", 3),
        "b1_pocket_raw_k3_s1cal": _b1_folds(pocket_raw_pos, "s1_cal", 3),
        "b1_hand_k3_s2cal": _b1_folds(hand_pos, "s2_cal", 3),
        "b1_pocket_k3_s2cal": _b1_folds(pocket_pos, "s2_cal", 3),
        "b2_diverse3_pocket": folds_diverse3,
        "b3_s1_lock_k1": folds_s1_lock,
        "b3_s1_unlock_k1": folds_s1_unlock,
        "b3_s2_beep_k1": folds_beep,
        "b3_s1_mech_door_k1": folds_mech_door,
        "_s1_lock": s1_lock,
        "_s2_pocket": s2_pocket,
        "_s1_bg_ids": s1_bg_ids,
        "_s2_bg_ids": s2_bg_ids,
    }


def _check_pocket_handling_fps(
    method: str,
    s1_lock: list[dict],
    s2_pocket: list[dict],
    s1_bg_ids: list[str],
    s2_bg_ids: list[str],
    cache: dict,
    prom_cache: dict,
    ks: tuple[float, ...] = (3.5, 4.5),
) -> dict:
    refs_3_s1 = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]
    untrimmed_items = [(c["id"], tuple(c["spans"]["lock_melody"])) for c in s2_pocket]
    if method == "pcen_int16_centered":
        r_u = _score_pcen_on_items(refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, cache)
    elif method in ("prom_128m_zncc", "prom_128m_coherent"):
        r_u = _score_prom_on_items(refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, prom_cache, coherent=(method == "prom_128m_coherent"))
    elif method.startswith("npu_hybrid_"):
        r_u = _score_hybrid_on_items(method, refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, cache, prom_cache)
    else:
        r_u = score_method_on_items(method, refs_3_s1, untrimmed_items, s1_bg_ids, s2_bg_ids, cache)
    cal_cat = np.concatenate([b["curve"] for b in r_u["bgs"] if b["id"] in s1_bg_ids], axis=0)
    out = {}
    for k in ks:
        th_u = calibrate_threshold(cal_cat, k=k)
        n_clips = 0
        n_events = 0
        for t_out, c_meta in zip(r_u["targets"], s2_pocket):
            dur = c_meta["duration_s"]
            evts = detect_events(t_out["times"], t_out["curve"], th_u, refractory_s=1.5)
            h_evts = [e for e in evts if (e[0] < 4.5) or (e[0] > dur - 3.5)]
            if h_evts:
                n_clips += 1
                n_events += len(h_evts)
        out[f"k{k}"] = {"clips_with_handling_fp": n_clips, "total_clips": len(s2_pocket), "handling_fp_events": n_events}
    return out


# ---------------------------------------------------------------------------
# Exp 8B: Public ESC-50 (240 clips = 20.0 min) Verification
# ---------------------------------------------------------------------------

def _cache_esc50_fast(subset: list[dict]) -> dict[str, dict]:
    """Load existing ESC-50 ast/mert/yamnet/dsp caches + extract prom_128m & pcen_int16 (~6s)."""
    esc_base = CACHE_ROOT / "esc50"
    esc_fe = CACHE_ROOT / "fe_raw_esc50"
    (esc_fe / "pcen_int16").mkdir(parents=True, exist_ok=True)
    (esc_fe / "prom_128m").mkdir(parents=True, exist_ok=True)

    stems = [Path(r["filename"]).stem for r in subset]
    todo = [
        r for r in subset
        if not (esc_fe / "pcen_int16" / f"{Path(r['filename']).stem}.npz").exists()
        or not (esc_fe / "prom_128m" / f"{Path(r['filename']).stem}.npz").exists()
    ]
    if todo:
        t0 = time.perf_counter()
        for r in todo:
            st = Path(r["filename"]).stem
            x16, _ = load_wav(ESC50_AUDIO_DIR / r["filename"], target_sr=16_000)
            p_path = esc_fe / "pcen_int16" / f"{st}.npz"
            if not p_path.exists():
                np.savez_compressed(p_path, **extract_pcen_stream(x16, sr=16_000))
            pr_path = esc_fe / "prom_128m" / f"{st}.npz"
            if not pr_path.exists():
                np.savez_compressed(pr_path, **extract_prominence_stream(x16, sr=16_000))
        print(f"  [esc50 fast cache] pcen_int16 + prom_128m for {len(todo)} clips in {time.perf_counter() - t0:.1f}s")

    out: dict[str, dict] = {enc: {} for enc in ("dsp", "yamnet", "ast", "mert", "pcen_int16", "prom_128m")}
    for st in stems:
        for enc in ("dsp", "yamnet", "ast", "mert"):
            with np.load(esc_base / enc / f"{st}.npz", allow_pickle=False) as z:
                out[enc][st] = {k: z[k] for k in z.files}
        for enc in ("pcen_int16", "prom_128m"):
            with np.load(esc_fe / enc / f"{st}.npz", allow_pickle=False) as z:
                out[enc][st] = {k: z[k] for k in z.files}
    return out


def _score_pcen_esc(ref_items, eval_stems, ref_cache, eval_cache, bg_mean: np.ndarray | None) -> list[float]:
    refs = [_slice_stream(ref_cache["pcen_int16"][cid]["pcen"], ref_cache["pcen_int16"][cid]["t"], sp, 3) for cid, sp in ref_items]
    tpl = enroll_sequences(refs, mode="mean", bg_mean=bg_mean)
    return [float(np.max(score_sequence_stream(eval_cache["pcen_int16"][eid]["pcen"], tpl, metric="cosine_slide", bg_mean=bg_mean))) for eid in eval_stems]


def _score_prom_esc(
    ref_items, eval_stems, ref_cache, eval_cache, mu: np.ndarray, sd: np.ndarray,
    return_curves: bool = False, coherent: bool = False, return_tonal: bool = False,
):
    refs = [((_slice_stream(ref_cache["prom_128m"][cid]["prom"], ref_cache["prom_128m"][cid]["t"], sp, 3) - mu) / sd).astype(np.float32) for cid, sp in ref_items]
    w_tonal = enrollment_tonality_weight(refs)
    tpl = enroll_patch_templates(refs, mode="mean")
    scorer = score_coherent_prominence_stream if coherent else score_patch_cosine_stream
    maxes, curves = [], []
    for eid in eval_stems:
        d = eval_cache["prom_128m"][eid]
        sc = scorer(((d["prom"] - mu) / sd).astype(np.float32), tpl)
        maxes.append(float(np.max(sc)))
        if return_curves:
            curves.append((d["t"], sc))
    if return_tonal and return_curves:
        return maxes, curves, w_tonal
    return (maxes, curves) if return_curves else maxes


def _run_esc50_exp8b(raw_cache: dict, manifest: dict) -> dict:
    subset = download_esc50_subset()
    esc_cache = _cache_esc50_fast(subset)
    stems = [Path(r["filename"]).stem for r in subset]
    stem_to_row = {Path(r["filename"]).stem: r for r in subset}

    s1_lock = [c for c in manifest["clips"] if c["category"] == "locking_sound"]
    s1_bg_ids = [b["id"] for b in manifest["backgrounds"] if b["session"] == "session1_midnight"]
    refs_s1 = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]

    # Exp 7A: Zero-exposure hard-negative rejection across 240 ESC-50 clips at k=3.5 & k=4.5
    print("\n--- Exp 8B-1: Public ESC-50 (240 clips) Hard-Negative Rejection (0 exposure) ---")
    mu_s1_prm, sd_s1_prm = fit_standardizer([raw_cache["prom_128m"][bid]["prom"] for bid in s1_bg_ids], min_std=0.05)
    bm_s1_pcen = np.concatenate([raw_cache["pcen_int16"][bid]["pcen"] for bid in s1_bg_ids], axis=0).mean(0).astype(np.float32)
    bm_s1_ast = np.concatenate([raw_cache["ast"][bid]["emb"] for bid in s1_bg_ids], axis=0).mean(0).astype(np.float32)

    rb_ast = score_method_on_items("ast_frame_centered", refs_s1, [], s1_bg_ids, [], raw_cache)
    mu1_a, sd1_a = _stream_cal_stats(rb_ast, s1_bg_ids)
    _, c_ast_7a = _score_esc_items("ast_frame_centered", refs_s1, stems, raw_cache, esc_cache, bg_mean=bm_s1_ast, return_curves=True)

    methods_7a = (
        "pcen_int16_centered",
        "prom_128m_zncc",
        "prom_128m_coherent",
        "ast_frame_centered",
        "npu_hybrid_ast_prom_avg",
        "npu_hybrid_ast_prom_max",
        "npu_hybrid_ast_prom_adaptive",
        "npu_hybrid_ast_prom_boost",
    )
    exp7a = {}
    for m in methods_7a:
        if m == "pcen_int16_centered":
            r_s1 = _score_pcen_on_items(refs_s1, [], s1_bg_ids, [], raw_cache)
            cal_cat = np.concatenate([b["curve"] for b in r_s1["bgs"]], axis=0)
            scores = _score_pcen_esc(refs_s1, stems, raw_cache, esc_cache, bg_mean=bm_s1_pcen)
        elif m in ("prom_128m_zncc", "prom_128m_coherent"):
            coh = m == "prom_128m_coherent"
            r_s1 = _score_prom_on_items(refs_s1, [], s1_bg_ids, [], raw_cache, coherent=coh)
            cal_cat = np.concatenate([b["curve"] for b in r_s1["bgs"]], axis=0)
            scores = _score_prom_esc(refs_s1, stems, raw_cache, esc_cache, mu_s1_prm, sd_s1_prm, coherent=coh)
        elif m == "ast_frame_centered":
            cal_cat = np.concatenate([b["curve"] for b in rb_ast["bgs"]], axis=0)
            scores = _score_esc_items(m, refs_s1, stems, raw_cache, esc_cache, bg_mean=bm_s1_ast)
        else:
            is_adapt = m in ("npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost")
            r_hyb = _score_hybrid_on_items(m, refs_s1, [], s1_bg_ids, [], raw_cache, raw_cache)
            cal_cat = np.concatenate([b["curve"] for b in r_hyb["bgs"]], axis=0)
            rb_prm = _score_prom_on_items(refs_s1, [], s1_bg_ids, [], raw_cache, coherent=is_adapt)
            mu2, sd2 = _stream_cal_stats(rb_prm, s1_bg_ids)
            _, c_prm, w_tonal = _score_prom_esc(
                refs_s1, stems, raw_cache, esc_cache, mu_s1_prm, sd_s1_prm, return_curves=True, coherent=is_adapt, return_tonal=True
            )
            use_max = m.endswith("_max")
            scores = []
            for (t1, s1), (t2, s2) in zip(c_ast_7a, c_prm):
                z1 = (np.interp(t2, t1, s1) - mu1_a) / sd1_a
                z2 = (s2 - mu2) / sd2
                if is_adapt:
                    zf = _fuse_adaptive(m, z1, z2, w_tonal)
                else:
                    zf = np.maximum(z1, z2) if use_max else 0.5 * (z1 + z2)
                scores.append(float(np.max(zf)))

        res_k = {}
        for k in (3.5, 4.5):
            th = calibrate_threshold(cal_cat, k=k)
            fps = sum(1 for s in scores if s >= th)
            by_cat_fp = defaultdict(int)
            by_cat_n = defaultdict(int)
            for st, sc in zip(stems, scores):
                cat = stem_to_row[st]["category"]
                by_cat_n[cat] += 1
                if sc >= th:
                    by_cat_fp[cat] += 1
            res_k[f"k{k}"] = {
                "threshold": round(float(th), 4),
                "total_fps": fps,
                "total_clips": len(stems),
                "fp_rate": round(fps / len(stems), 4),
                "by_category_fp_rate": {c: round(by_cat_fp[c] / by_cat_n[c], 3) for c in TARGET_CLASSES + DISTRACTOR_CLASSES},
            }
        exp7a[m] = res_k
        print(f"    {m:28s} | k3.5 FPs={res_k['k3.5']['total_fps']:3d}/240 ({res_k['k3.5']['fp_rate']:.1%}) | k4.5 FPs={res_k['k4.5']['total_fps']:2d}/240 ({res_k['k4.5']['fp_rate']:.1%})")

    # Exp 7C: Cross-Instance Semantic Generalization (grouped by src_file, K=3)
    print("\n--- Exp 8B-2: Public ESC-50 Cross-Instance Generalization (K=3 unseen src_file) ---")
    dist_stems = [Path(r["filename"]).stem for r in subset if r["category"] in DISTRACTOR_CLASSES]
    bm_dist_ast = np.concatenate([esc_cache["ast"][st]["emb"] for st in dist_stems], axis=0).mean(0).astype(np.float32)
    bm_dist_pcen = np.concatenate([esc_cache["pcen_int16"][st]["pcen"] for st in dist_stems], axis=0).mean(0).astype(np.float32)
    mu_dist_prm, sd_dist_prm = fit_standardizer([esc_cache["prom_128m"][st]["prom"] for st in dist_stems], min_std=0.05)

    # Precompute 10 ESC-50 K=3 folds + AST curves once (identical seed=42)
    rng = np.random.default_rng(42)
    folds_7c: dict[str, list] = {}
    for cat in TARGET_CLASSES:
        cat_rows = [r for r in subset if r["category"] == cat]
        unique_srcs = sorted({r["src_file"] for r in cat_rows})
        fl = []
        for _ in range(10):
            chosen_srcs = set(rng.choice(unique_srcs, size=3, replace=False).tolist())
            refs = []
            for src_id in chosen_srcs:
                pick = [r for r in cat_rows if r["src_file"] == src_id][0]
                st = Path(pick["filename"]).stem
                refs.append((st, tuple(esc_cache["dsp"][st]["auto_span"].tolist())))
            eval_rows = [r for r in subset if (r["category"] == cat and r["src_file"] not in chosen_srcs) or (r["category"] != cat)]
            eval_stems = [Path(r["filename"]).stem for r in eval_rows]
            y_true = np.array([1 if r["category"] == cat else 0 for r in eval_rows], dtype=int)
            _, c_ast = _score_esc_items("ast_frame_centered", refs, eval_stems, esc_cache, esc_cache, bg_mean=bm_dist_ast, return_curves=True)
            fl.append((refs, eval_stems, y_true, c_ast))
        folds_7c[cat] = fl

    exp7c_k3 = {}
    for m in (
        "pcen_int16_centered",
        "prom_128m_zncc",
        "prom_128m_coherent",
        "ast_frame_centered",
        "npu_hybrid_ast_prom_avg",
        "npu_hybrid_ast_prom_max",
        "npu_hybrid_ast_prom_adaptive",
        "npu_hybrid_ast_prom_boost",
    ):
        cat_prs, cat_rocs = {}, {}
        for cat in TARGET_CLASSES:
            prs, rocs = [], []
            for refs, eval_stems, y_true, c_ast in folds_7c[cat]:
                if m == "pcen_int16_centered":
                    scores = _score_pcen_esc(refs, eval_stems, esc_cache, esc_cache, bg_mean=bm_dist_pcen)
                elif m in ("prom_128m_zncc", "prom_128m_coherent"):
                    scores = _score_prom_esc(refs, eval_stems, esc_cache, esc_cache, mu_dist_prm, sd_dist_prm, coherent=(m == "prom_128m_coherent"))
                elif m == "ast_frame_centered":
                    scores = [float(np.max(s1)) for _, s1 in c_ast]
                else:
                    is_adapt = m in ("npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost")
                    d_mask = [stem_to_row[st]["category"] in DISTRACTOR_CLASSES for st in eval_stems]
                    dc1 = np.concatenate([c_ast[i][1] for i, ok in enumerate(d_mask) if ok])
                    mu1, sd1 = float(dc1.mean()), max(1e-4, float(dc1.std()))
                    _, c_prm, w_tonal = _score_prom_esc(
                        refs, eval_stems, esc_cache, esc_cache, mu_dist_prm, sd_dist_prm, return_curves=True, coherent=is_adapt, return_tonal=True
                    )
                    if is_adapt and w_tonal == 0.0:
                        scores = [float(np.max((s1 - mu1) / sd1)) for _, s1 in c_ast]
                    else:
                        dc2 = np.concatenate([c_prm[i][1] for i, ok in enumerate(d_mask) if ok])
                        mu2, sd2 = float(dc2.mean()), max(1e-4, float(dc2.std()))
                        use_max = m.endswith("_max")
                        scores = []
                        for (t1, s1), (t2, s2) in zip(c_ast, c_prm):
                            z1 = (np.interp(t2, t1, s1) - mu1) / sd1
                            z2 = (s2 - mu2) / sd2
                            zf = _fuse_adaptive(m, z1, z2, w_tonal) if is_adapt else (np.maximum(z1, z2) if use_max else 0.5 * (z1 + z2))
                            scores.append(float(np.max(zf)))
                prs.append(float(average_precision_score(y_true, scores)))
                rocs.append(float(roc_auc_score(y_true, scores)))
            cat_prs[cat] = round(float(np.mean(prs)), 4)
            cat_rocs[cat] = round(float(np.mean(rocs)), 4)
        exp7c_k3[m] = {
            "macro_pr_auc": round(float(np.mean(list(cat_prs.values()))), 4),
            "macro_roc_auc": round(float(np.mean(list(cat_rocs.values()))), 4),
            "per_class_pr_auc": cat_prs,
            "per_class_roc_auc": cat_rocs,
        }
        print(f"    {m:28s} | Macro PR={exp7c_k3[m]['macro_pr_auc']:.3f} | knock={cat_prs['door_wood_knock']:.2f} creak={cat_prs['door_wood_creaks']:.2f} alarm={cat_prs['clock_alarm']:.2f} bell={cat_prs['church_bells']:.2f}")

    return {"exp7a_public_hard_neg_rejection": exp7a, "exp7c_k3_cross_instance": exp7c_k3}


# ---------------------------------------------------------------------------
# Figure 7: Hybrid AST + Causal Prominence & Front-End Ablation
# ---------------------------------------------------------------------------

def plot_fig7(results: dict, out_path: Path):
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 10.0, "axes.labelsize": 8.6})
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.3), dpi=300)

    exp8a = results["exp8a_user_door"]
    # Panel A: Progression from Raw AST -> HP500 AST -> PCEN_int16 -> Prom -> Adaptive Coherent Hybrids
    ax = axes[0]
    entries = [
        ("Raw AST\n(NPU)", exp8a["ast_frame_centered_raw"]),
        ("HP500\nAST", exp8a["ast_frame_centered_hp500"]),
        ("PCEN\nint16", exp8a["pcen_int16_centered_hp200"]),
        ("Prom\nWhole", exp8a["prom_128m_zncc_raw"]),
        ("Prom\nCoherent", exp8a["prom_128m_coherent_raw"]),
        ("Hybrid\nAdaptive", exp8a["npu_hybrid_ast_prom_adaptive_raw"]),
        ("Hybrid\nBoost", exp8a["npu_hybrid_ast_prom_boost_raw"]),
    ]
    labels = [e[0] for e in entries]
    hand_pr = [e[1]["b1_hand_k3_s1cal"]["k3.5"]["pr_auc"] for e in entries]
    pkt_pr = [e[1]["b1_pocket_k3_s1cal"]["k3.5"]["pr_auc"] for e in entries]
    hand_rec = [e[1]["b1_hand_k3_s1cal"]["k3.5"]["recall"] for e in entries]
    pkt_rec = [e[1]["b1_pocket_k3_s1cal"]["k3.5"]["recall"] for e in entries]

    x = np.arange(len(entries))
    w = 0.20
    ax.bar(x - 1.5 * w, hand_pr, w, label="Hand PR-AUC", color="#1b9e77")
    ax.bar(x - 0.5 * w, pkt_pr, w, label="Pocket PR-AUC", color="#66c2a5")
    ax.bar(x + 0.5 * w, hand_rec, w, label="Hand Rec @k=3.5", color="#386cb0", hatch="//", edgecolor="white")
    ax.bar(x + 1.5 * w, pkt_rec, w, label="Pocket Rec @k=3.5", color="#8da0cb", hatch="//", edgecolor="white")
    for xi, (hp, pp) in enumerate(zip(hand_pr, pkt_pr)):
        off_p = 0.045 if abs(hp - pp) < 0.05 else 0.015
        ax.text(xi - 1.5 * w, hp + 0.012, f"{hp:.2f}", ha="center", va="bottom", fontsize=6.1)
        ax.text(xi - 0.5 * w, pp + off_p, f"{pp:.2f}", ha="center", va="bottom", fontsize=6.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score / Recall (Blind S1 -> S2, K=3)")
    ax.set_title("A. Blind S1 -> S2 Hand & Pocket Transfer (k=3.5)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")

    # Panel B: 4-Target S1 Sanity + Diverse 3-Shot Recovery (AST vs Coherent Prom vs Adaptive Hybrids)
    ax = axes[1]
    t_keys = [
        ("S1 Lock\n(K=1)", "b3_s1_lock_k1"),
        ("S1 Unlock\n(K=1)", "b3_s1_unlock_k1"),
        ("S2 Beep\n(K=1)", "b3_s2_beep_k1"),
        ("S1 Mech\nDoor (K=1)", "b3_s1_mech_door_k1"),
        ("Diverse3\n->Pocket", "b2_diverse3_pocket"),
    ]
    comp = [
        ("AST raw", exp8a["ast_frame_centered_raw"], "#999999"),
        ("Prom Coherent", exp8a["prom_128m_coherent_raw"], "#386cb0"),
        ("Hybrid Adaptive", exp8a["npu_hybrid_ast_prom_adaptive_raw"], "#1b9e77"),
        ("Hybrid Boost", exp8a["npu_hybrid_ast_prom_boost_raw"], "#d95f02"),
    ]
    xb = np.arange(len(t_keys))
    wb = 0.20
    for ci, (cname, cdict, col) in enumerate(comp):
        vals = [cdict[fk]["k3.5"]["pr_auc"] for _, fk in t_keys]
        off = (ci - 1.5) * wb
        ax.bar(xb + off, vals, wb, label=cname, color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels([t[0] for t in t_keys], fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("PR-AUC")
    ax.set_title("B. Complementarity Across 4 Real Targets & Diverse 3-Shot")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel C: Public ESC-50 Verification (Exp 7C K=3 + Exp 7A FPs)
    ax = axes[2]
    esc_7c = results["exp8b_esc50"]["exp7c_k3_cross_instance"]
    esc_7a = results["exp8b_esc50"]["exp7a_public_hard_neg_rejection"]
    classes = ["door_wood_knock", "door_wood_creaks", "clock_alarm", "church_bells"]
    clabels = ["Wood\nKnock", "Wood\nCreaks", "Clock\nAlarm", "Church\nBells", "Macro\nAvg"]
    xc = np.arange(len(clabels))
    wc = 0.16
    c_models = [
        ("AST", "ast_frame_centered", "#999999"),
        ("Prom Whole", "prom_128m_zncc", "#386cb0"),
        ("Naive Hyb Max", "npu_hybrid_ast_prom_max", "#b2182b"),
        ("Hybrid Adaptive", "npu_hybrid_ast_prom_adaptive", "#1b9e77"),
        ("Hybrid Boost", "npu_hybrid_ast_prom_boost", "#d95f02"),
    ]
    for ci, (cname, mkey, col) in enumerate(c_models):
        d = esc_7c[mkey]
        vals = [d["per_class_pr_auc"][c] for c in classes] + [d["macro_pr_auc"]]
        fps_45 = esc_7a[mkey]["k4.5"]["total_fps"]
        off = (ci - 2.0) * wc
        ax.bar(xc + off, vals, wc, label=f"{cname} (7A k4.5: {fps_45}/240)", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(clabels, fontsize=8.0)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("PR-AUC (K=3 Unseen src_file)")
    ax.set_title("C. Public ESC-50 Unseen Generalization (7C) & 0-Exposure FPs (7A)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.9, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    t0_all = time.perf_counter()
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    user_items = _build_user_items(manifest)
    s2_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session2_daytime"]
    s2_bg_id = s2_bgs[0]["id"]
    s2_total_dur = s2_bgs[0]["duration_s"]
    folds_full = _build_b1_b2_b3_folds(manifest, {f"{s2_bg_id}_cal60": 60.0, f"{s2_bg_id}_eval": s2_total_dur - 60.0})

    print(f"=== Experiment 8: Causal Front-Ends & Hybrid AST+Prominence ({len(user_items)} user items) ===")
    snr_audit = compute_snr_audit(manifest)

    # 1. Populate/load caches intelligently (reusing existing raw/hp500/wiener/whiten assets)
    wave_caches: dict[str, dict[str, np.ndarray]] = {fe: {} for fe in FRONTEND_NAMES}
    yam_caches = {}
    for fe in FRONTEND_NAMES:
        yam_caches[fe] = _ensure_user_encoder_cache(fe, "yamnet", user_items, wave_caches[fe])

    pcen_caches = {}
    for fe in ("raw", "hp200", "hp500"):
        pcen_caches[fe] = _ensure_user_encoder_cache(fe, "pcen_int16", user_items, wave_caches[fe])

    prom_caches = {}
    for fe in ("raw", "hp200", "hp500"):
        prom_caches[fe] = _ensure_user_encoder_cache(fe, "prom_128m", user_items, wave_caches[fe])

    # Load existing raw AST + raw MERT, finish last 2 BGs for hp500 AST, and screen prom_wave AST
    ast_raw = _ensure_user_encoder_cache("raw", "ast", user_items, wave_caches["raw"], screen_s2_only_180s=False)
    mert_raw = {k: _cache_npz(_fe_cache_dir("raw", "mert") / f"{k}.npz", lambda: {}) for k, _, _, _ in user_items}
    ast_hp500 = _ensure_user_encoder_cache("hp500", "ast", user_items, wave_caches["hp500"], screen_s2_only_180s=False)

    # Fast AST screen on prom_wave (only full extract if it beats raw and hp500)
    folds_screen = _build_b1_b2_b3_folds(manifest, {f"{s2_bg_id}_cal60": 60.0, f"{s2_bg_id}_eval": 120.0}, s2_screen_dur_s=180.0)
    ast_promw_scr = _ensure_user_encoder_cache("prom_wave", "ast", user_items, wave_caches["prom_wave"], screen_s2_only_180s=True)
    scr_cache_pw = {"ast": ast_promw_scr}
    r_scr_pw_h = eval_fold_ks("ast_frame_centered", folds_screen["b1_hand_k3_s1cal"], scr_cache_pw, ks=(3.5, 4.5))["k3.5"]["pr_auc"]
    r_scr_pw_p = eval_fold_ks("ast_frame_centered", folds_screen["b1_pocket_k3_s1cal"], scr_cache_pw, ks=(3.5, 4.5))["k3.5"]["pr_auc"]

    raw_ast_cache = {"ast": ast_raw, "mert": mert_raw, "prom_128m": prom_caches["raw"], "pcen_int16": pcen_caches["raw"], "yamnet": yam_caches["raw"]}
    hp500_ast_cache = {"ast": ast_hp500, "prom_128m": prom_caches["hp500"], "pcen_int16": pcen_caches["hp500"], "yamnet": yam_caches["hp500"]}
    r_raw_h = eval_fold_ks("ast_frame_centered", folds_full["b1_hand_k3_s1cal"], raw_ast_cache, ks=(3.5,))["k3.5"]["pr_auc"]
    r_raw_p = eval_fold_ks("ast_frame_centered", folds_full["b1_pocket_k3_s1cal"], raw_ast_cache, ks=(3.5,))["k3.5"]["pr_auc"]
    r_hp5_h = eval_fold_ks("ast_frame_centered", folds_full["b1_hand_k3_s1cal"], hp500_ast_cache, ks=(3.5,))["k3.5"]["pr_auc"]
    r_hp5_p = eval_fold_ks("ast_frame_centered", folds_full["b1_pocket_k3_s1cal"], hp500_ast_cache, ks=(3.5,))["k3.5"]["pr_auc"]

    pw_mean = 0.5 * (r_scr_pw_h + r_scr_pw_p)
    best_existing = max(0.5 * (r_raw_h + r_raw_p), 0.5 * (r_hp5_h + r_hp5_p))
    print(f"  [AST Screen] raw=({r_raw_h:.3f}, {r_raw_p:.3f}) | hp500=({r_hp5_h:.3f}, {r_hp5_p:.3f}) | prom_wave_screen=({r_scr_pw_h:.3f}, {r_scr_pw_p:.3f})")

    prom_wave_full_cache = None
    if pw_mean > best_existing + 0.02:
        ast_pw_full = _ensure_user_encoder_cache("prom_wave", "ast", user_items, wave_caches["prom_wave"], screen_s2_only_180s=False)
        prom_wave_full_cache = {"ast": ast_pw_full, "yamnet": yam_caches["prom_wave"]}

    # 2. Full Exp 8A Detector Matrix on User's Door
    print("\n--- Exp 8A: Full Detector Evaluation (k=3.5 & k=4.5) ---")
    S1_PROTOCOLS = (
        "b1_hand_k1_s1cal",
        "b1_hand_k3_s1cal",
        "b1_pocket_k1_s1cal",
        "b1_pocket_k3_s1cal",
        "b1_pocket_raw_k3_s1cal",
        "b2_diverse3_pocket",
        "b3_s1_lock_k1",
        "b3_s1_unlock_k1",
        "b3_s2_beep_k1",
        "b3_s1_mech_door_k1",
    )
    S2_CAL_PROTOCOLS = ("b1_hand_k3_s2cal", "b1_pocket_k3_s2cal")

    configs: list[tuple[str, str, dict, dict | None]] = [
        # YAMNet waveform front-ends
        *[
            (f"yamnet_subseq_centered_{fe}", "yamnet_subseq_centered", {"yamnet": yam_caches[fe]}, None)
            for fe in FRONTEND_NAMES
        ],
        # PCEN int16-scaled causal AGC
        *[
            (f"pcen_int16_centered_{fe}", "pcen_int16_centered", {"pcen_int16": pcen_caches[fe]}, None)
            for fe in ("raw", "hp200", "hp500")
        ],
        # High-res 128-mel causal spectral prominence (whole ZNCC & coherent chunk-matched)
        ("prom_128m_zncc_raw", "prom_128m_zncc", raw_ast_cache, raw_ast_cache),
        ("prom_128m_zncc_hp200", "prom_128m_zncc", {"prom_128m": prom_caches["hp200"]}, {"prom_128m": prom_caches["hp200"]}),
        ("prom_128m_coherent_raw", "prom_128m_coherent", raw_ast_cache, raw_ast_cache),
        ("prom_128m_coherent_hp200", "prom_128m_coherent", {"prom_128m": prom_caches["hp200"]}, {"prom_128m": prom_caches["hp200"]}),
        # Neural frozen encoders
        ("ast_frame_centered_raw", "ast_frame_centered", raw_ast_cache, None),
        ("ast_frame_centered_hp500", "ast_frame_centered", hp500_ast_cache, None),
        ("mert_frame_centered_raw", "mert_frame_centered", raw_ast_cache, None),
        # Unified NPU Dual-Path Hybrids (AST + Causal Prominence: naive vs adaptive coherent)
        ("npu_hybrid_ast_prom_avg_raw", "npu_hybrid_ast_prom_avg", raw_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_prom_max_raw", "npu_hybrid_ast_prom_max", raw_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_mert_prom_max_raw", "npu_hybrid_ast_mert_prom_max", raw_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_hp500_prom_avg", "npu_hybrid_ast_prom_avg", hp500_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_hp500_prom_max", "npu_hybrid_ast_prom_max", hp500_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_prom_adaptive_raw", "npu_hybrid_ast_prom_adaptive", raw_ast_cache, raw_ast_cache),
        ("npu_hybrid_ast_prom_boost_raw", "npu_hybrid_ast_prom_boost", raw_ast_cache, raw_ast_cache),
    ]
    if prom_wave_full_cache is not None:
        configs.append(("ast_frame_centered_prom_wave", "ast_frame_centered", prom_wave_full_cache, None))

    exp8a = {}
    for label, method, n_cache, p_cache in configs:
        split_n, _ = _make_s2_split_cache(n_cache, s2_bg_id, 60.0, s2_total_dur)
        split_p, _ = _make_s2_split_cache(p_cache, s2_bg_id, 60.0, s2_total_dur) if p_cache is not None else (None, None)
        res_m = {}
        for fk in S1_PROTOCOLS:
            res_m[fk] = eval_fold_ks(method, folds_full[fk], n_cache, prom_cache=p_cache, ks=(3.5, 4.5))
        for fk in S2_CAL_PROTOCOLS:
            res_m[fk] = eval_fold_ks(method, folds_full[fk], split_n, prom_cache=split_p, ks=(3.5, 4.5))
        res_m["pocket_handling_fp_check"] = _check_pocket_handling_fps(
            method,
            folds_full["_s1_lock"],
            folds_full["_s2_pocket"],
            folds_full["_s1_bg_ids"],
            folds_full["_s2_bg_ids"],
            n_cache,
            p_cache if p_cache is not None else n_cache,
            ks=(3.5, 4.5),
        )
        exp8a[label] = res_m
        h = res_m["b1_hand_k3_s1cal"]["k3.5"]
        p = res_m["b1_pocket_k3_s1cal"]["k3.5"]
        d3 = res_m["b2_diverse3_pocket"]["k3.5"]
        md = res_m["b3_s1_mech_door_k1"]["k3.5"]
        print(
            f"  {label:33s} | H_PR={h['pr_auc']:.3f} R={h['recall']:.2f} FA={h['bg_fa_per_h']:4.1f} | "
            f"P_PR={p['pr_auc']:.3f} R={p['recall']:.2f} | D3={d3['pr_auc']:.3f} R={d3['recall']:.2f} | Mech={md['pr_auc']:.3f}"
        )

    # 3. Exp 8B: Public ESC-50 (240 clips = 20.0 min)
    exp8b = _run_esc50_exp8b(raw_ast_cache, manifest)

    results = {
        "experiment": "Exp 8: Causal Door-Agnostic Front-Ends & Hybrid NPU (AST + Prominence)",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "snr_audit": snr_audit,
        "ast_prom_wave_screen": {"raw": [r_raw_h, r_raw_p], "hp500": [r_hp5_h, r_hp5_p], "prom_wave_screen": [r_scr_pw_h, r_scr_pw_p]},
        "exp8a_user_door": exp8a,
        "exp8b_esc50": exp8b,
    }
    (OUT_DIR / "frontend_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_fig7(results, OUT_DIR / "fig7_frontend_ablation.png")
    print(f"\nSaved frontend_results.json and fig7_frontend_ablation.png in {time.perf_counter() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
