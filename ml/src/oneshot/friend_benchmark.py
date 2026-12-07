"""Experiment 9: Official Package Pixel 7a Door 1 Benchmark & Cross-Door Stress Test.

Uses ml/dataset/exports/heardelock_dataset_package_20261207/:
  - Applies official annotation sidecars in README order (auto -> subtypes -> reviewed -> quality)
    and excludes all 11 files in exclusions_20261206_235403.json -> 131 clean clips (39 locks
    with exact melody_start_s..melody_end_s spans).
  - Audits Pixel 7a ~52 ms leading digital zeros & OnsetGate behavior, and compares physical
    pocket attenuation against User's iPhone 15 Pro (Door 2).
  - Exp 9A: Evaluates HearDeLock's official final_combined_E0 CNN + K=1/3/5 CNN from scratch
    vs Frozen One-Shot & Hybrid (AST + Causal 128-mel Prominence) models across Day-1 pocket,
    Day-1 night, unseen Day-2 daytime pocket (11-18s), and Diverse 3-Shot, plus a reviewed-span
    vs zero-annotation auto-crop ablation.
  - Exp 9B: Bidirectional cross-door discrimination (Door 2 iPhone <-> Door 1 Pixel <-> 240 ESC-50).

Outputs:
  - reports/oneshot/friend_door_a_results.json
  - reports/oneshot/fig8_friend_door_a_benchmark.png
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import chi2

from src.oneshot.audio_utils import count_leading_zeros, load_wav, trim_clip
from src.oneshot.encoders import _get_ast, extract_yamnet_stream
from src.oneshot.frontend import (
    apply_hp200,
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
    summarize_binary_scores,
)
from src.oneshot.public_benchmark import download_esc50_subset
from src.oneshot.run_experiments import _slice_stream
from src.preprocessing.features import SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from src.preprocessing.onset import detect_onsets

torch.set_num_threads(8)

PKG_ROOT = Path("dataset/exports/heardelock_dataset_package_20261207")
FRIEND_ROOT = PKG_ROOT / "audio" / "pixel_door1"
ANNOT_DIR = PKG_ROOT / "annotations"
E0_DIR = PKG_ROOT / "models" / "final_combined_E0"
OUT_DIR = Path("reports/oneshot")
CACHE_DIR = OUT_DIR / "cache" / "pkg_pixel_door1"

_WAV_MEMO: dict[str, np.ndarray] = {}


def _load_friend_16k(rel_path: str) -> np.ndarray:
    p = str(FRIEND_ROOT / rel_path)
    if p not in _WAV_MEMO:
        _WAV_MEMO[p] = load_wav(p, target_sr=SAMPLE_RATE)[0].astype(np.float32)
    return _WAV_MEMO[p]


def load_clean_pixel_door1() -> tuple[list[dict], list[dict], dict[str, str]]:
    """Load pixel_door1 metadata, merge sidecars in official order, and apply exclusions."""
    rows = json.loads((FRIEND_ROOT / "metadata.json").read_text(encoding="utf-8"))
    excl = json.loads((ANNOT_DIR / "exclusions_20261206_235403.json").read_text(encoding="utf-8"))
    sidecars = (
        "annotations_auto_20261206_200728.json",
        "annotations_subtypes_20261206_200728.json",
        "annotations_reviewed_20261207.json",
        "annotations_quality_20261206_235403.json",
    )
    for sc_name in sidecars:
        sc = json.loads((ANNOT_DIR / sc_name).read_text(encoding="utf-8"))
        for r in rows:
            fn = r["filename"]
            if fn in sc:
                for k, v in sc[fn].items():
                    r[k] = v
    clean = [r for r in rows if r["filename"] not in excl]
    return rows, clean, excl


def _unsup_active_span(x16: np.ndarray, sr: int = SAMPLE_RATE, span_s: float = 0.45) -> tuple[float, float]:
    """Zero-annotation active peak span using >200 Hz RMS peak (zero door priors)."""
    y = apply_hp200(x16, sr=sr)
    win = int(0.10 * sr)
    hop = int(0.02 * sr)
    if len(y) <= win:
        return (0.0, len(y) / float(sr))
    rms = np.array([float(np.mean(y[i : i + win] ** 2)) for i in range(0, len(y) - win + 1, hop)], dtype=np.float32)
    t_pk = int(np.argmax(rms)) * 0.02 + 0.05
    t0 = max(0.0, t_pk - 0.375 * span_s)
    t1 = min(len(y) / float(sr), t0 + span_s)
    return (round(t0, 3), round(t1, 3))


def _band_spectrum_db(segs: list[np.ndarray], sr: int = SAMPLE_RATE) -> dict[str, float]:
    bands = [(100, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6500)]
    per_clip = []
    for seg in segs:
        if len(seg) < 64:
            continue
        X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2 / max(1, len(seg))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        per_clip.append([float(10.0 * np.log10(np.mean(X[(freqs >= a) & (freqs < b)]) + 1e-14)) for a, b in bands])
    mean_v = np.mean(per_clip, axis=0)
    return {f"{a}-{b}": round(float(v), 2) for (a, b), v in zip(bands, mean_v)}


# ---------------------------------------------------------------------------
# 1. Data & Acoustic Audit (Pixel 7a Door 1 vs iPhone 15 Pro Door 2)
# ---------------------------------------------------------------------------

def audit_friend_dataset(all_clips: list[dict], clean: list[dict], excl: dict[str, str], user_manifest: dict) -> dict:
    excluded = [c for c in all_clips if c["filename"] in excl]
    z_ms_list, raw_onsets, trim_onsets = [], [], []
    clean_raw_s, clean_act_s = 0.0, 0.0
    excl_raw_s, excl_act_s = 0.0, 0.0

    for c in all_clips:
        x = _load_friend_16k(c["filename"])
        z0 = count_leading_zeros(x)
        n_b = len(x) // 1600
        b_rms = np.sqrt(np.mean(x[: n_b * 1600].reshape(n_b, 1600) ** 2, axis=1)) if n_b else np.array([0.0])
        act_s = float(np.sum(b_rms > 1e-5)) * 0.1
        if c["filename"] in excl:
            excl_raw_s += len(x) / 16_000.0
            excl_act_s += act_s
        else:
            clean_raw_s += len(x) / 16_000.0
            clean_act_s += act_s
            z_ms_list.append(1000.0 * z0 / 16_000.0)
            if c["duration_s"] <= 3.1:
                raw_onsets.append(len(detect_onsets(log_mel(x))))
                xt = x[z0:]
                trim_onsets.append(len(detect_onsets(log_mel(xt))) if len(xt) >= 800 else 0)

    def _melody_segs(sub_clips):
        segs = []
        for c in sub_clips:
            x = _load_friend_16k(c["filename"])
            i0 = max(0, int(round(c["melody_start_s"] * SAMPLE_RATE)))
            i1 = min(len(x), int(round(c["melody_end_s"] * SAMPLE_RATE)))
            segs.append(x[i0:i1])
        return segs

    px_hand = _band_spectrum_db(_melody_segs([c for c in clean if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_hand"]))
    px_pkt = _band_spectrum_db(_melody_segs([c for c in clean if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_pocket"]))
    px_atten = {k: round(px_pkt[k] - px_hand[k], 2) for k in px_hand}

    ip_hand_segs, ip_pkt_segs = [], []
    for c in [x for x in user_manifest["clips"] if x["category"] == "s2_in_hand"]:
        xw = load_wav(c["path"], target_sr=16_000)[0]
        sp = c["spans"]["lock_melody"]
        ip_hand_segs.append(xw[int(sp[0] * 16_000) : int(sp[1] * 16_000)])
    for c in [x for x in user_manifest["clips"] if x["category"] == "s2_in_pocket"]:
        xw = trim_clip(load_wav(c["path"], target_sr=16_000)[0], 16_000, c["trim_s"][0], c["trim_s"][1])
        sp = c["trimmed_spans"]["lock_melody"]
        ip_pkt_segs.append(xw[int(sp[0] * 16_000) : int(sp[1] * 16_000)])
    ip_hand = _band_spectrum_db(ip_hand_segs)
    ip_pkt = _band_spectrum_db(ip_pkt_segs)
    ip_atten = {k: round(ip_pkt[k] - ip_hand[k], 2) for k in ip_hand}

    return {
        "total_clips": len(all_clips),
        "device": sorted({c.get("device", "unknown") for c in all_clips}),
        "door_id": sorted({c.get("door_id", "unknown") for c in all_clips}),
        "excluded_official": {
            "num_clips": len(excluded),
            "counts_by_label": dict(Counter(c["label"] for c in excluded)),
            "raw_s": round(excl_raw_s, 1),
            "active_s": round(excl_act_s, 1),
            "note": "10 Android screen-off silenced recordings (20261206-2205_door_A_pocket) + 1 lock clip without melody (eb8fd48e)",
        },
        "clean_dataset": {
            "num_clips": len(clean),
            "raw_min": round(clean_raw_s / 60.0, 2),
            "active_min": round(clean_act_s / 60.0, 2),
            "counts_by_label": dict(Counter(c["label"] for c in clean)),
            "locks_with_reviewed_or_auto_span": sum(1 for c in clean if c["label"] == "lock" and c.get("melody_start_s") is not None),
            "door_close_with_cutoff_lock_note": sum(1 for c in clean if c["label"] == "door_close" and c.get("ambiguous_regions") and any("lock note" in str(r[2]) for r in c["ambiguous_regions"])),
        },
        "leading_zeros_ms": {"min": round(min(z_ms_list), 1), "mean": round(float(np.mean(z_ms_list)), 1), "max": round(max(z_ms_list), 1)},
        "onset_gate_audit_3s_clips": {
            "n_clips": len(raw_onsets),
            "mean_onsets_raw": round(float(np.mean(raw_onsets)), 2),
            "mean_onsets_zero_trimmed": round(float(np.mean(trim_onsets)), 2),
        },
        "pocket_attenuation_db": {
            "pixel7a_hand_db": px_hand,
            "pixel7a_pocket_db": px_pkt,
            "pixel7a_diff_db": px_atten,
            "iphone15pro_hand_db": ip_hand,
            "iphone15pro_pocket_db": ip_pkt,
            "iphone15pro_diff_db": ip_atten,
        },
    }


# ---------------------------------------------------------------------------
# 2. Feature Extraction & Caching (Reuses old friend_door_a cache if present!)
# ---------------------------------------------------------------------------

def _extract_ast_batched(x16: np.ndarray, sr: int = SAMPLE_RATE, batch_size: int = 8) -> dict[str, np.ndarray]:
    fe, model = _get_ast()
    chunk_len = int(10.0 * sr)
    stride_len = int(8.0 * sr)
    total_len = len(x16)
    if total_len <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, total_len - chunk_len + 1, stride_len))
        if starts[-1] + chunk_len < total_len:
            starts.append(total_len - chunk_len)

    chunk_waves = []
    for st in starts:
        seg = x16[st : st + chunk_len]
        if len(seg) < chunk_len:
            seg = np.pad(seg, (0, chunk_len - len(seg)))
        chunk_waves.append(seg.astype(np.float32))

    all_patches = []
    with torch.inference_mode():
        for b0 in range(0, len(chunk_waves), batch_size):
            batch = chunk_waves[b0 : b0 + batch_size]
            inp = fe(batch, sampling_rate=sr, return_tensors="pt")
            out = model(**inp)
            patches = out.last_hidden_state[:, 2:, :].view(len(batch), 12, 101, 768).mean(dim=1)
            all_patches.append(patches.cpu().numpy().astype(np.float32))
    patch_chunks = np.concatenate(all_patches, axis=0)

    dur_s = total_len / float(sr)
    if len(starts) == 1:
        ts = np.arange(101, dtype=np.float32) * 0.10 + 0.08
        valid = ts <= dur_s + 0.08
        return {"emb": patch_chunks[0][valid].astype(np.float32), "t": ts[valid].astype(np.float32)}

    out_embs, out_ts = [], []
    last_t = -1.0
    for idx, st in enumerate(starts):
        st_s = st / float(sr)
        ts = st_s + np.arange(101, dtype=np.float32) * 0.10 + 0.08
        lo = 0.0 if idx == 0 else (st_s + 1.0)
        hi = dur_s + 0.08 if idx == len(starts) - 1 else (starts[idx + 1] / float(sr) + 1.0)
        m = (ts >= max(lo, last_t + 0.05)) & (ts < hi)
        if np.any(m):
            out_embs.append(patch_chunks[idx][m])
            out_ts.append(ts[m])
            last_t = float(ts[m][-1])
    return {"emb": np.concatenate(out_embs, axis=0).astype(np.float32), "t": np.concatenate(out_ts, axis=0).astype(np.float32)}


def cache_friend_features(clean_clips: list[dict]) -> dict[str, dict]:
    for sub in ("auto_spans", "prom_128m", "pcen_int16", "yamnet", "ast"):
        (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_fast = 0
    for c in clean_clips:
        cid = c["id"]
        sp_p = CACHE_DIR / "auto_spans" / f"{cid}.npz"
        pr_p = CACHE_DIR / "prom_128m" / f"{cid}.npz"
        pc_p = CACHE_DIR / "pcen_int16" / f"{cid}.npz"
        ya_p = CACHE_DIR / "yamnet" / f"{cid}.npz"
        if not (sp_p.exists() and pr_p.exists() and pc_p.exists() and ya_p.exists()):
            n_fast += 1
            x16 = _load_friend_16k(c["filename"])
            if not sp_p.exists():
                np.savez_compressed(sp_p, span=np.array(_unsup_active_span(x16), dtype=np.float32))
            if not pr_p.exists():
                np.savez_compressed(pr_p, **extract_prominence_stream(x16, sr=SAMPLE_RATE))
            if not pc_p.exists():
                np.savez_compressed(pc_p, **extract_pcen_stream(x16, sr=SAMPLE_RATE))
            if not ya_p.exists():
                np.savez_compressed(ya_p, **extract_yamnet_stream(x16, sr=SAMPLE_RATE))
    if n_fast > 0:
        print(f"  [pkg door1 cache] DSP + YAMNet for {n_fast} clips in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    n_ast = 0
    for idx, c in enumerate(clean_clips):
        cid = c["id"]
        ast_p = CACHE_DIR / "ast" / f"{cid}.npz"
        if not ast_p.exists():
            n_ast += 1
            x16 = _load_friend_16k(c["filename"])
            np.savez_compressed(ast_p, **_extract_ast_batched(x16, sr=SAMPLE_RATE, batch_size=8))
            if n_ast % 25 == 0:
                print(f"    [pkg door1 AST] {n_ast} extracted ({idx + 1}/{len(clean_clips)}) in {time.perf_counter() - t1:.1f}s")
    if n_ast > 0:
        print(f"  [pkg door1 cache] AST finished {n_ast} clips in {time.perf_counter() - t1:.1f}s")

    cache: dict[str, dict] = {k: {} for k in ("spans", "auto_spans", "prom_128m", "pcen_int16", "yamnet", "ast")}
    for c in clean_clips:
        cid = c["id"]
        # Official reviewed/auto melody span when present, else fallback to auto_spans
        for k in ("auto_spans", "prom_128m", "pcen_int16", "yamnet", "ast"):
            with np.load(CACHE_DIR / k / f"{cid}.npz", allow_pickle=False) as z:
                cache[k][cid] = tuple(z["span"].tolist()) if k == "auto_spans" else {f: z[f] for f in z.files}
        if c.get("melody_start_s") is not None and c.get("melody_end_s") is not None:
            cache["spans"][cid] = (float(c["melody_start_s"]), float(c["melody_end_s"]))
        else:
            cache["spans"][cid] = cache["auto_spans"][cid]
    return cache


# ---------------------------------------------------------------------------
# 3. Exp 9A Evaluation Helpers (One-Shot, Hybrid, 98k CNN, & Official E0)
# ---------------------------------------------------------------------------

def _mad_threshold(scores: np.ndarray, k_mad: float = 5.5) -> float:
    med = float(np.median(scores))
    mad = 1.4826 * float(np.median(np.abs(scores - med)))
    return float(med + k_mad * max(1e-4, mad))


def _summarize_with_thresholds(
    pos_scores: list[float],
    hneg_scores: list[float],
    bg_peak_scores: list[float],
    bg_streams_s: list[np.ndarray],
    bg_streams_t: list[np.ndarray],
    eval_bg_min: float,
    fold_counts: list[tuple[int, int, int]],
    ths_by_op: dict[str, list[float]],
) -> dict[str, dict]:
    out = {}
    for op_name, ths in ths_by_op.items():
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
        summ = summarize_binary_scores(
            pos_scores, hneg_scores, bg_peak_scores, bg_streams_s, bg_streams_t, eval_bg_min, float(np.mean(ths))
        )
        upper_95 = 0.5 * float(chi2.ppf(0.95, 2 * (exact_bg_fas + 1)))
        summ["pos_hits"] = int(exact_pos_hits)
        summ["recall"] = round(exact_pos_hits / max(1, len(pos_scores)), 4)
        summ["hard_neg_fps"] = int(exact_hneg_fps)
        summ["hard_neg_fp_rate"] = round(exact_hneg_fps / max(1, len(hneg_scores)), 4)
        summ["bg_fa_count"] = int(exact_bg_fas)
        summ["bg_fa_per_h"] = round(exact_bg_fas / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
        summ["bg_fa_per_h_95_upper"] = round(upper_95 / (eval_bg_min / 60.0), 2) if eval_bg_min > 0 else None
        summ["eval_bg_min"] = round(float(eval_bg_min), 2)
        out[op_name] = summ
    return out


def _score_friend_method(
    method: str,
    ref_ids: list[str],
    eval_ids: list[str],
    hneg_ids: list[str],
    cal_bg_ids: list[str],
    eval_bg_ids: list[str],
    cache: dict,
    span_key: str = "spans",
    enroll_mode: str = "mean",
) -> dict:
    ref_specs = [(cid, cache[span_key][cid]) for cid in ref_ids]
    all_clip_ids = eval_ids + hneg_ids
    all_bg_ids = list(dict.fromkeys(cal_bg_ids + eval_bg_ids))

    def _raw_branch(m_name: str):
        if m_name in ("prom_128m_zncc", "prom_128m_coherent"):
            scorer = score_coherent_prominence_stream if m_name == "prom_128m_coherent" else score_patch_cosine_stream
            mu, sd = fit_standardizer([cache["prom_128m"][bid]["prom"] for bid in cal_bg_ids], min_std=0.05)
            def _s(X): return ((X - mu) / sd).astype(np.float32)
            rseqs = [_s(_slice_stream(cache["prom_128m"][cid]["prom"], cache["prom_128m"][cid]["t"], sp, 3)) for cid, sp in ref_specs]
            tpl = enroll_patch_templates(rseqs, mode=enroll_mode)
            clips_sc = {cid: float(np.max(scorer(_s(cache["prom_128m"][cid]["prom"]), tpl))) for cid in all_clip_ids}
            bgs_sc = {bid: (cache["prom_128m"][bid]["t"], scorer(_s(cache["prom_128m"][bid]["prom"]), tpl)) for bid in all_bg_ids}
            return clips_sc, bgs_sc

        if m_name == "pcen_int16_centered":
            bm = np.concatenate([cache["pcen_int16"][bid]["pcen"] for bid in cal_bg_ids], axis=0).mean(0).astype(np.float32)
            rseqs = [_slice_stream(cache["pcen_int16"][cid]["pcen"], cache["pcen_int16"][cid]["t"], sp, 3) for cid, sp in ref_specs]
            tpl = enroll_sequences(rseqs, mode=enroll_mode, bg_mean=bm)
            clips_sc = {cid: float(np.max(score_sequence_stream(cache["pcen_int16"][cid]["pcen"], tpl, "cosine_slide", bg_mean=bm))) for cid in all_clip_ids}
            bgs_sc = {bid: (cache["pcen_int16"][bid]["t"], score_sequence_stream(cache["pcen_int16"][bid]["pcen"], tpl, "cosine_slide", bg_mean=bm)) for bid in all_bg_ids}
            return clips_sc, bgs_sc

        enc = "yamnet" if "yamnet" in m_name else "ast"
        min_f = 2 if enc == "yamnet" else 3
        bm = np.concatenate([cache[enc][bid]["emb"] for bid in cal_bg_ids], axis=0).mean(0).astype(np.float32)
        rseqs = [_slice_stream(cache[enc][cid]["emb"], cache[enc][cid]["t"], sp, min_f) for cid, sp in ref_specs]
        tpl = enroll_sequences(rseqs, mode=enroll_mode, bg_mean=bm)
        clips_sc = {cid: float(np.max(score_sequence_stream(cache[enc][cid]["emb"], tpl, "cosine_slide", bg_mean=bm))) for cid in all_clip_ids}
        bgs_sc = {bid: (cache[enc][bid]["t"], score_sequence_stream(cache[enc][bid]["emb"], tpl, "cosine_slide", bg_mean=bm)) for bid in all_bg_ids}
        return clips_sc, bgs_sc

    def _raw_curves(m_name: str, id_list: list[str]):
        if m_name in ("prom_128m_zncc", "prom_128m_coherent"):
            scorer = score_coherent_prominence_stream if m_name == "prom_128m_coherent" else score_patch_cosine_stream
            mu, sd = fit_standardizer([cache["prom_128m"][bid]["prom"] for bid in cal_bg_ids], min_std=0.05)
            rseqs = [((_slice_stream(cache["prom_128m"][cid]["prom"], cache["prom_128m"][cid]["t"], sp, 3) - mu) / sd).astype(np.float32) for cid, sp in ref_specs]
            w_t = enrollment_tonality_weight(rseqs)
            tpl = enroll_patch_templates(rseqs, mode=enroll_mode)
            curves = {iid: (cache["prom_128m"][iid]["t"], scorer(((cache["prom_128m"][iid]["prom"] - mu) / sd).astype(np.float32), tpl)) for iid in id_list}
            return curves, w_t
        bm = np.concatenate([cache["ast"][bid]["emb"] for bid in cal_bg_ids], axis=0).mean(0).astype(np.float32)
        rseqs = [_slice_stream(cache["ast"][cid]["emb"], cache["ast"][cid]["t"], sp, 3) for cid, sp in ref_specs]
        tpl = enroll_sequences(rseqs, mode=enroll_mode, bg_mean=bm)
        curves = {iid: (cache["ast"][iid]["t"], score_sequence_stream(cache["ast"][iid]["emb"], tpl, "cosine_slide", bg_mean=bm)) for iid in id_list}
        return curves, 1.0

    if not method.startswith("npu_hybrid_"):
        clips_sc, bgs_sc = _raw_branch(method)
    else:
        all_ids = all_clip_ids + all_bg_ids
        is_adapt = method in ("npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost")
        c_ast, _ = _raw_curves("ast_frame_centered", all_ids)
        c_prm, w_tonal = _raw_curves("prom_128m_coherent" if is_adapt else "prom_128m_zncc", all_ids)
        cal_a = np.concatenate([c_ast[bid][1] for bid in cal_bg_ids])
        cal_p = np.concatenate([c_prm[bid][1] for bid in cal_bg_ids])
        mu1, sd1 = float(cal_a.mean()), max(1e-4, float(cal_a.std()))
        mu2, sd2 = float(cal_p.mean()), max(1e-4, float(cal_p.std()))
        use_max = method.endswith("_max")

        def _fuse(iid: str):
            t1, s1 = c_ast[iid]; t2, s2 = c_prm[iid]
            z1 = (np.interp(t2, t1, s1) - mu1) / sd1
            z2 = (s2 - mu2) / sd2
            if method == "npu_hybrid_ast_prom_adaptive":
                zf = np.maximum(z1, w_tonal * z2)
            elif method == "npu_hybrid_ast_prom_boost":
                zf = z1 + 0.90 * w_tonal * np.maximum(0.0, z2 - 2.5)
            else:
                zf = np.maximum(z1, z2) if use_max else 0.5 * (z1 + z2)
            return t2, zf.astype(np.float32)

        clips_sc = {cid: float(np.max(_fuse(cid)[1])) for cid in all_clip_ids}
        bgs_sc = {bid: _fuse(bid) for bid in all_bg_ids}

    return {
        "pos": [clips_sc[cid] for cid in eval_ids],
        "hneg": [clips_sc[cid] for cid in hneg_ids],
        "cal_bgs": [bgs_sc[bid] for bid in cal_bg_ids],
        "eval_bgs": [(bid, *bgs_sc[bid]) for bid in eval_bg_ids],
    }


def eval_friend_protocol(
    method: str,
    folds: list[dict],
    cache: dict,
    dur_map: dict[str, float],
    span_key: str = "spans",
) -> dict[str, dict]:
    pos_s, hn_s, bg_p, bgs_s, bgs_t = [], [], [], [], []
    eval_bg_min = 0.0
    ths_by_op = {"k3.5": [], "k4.5": [], "mad5.5": []}
    fold_counts = []

    for f in folds:
        r = _score_friend_method(
            method, f["refs"], f["eval_pos"], f["eval_hneg"], f["cal_bg_ids"], f["eval_bg_ids"], cache, span_key=span_key
        )
        cal_cat = np.concatenate([c for _, c in r["cal_bgs"]], axis=0)
        ths_by_op["k3.5"].append(calibrate_threshold(cal_cat, k=3.5))
        ths_by_op["k4.5"].append(calibrate_threshold(cal_cat, k=4.5))
        ths_by_op["mad5.5"].append(_mad_threshold(cal_cat, k_mad=5.5))
        fold_counts.append((len(f["eval_pos"]), len(f["eval_hneg"]), len(f["eval_bg_ids"])))
        pos_s.extend(r["pos"]); hn_s.extend(r["hneg"])
        for bid, ts, sc in r["eval_bgs"]:
            bgs_t.append(ts); bgs_s.append(sc)
            eval_bg_min += dur_map[bid] / 60.0
            pks = detect_events(ts, sc, float(np.min(sc)), refractory_s=1.5)
            bg_p.extend([s for _, s in pks] if pks else [float(np.max(sc))])

    return _summarize_with_thresholds(pos_s, hn_s, bg_p, bgs_s, bgs_t, eval_bg_min, fold_counts, ths_by_op)


def run_friend_cnn_fewshot(
    ref_clips: list[dict],
    cal_bg_clips: list[dict],
    eval_pos_clips: list[dict],
    eval_hneg_clips: list[dict],
    eval_bg_clips: list[dict],
    spans: dict[str, tuple[float, float]],
    seed: int = 42,
) -> dict:
    import tensorflow as tf
    from src.training.model import build_model
    from src.training.prepare import augment, crop

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    bg_waves = [_load_friend_16k(b["filename"]) for b in cal_bg_clips]
    X, y = [], []
    for c in ref_clips:
        x16 = _load_friend_16k(c["filename"])
        s0, s1 = spans[c["id"]]
        start = int(round((0.5 * (s0 + s1) - 0.5) * SAMPLE_RATE))
        X.append(log_mel(crop(x16, start))[..., None]); y.append(1)
        for _ in range(24):
            jitter_s = start + int(rng.integers(-1600, 1601))
            X.append(log_mel(augment(crop(x16, jitter_s), rng, bg_waves))[..., None]); y.append(1)

    for _ in range(len(X) * 2):
        bg = bg_waves[int(rng.integers(len(bg_waves)))]
        off = int(rng.integers(0, max(1, len(bg) - WINDOW_SAMPLES)))
        X.append(log_mel(crop(bg, off))[..., None]); y.append(0)

    X_arr = np.stack(X, axis=0).astype(np.float32)
    y_arr = np.array(y, dtype=np.int32)
    model = build_model(float(X_arr.mean()), max(1e-4, float(X_arr.var())), n_classes=2)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    model.fit(X_arr, y_arr, epochs=25, batch_size=32, verbose=0)

    def _score_clip(c: dict, hop_s: float = 0.25):
        x16 = _load_friend_16k(c["filename"])
        hop = int(hop_s * SAMPLE_RATE)
        starts = list(range(0, max(1, len(x16) - WINDOW_SAMPLES + 1), hop))
        wins = np.stack([log_mel(crop(x16, s))[..., None] for s in starts], axis=0).astype(np.float32)
        probs = model.predict(wins, batch_size=128, verbose=0)[:, 1]
        ts = np.array([(s + WINDOW_SAMPLES // 2) / float(SAMPLE_RATE) for s in starts], dtype=np.float32)
        return ts, probs.astype(np.float32)

    pos_scores = [float(np.max(_score_clip(c)[1])) for c in eval_pos_clips]
    hneg_scores = [float(np.max(_score_clip(c)[1])) for c in eval_hneg_clips]
    bg_t, bg_s, bg_peaks = [], [], []
    bg_min = 0.0; bg_fas = 0
    for b in eval_bg_clips:
        ts, sc = _score_clip(b, hop_s=0.50)
        bg_t.append(ts); bg_s.append(sc); bg_min += b["duration_s"] / 60.0
        bg_fas += len(detect_events(ts, sc, 0.6, refractory_s=1.5))
        pks = detect_events(ts, sc, 0.0, refractory_s=1.5)
        bg_peaks.extend([p[1] for p in pks] if pks else [float(np.max(sc))])
    tf.keras.backend.clear_session()
    summ = summarize_binary_scores(pos_scores, hneg_scores, bg_peaks, bg_s, bg_t, bg_min, threshold=0.6)
    upper_95 = 0.5 * float(chi2.ppf(0.95, 2 * (bg_fas + 1)))
    summ["bg_fa_per_h_95_upper"] = round(upper_95 / (bg_min / 60.0), 2) if bg_min > 0 else None
    return summ


def eval_official_e0(
    eval_pos_clips: list[dict],
    eval_hneg_clips: list[dict],
    eval_bg_clips: list[dict],
    user_manifest: dict,
) -> dict:
    """Evaluate teammate's official final_combined_E0 CNN on Door 1 Day-2 test & Door 2 User."""
    import tensorflow as tf
    from src.training.prepare import crop

    meta = json.loads((E0_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    lock_idx = meta["class_order"].index("lock")
    th = float(meta["decision"]["threshold"])  # 0.5
    hop = int(meta["window"]["hop_samples"])   # 8000 (0.5 s)

    # Load FP32 TFLite interpreter for exact, version-independent execution matching app pipeline
    interp = tf.lite.Interpreter(model_path=str(E0_DIR / "model_fp32.tflite"))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    def _predict_windows(x16: np.ndarray, hop_samples: int) -> tuple[np.ndarray, np.ndarray]:
        starts = list(range(0, max(1, len(x16) - WINDOW_SAMPLES + 1), hop_samples))
        wins = np.stack([log_mel(crop(x16, s))[..., None] for s in starts], axis=0).astype(np.float32)
        if wins.shape[0] != in_det["shape"][0]:
            interp.resize_tensor_input(in_det["index"], list(wins.shape))
            interp.allocate_tensors()
        interp.set_tensor(in_det["index"], wins)
        interp.invoke()
        probs = interp.get_tensor(out_det["index"])[:, lock_idx].astype(np.float32)
        ts = np.array([(s + WINDOW_SAMPLES // 2) / float(SAMPLE_RATE) for s in starts], dtype=np.float32)
        return ts, probs

    pos_scores = [float(np.max(_predict_windows(_load_friend_16k(c["filename"]), hop)[1])) for c in eval_pos_clips]
    hneg_scores = [float(np.max(_predict_windows(_load_friend_16k(c["filename"]), hop)[1])) for c in eval_hneg_clips]
    bg_t, bg_s, bg_peaks = [], [], []
    bg_min = 0.0; bg_fas = 0
    for b in eval_bg_clips:
        ts, sc = _predict_windows(_load_friend_16k(b["filename"]), hop)
        bg_t.append(ts); bg_s.append(sc); bg_min += b["duration_s"] / 60.0
        bg_fas += len(detect_events(ts, sc, th, refractory_s=1.5))
        pks = detect_events(ts, sc, 0.0, refractory_s=1.5)
        bg_peaks.extend([p[1] for p in pks] if pks else [float(np.max(sc))])
    d1_summ = summarize_binary_scores(pos_scores, hneg_scores, bg_peaks, bg_s, bg_t, bg_min, threshold=th)
    d1_u95 = 0.5 * float(chi2.ppf(0.95, 2 * (bg_fas + 1)))
    d1_summ["bg_fa_per_h_95_upper"] = round(d1_u95 / (bg_min / 60.0), 2) if bg_min > 0 else None

    # Also test E0 cross-door on Door 2 (User S1 locks 10 + S2 locks 10 + S2 BG 9.84 min)
    u_s1 = [c for c in user_manifest["clips"] if c["category"] == "locking_sound"]
    u_s2h = [c for c in user_manifest["clips"] if c["category"] == "s2_in_hand"]
    u_s2p = [c for c in user_manifest["clips"] if c["category"] == "s2_in_pocket"]
    u_s2bg = [b for b in user_manifest["backgrounds"] if b["session"] == "session2_daytime"]

    s1_hits = sum(1 for c in u_s1 if float(np.max(_predict_windows(load_wav(c["path"], target_sr=16_000)[0], hop)[1])) >= th)
    s2h_hits = sum(1 for c in u_s2h if float(np.max(_predict_windows(load_wav(c["path"], target_sr=16_000)[0], hop)[1])) >= th)
    s2p_hits = sum(1 for c in u_s2p if float(np.max(_predict_windows(trim_clip(load_wav(c["path"], target_sr=16_000)[0], 16_000, c["trim_s"][0], c["trim_s"][1]), hop)[1])) >= th)
    s2bg_fas = 0; s2bg_min = 0.0
    for b in u_s2bg:
        ts, sc = _predict_windows(load_wav(b["path"], target_sr=16_000)[0], hop)
        s2bg_fas += len(detect_events(ts, sc, th, refractory_s=1.5))
        s2bg_min += b["duration_s"] / 60.0

    return {
        "model_note": meta["note"],
        "threshold": th,
        "door1_day2_pocket": d1_summ,
        "door2_cross_door": {
            "s1_lock_hits": s1_hits, "s1_total": len(u_s1),
            "s2_hand_hits": s2h_hits, "s2_hand_total": len(u_s2h),
            "s2_pocket_hits": s2p_hits, "s2_pocket_total": len(u_s2p),
            "s2_bg_fas": s2bg_fas, "s2_bg_min": round(s2bg_min, 2),
            "s2_bg_fa_per_h": round(s2bg_fas / (s2bg_min / 60.0), 2),
        },
    }


# ---------------------------------------------------------------------------
# 4. Exp 9B: Bidirectional Cross-Door & Public ESC-50 Rejection
# ---------------------------------------------------------------------------

def run_exp9b_cross_door(friend_cache: dict, clean_clips: list[dict], user_manifest: dict) -> dict:
    print("\n=== Experiment 9B: Bidirectional Cross-Door & Public ESC-50 Rejection ===")
    s1_lock = [c for c in user_manifest["clips"] if c["category"] == "locking_sound"]
    s1_open = [c for c in user_manifest["clips"] if c["category"] == "opening_the_door"]
    s1_door = [c for c in user_manifest["clips"] if c["category"] == "door_sounds"]
    s2_hand = [c for c in user_manifest["clips"] if c["category"] == "s2_in_hand"]
    s2_pkt = [c for c in user_manifest["clips"] if c["category"] == "s2_in_pocket"]
    s1_bgs = [b for b in user_manifest["backgrounds"] if b["session"] == "session1_midnight"]
    s2_bgs = [b for b in user_manifest["backgrounds"] if b["session"] == "session2_daytime"]
    user_bg_ids = [b["id"] for b in s1_bgs + s2_bgs]
    user_bg_dur_min = sum(b["duration_s"] for b in s1_bgs + s2_bgs) / 60.0

    user_cache: dict[str, dict] = {"ast": {}, "prom_128m": {}}
    all_user_keys = [c["id"] for c in user_manifest["clips"]] + [f"{c['id']}_trimmed" for c in s2_pkt] + user_bg_ids
    for k in all_user_keys:
        with np.load(OUT_DIR / "cache" / "ast" / f"{k}.npz", allow_pickle=False) as z:
            user_cache["ast"][k] = {f: z[f] for f in z.files}
        with np.load(OUT_DIR / "cache" / "fe_raw" / "prom_128m" / f"{k}.npz", allow_pickle=False) as z:
            user_cache["prom_128m"][k] = {f: z[f] for f in z.files}

    esc_subset = download_esc50_subset()
    esc_stems = [Path(r["filename"]).stem for r in esc_subset]
    esc_cache: dict[str, dict] = {"ast": {}, "prom_128m": {}}
    for st in esc_stems:
        with np.load(OUT_DIR / "cache" / "esc50" / "ast" / f"{st}.npz", allow_pickle=False) as z:
            esc_cache["ast"][st] = {f: z[f] for f in z.files}
        with np.load(OUT_DIR / "cache" / "fe_raw_esc50" / "prom_128m" / f"{st}.npz", allow_pickle=False) as z:
            esc_cache["prom_128m"][st] = {f: z[f] for f in z.files}

    def _eval_src_to_tgt(
        src_cache: dict, src_refs: list[tuple[str, tuple[float, float]]], src_cal_bgs: list[str],
        tgt_cache: dict, tgt_clip_groups: dict[str, list[str]], tgt_stream_ids: list[str], tgt_stream_min: float,
    ) -> dict:
        mu_p, sd_p = fit_standardizer([src_cache["prom_128m"][bid]["prom"] for bid in src_cal_bgs], min_std=0.05)
        bm_a = np.concatenate([src_cache["ast"][bid]["emb"] for bid in src_cal_bgs], axis=0).mean(0).astype(np.float32)
        r_prm = [((_slice_stream(src_cache["prom_128m"][cid]["prom"], src_cache["prom_128m"][cid]["t"], sp, 3) - mu_p) / sd_p).astype(np.float32) for cid, sp in src_refs]
        w_tonal = enrollment_tonality_weight(r_prm)
        tpl_p = enroll_patch_templates(r_prm, mode="mean")
        r_ast = [_slice_stream(src_cache["ast"][cid]["emb"], src_cache["ast"][cid]["t"], sp, 3) for cid, sp in src_refs]
        tpl_a = enroll_sequences(r_ast, mode="mean", bg_mean=bm_a)

        cal_cp = {bid: score_patch_cosine_stream(((src_cache["prom_128m"][bid]["prom"] - mu_p) / sd_p).astype(np.float32), tpl_p) for bid in src_cal_bgs}
        cal_cp_coh = {bid: score_coherent_prominence_stream(((src_cache["prom_128m"][bid]["prom"] - mu_p) / sd_p).astype(np.float32), tpl_p) for bid in src_cal_bgs}
        cal_ca = {bid: score_sequence_stream(src_cache["ast"][bid]["emb"], tpl_a, "cosine_slide", bg_mean=bm_a) for bid in src_cal_bgs}
        cat_p = np.concatenate(list(cal_cp.values())); cat_pc = np.concatenate(list(cal_cp_coh.values())); cat_a = np.concatenate(list(cal_ca.values()))
        mu1, sd1 = float(cat_a.mean()), max(1e-4, float(cat_a.std()))
        mu2, sd2 = float(cat_p.mean()), max(1e-4, float(cat_p.std()))
        mu2c, sd2c = float(cat_pc.mean()), max(1e-4, float(cat_pc.std()))

        cal_avg, cal_max, cal_adapt, cal_boost = [], [], [], []
        for bid in src_cal_bgs:
            tp = src_cache["prom_128m"][bid]["t"]; ta = src_cache["ast"][bid]["t"]
            z1 = (np.interp(tp, ta, cal_ca[bid]) - mu1) / sd1
            z2 = (cal_cp[bid] - mu2) / sd2
            z2c = (cal_cp_coh[bid] - mu2c) / sd2c
            cal_avg.append(0.5 * (z1 + z2)); cal_max.append(np.maximum(z1, z2))
            cal_adapt.append(np.maximum(z1, w_tonal * z2c))
            cal_boost.append(z1 + 0.90 * w_tonal * np.maximum(0.0, z2c - 2.5))
        cals = {
            "ast_frame_centered": cat_a,
            "prom_128m_zncc": cat_p,
            "prom_128m_coherent": cat_pc,
            "npu_hybrid_ast_prom_avg": np.concatenate(cal_avg),
            "npu_hybrid_ast_prom_max": np.concatenate(cal_max),
            "npu_hybrid_ast_prom_adaptive": np.concatenate(cal_adapt),
            "npu_hybrid_ast_prom_boost": np.concatenate(cal_boost),
        }

        def _tc(iid: str):
            tp = tgt_cache["prom_128m"][iid]["t"]; ta = tgt_cache["ast"][iid]["t"]
            X = ((tgt_cache["prom_128m"][iid]["prom"] - mu_p) / sd_p).astype(np.float32)
            sp = score_patch_cosine_stream(X, tpl_p)
            spc = score_coherent_prominence_stream(X, tpl_p)
            sa = score_sequence_stream(tgt_cache["ast"][iid]["emb"], tpl_a, "cosine_slide", bg_mean=bm_a)
            z1 = (np.interp(tp, ta, sa) - mu1) / sd1
            z2 = (sp - mu2) / sd2
            z2c = (spc - mu2c) / sd2c
            return {
                "ast_frame_centered": (ta, sa),
                "prom_128m_zncc": (tp, sp),
                "prom_128m_coherent": (tp, spc),
                "npu_hybrid_ast_prom_avg": (tp, (0.5 * (z1 + z2)).astype(np.float32)),
                "npu_hybrid_ast_prom_max": (tp, np.maximum(z1, z2).astype(np.float32)),
                "npu_hybrid_ast_prom_adaptive": (tp, np.maximum(z1, w_tonal * z2c).astype(np.float32)),
                "npu_hybrid_ast_prom_boost": (tp, (z1 + 0.90 * w_tonal * np.maximum(0.0, z2c - 2.5)).astype(np.float32)),
            }

        t_clip = {iid: _tc(iid) for g in tgt_clip_groups.values() for iid in g}
        t_bg = {iid: _tc(iid) for iid in tgt_stream_ids}

        out = {}
        for mn, cv in cals.items():
            out[mn] = {}
            for opn, th in {"k3.5": calibrate_threshold(cv, k=3.5), "k4.5": calibrate_threshold(cv, k=4.5), "mad5.5": _mad_threshold(cv, 5.5)}.items():
                grps = {}
                for gn, gids in tgt_clip_groups.items():
                    fps = sum(1 for iid in gids if float(np.max(t_clip[iid][mn][1])) >= th)
                    grps[gn] = {"fps": fps, "n": len(gids), "fp_rate": round(fps / max(1, len(gids)), 4)}
                bfas = sum(len(detect_events(*t_bg[bid][mn], th, refractory_s=1.5)) for bid in tgt_stream_ids)
                u95 = 0.5 * float(chi2.ppf(0.95, 2 * (bfas + 1)))
                out[mn][opn] = {
                    "threshold": round(th, 4),
                    "clip_groups": grps,
                    "stream_bg_fas": bfas,
                    "stream_bg_min": round(tgt_stream_min, 2),
                    "stream_bg_fa_per_h": round(bfas / (tgt_stream_min / 60.0), 2) if tgt_stream_min > 0 else 0.0,
                    "stream_bg_fa_per_h_95_upper": round(u95 / (tgt_stream_min / 60.0), 2) if tgt_stream_min > 0 else 0.0,
                }
        return out

    u_refs = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]
    u_cal_bgs = [b["id"] for b in s1_bgs]
    f_groups = {
        "door_a_lock": [c["id"] for c in clean_clips if c["label"] == "lock"],
        "door_a_open_close": [c["id"] for c in clean_clips if c["label"] in ("door_open", "door_close")],
        "door_a_other": [c["id"] for c in clean_clips if c["label"] == "other"],
    }
    f_nl = [c for c in clean_clips if c["label"] == "not_lock"]
    dir1 = _eval_src_to_tgt(user_cache, u_refs, u_cal_bgs, friend_cache, f_groups, [c["id"] for c in f_nl], sum(c["duration_s"] for c in f_nl) / 60.0)

    f_hand = sorted([c for c in clean_clips if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_hand"], key=lambda x: x["id"])
    f_refs = [(f_hand[k]["id"], friend_cache["spans"][f_hand[k]["id"]]) for k in (0, 2, 4)]
    f_cal_bgs = [c["id"] for c in clean_clips if c["label"] == "not_lock" and c["session_id"].startswith("20261206-2316")]
    u_groups = {
        "user_s1_lock": [c["id"] for c in s1_lock],
        "user_s1_unlock": [c["id"] for c in s1_open],
        "user_s1_mech_door": [c["id"] for c in s1_door],
        "user_s2_hand": [c["id"] for c in s2_hand],
        "user_s2_pocket_trimmed": [f"{c['id']}_trimmed" for c in s2_pkt],
    }
    dir2_user = _eval_src_to_tgt(friend_cache, f_refs, f_cal_bgs, user_cache, u_groups, user_bg_ids, user_bg_dur_min)
    dir2_esc = _eval_src_to_tgt(friend_cache, f_refs, f_cal_bgs, esc_cache, {"esc50_all_240": esc_stems}, [], 0.0)

    for mn in ("ast_frame_centered", "prom_128m_zncc", "prom_128m_coherent", "npu_hybrid_ast_prom_max", "npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost"):
        d1 = dir1[mn]["k4.5"]; d2u = dir2_user[mn]["mad5.5"]; d2e = dir2_esc[mn]["mad5.5"]
        print(
            f"  [Cross-Door {mn:28s}] "
            f"User->door1(k4.5): lock={d1['clip_groups']['door_a_lock']['fps']}/{d1['clip_groups']['door_a_lock']['n']} BG={d1['stream_bg_fa_per_h']}/h | "
            f"door1->User(mad5.5): D2Lock={d2u['clip_groups']['user_s1_lock']['fps']}/10 Mech={d2u['clip_groups']['user_s1_mech_door']['fps']}/5 | "
            f"door1->ESC50: {d2e['clip_groups']['esc50_all_240']['fps']}/240"
        )
    return {"user_to_friend_door_a": dir1, "friend_door_a_to_user": dir2_user, "friend_door_a_to_esc50": dir2_esc}


# ---------------------------------------------------------------------------
# Figure 8 Generation
# ---------------------------------------------------------------------------

def plot_fig8(results: dict, out_path: Path):
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 10.0, "axes.labelsize": 8.6})
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3), dpi=300)

    # Panel A: Pixel 7a Door 1 PR-AUC across CNN vs One-Shot & Hybrid models
    ax = axes[0]
    exp9a = results["exp9a_friend_door_a"]
    protocols = [
        ("p9a_1b_hand_k3_to_d1_pkt", "D1 Hand K=3\n-> D1 Pocket"),
        ("p9a_2_hand_k3_to_d1_2316", "D1 Hand K=3\n-> D1 Night"),
        ("p9a_3_hand_k3_to_d2_day_pkt", "D1 Hand K=3\n-> D2 Day Pkt"),
        ("p9a_4_diverse3_to_d2_day_pkt", "Diverse 3-Shot\n-> D2 Day Pkt"),
    ]
    models_a = [
        ("AST (NPU)", "ast_frame_centered", "#999999"),
        ("PCEN int16", "pcen_int16_centered", "#e78ac3"),
        ("Prom Coherent", "prom_128m_coherent", "#386cb0"),
        ("Hybrid Adaptive", "npu_hybrid_ast_prom_adaptive", "#1b9e77"),
        ("Hybrid Boost", "npu_hybrid_ast_prom_boost", "#d95f02"),
    ]
    xa = np.arange(len(protocols)); wa = 0.15
    for mi, (mname, mkey, col) in enumerate(models_a):
        vals = [exp9a["protocols"][pk]["methods"][mkey]["mad5.5"]["pr_auc"] for pk, _ in protocols]
        ax.bar(xa + (mi - 2.0) * wa, vals, wa, label=mname, color=col)
    cnn_k3 = exp9a["cnn_fewshot_d2_day_pocket"]["k3"]["pr_auc"]
    e0_pr = exp9a["official_e0"]["door1_day2_pocket"]["pr_auc"]
    ax.axhline(cnn_k3, color="#b2182b", linestyle="--", linewidth=1.1, label=f"98k CNN K=3 ({cnn_k3:.2f})")
    ax.axhline(e0_pr, color="#4d004b", linestyle=":", linewidth=1.2, label=f"Official E0 (D1={e0_pr:.2f}, LOSO D2=0/10)")
    ax.set_xticks(xa); ax.set_xticklabels([p[1] for p in protocols], fontsize=7.8)
    ax.set_ylim(0.0, 1.12); ax.set_ylabel("PR-AUC (vs Hard Negs + 23.6m D2 BG)")
    ax.set_title("A. Pixel 7a Door 1 Cross-Session & Pocket Transfer")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=6.8, ncol=2, loc="lower left")

    # Panel B: Cross-Device Pocket Attenuation Curve (iPhone 15 Pro vs Google Pixel 7a)
    ax = axes[1]
    att = results["audit"]["pocket_attenuation_db"]
    bands = ["100-500", "500-1500", "1500-3000", "3000-4500", "4500-6500"]
    xb = np.arange(len(bands))
    px_diff = [att["pixel7a_diff_db"][b] for b in bands]
    ip_diff = [att["iphone15pro_diff_db"][b] for b in bands]
    ax.plot(xb, ip_diff, marker="o", linewidth=2.2, color="#1b9e77", label="iPhone 15 Pro (Door 2)")
    ax.plot(xb, px_diff, marker="s", linewidth=2.2, color="#d95f02", label="Google Pixel 7a (Door 1)")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    for xi, (iv, pv) in enumerate(zip(ip_diff, px_diff)):
        iv_off = 0.50 if iv >= pv else -0.95
        pv_off = -1.00 if pv <= iv else 0.50
        ax.text(xi, iv + iv_off, f"{iv:+.1f}", ha="center", fontsize=7.5, color="#1b9e77")
        ax.text(xi, pv + pv_off, f"{pv:+.1f}", ha="center", fontsize=7.5, color="#d95f02")
    ax.set_xticks(xb); ax.set_xticklabels([f"{b}\nHz" for b in bands], fontsize=8.0)
    ax.set_ylim(-8.5, 9.0); ax.set_ylabel("Pocket - Hand Spectral Power (dB)")
    ax.set_title("B. Physical Pocket Low-Pass Attenuation (Two Phones & Doors)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.0, loc="lower left")

    # Panel C: Cross-Device Same-Chime Transfer vs. Non-Target Rejection
    ax = axes[2]
    b9 = results["exp9b_cross_door"]
    cat_labels = [
        "iPhone->Pixel\nLock (Transfer)",
        "Pixel->iPhone\nLock (Transfer)",
        "iPhone->Pixel\nDoor/Other (FP)",
        "Pixel->iPhone\nUnlk/Mech (FP)",
        "Pixel->ESC-50\nAll 240 (FP)",
    ]
    c_models = [
        ("AST", "ast_frame_centered", "#999999"),
        ("Prom Whole", "prom_128m_zncc", "#386cb0"),
        ("Prom Coherent", "prom_128m_coherent", "#7570b3"),
        ("Hybrid Adaptive", "npu_hybrid_ast_prom_adaptive", "#1b9e77"),
        ("Hybrid Boost", "npu_hybrid_ast_prom_boost", "#d95f02"),
    ]
    xc = np.arange(len(cat_labels)); wc = 0.16
    for ci, (cname, mkey, col) in enumerate(c_models):
        d1 = b9["user_to_friend_door_a"][mkey]["k4.5"]["clip_groups"]
        d2u = b9["friend_door_a_to_user"][mkey]["mad5.5"]["clip_groups"]
        d2e = b9["friend_door_a_to_esc50"][mkey]["mad5.5"]["clip_groups"]
        oth_n = d1["door_a_open_close"]["n"] + d1["door_a_other"]["n"]
        oth_fp = (d1["door_a_open_close"]["fps"] + d1["door_a_other"]["fps"]) / max(1, oth_n)
        um_n = d2u["user_s1_unlock"]["n"] + d2u["user_s1_mech_door"]["n"]
        um_fp = (d2u["user_s1_unlock"]["fps"] + d2u["user_s1_mech_door"]["fps"]) / max(1, um_n)
        rates = [
            100.0 * d1["door_a_lock"]["fp_rate"],
            100.0 * d2u["user_s1_lock"]["fp_rate"],
            100.0 * oth_fp,
            100.0 * um_fp,
            100.0 * d2e["esc50_all_240"]["fp_rate"],
        ]
        ax.bar(xc + (ci - 2.0) * wc, rates, wc, label=cname, color=col)
    ax.axvline(1.5, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xticks(xc); ax.set_xticklabels(cat_labels, fontsize=7.2)
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("Detection / Trigger Rate (%)")
    ax.set_title("C. Cross-Device Same-Chime Transfer vs. Non-Target Rejection")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7.4, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    all_clips, clean, excl = load_clean_pixel_door1()
    user_manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))

    print("=== Experiment 9: Official Package Pixel 7a Door 1 & Cross-Door Benchmark ===")
    audit = audit_friend_dataset(all_clips, clean, excl, user_manifest)
    print(f"  Clean: {audit['clean_dataset']['num_clips']}/{audit['total_clips']} clips ({audit['clean_dataset']['active_min']}m active), "
          f"locks_with_spans={audit['clean_dataset']['locks_with_reviewed_or_auto_span']}, excluded={audit['excluded_official']['num_clips']}")

    cache = cache_friend_features(clean)
    dur_map = {c["id"]: float(c["duration_s"]) for c in clean}

    d1_hand = sorted([c for c in clean if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_hand"], key=lambda x: x["id"])
    d1_pkt = sorted([c for c in clean if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_pocket"], key=lambda x: x["id"])
    d1_2316_lock = sorted([c for c in clean if c["label"] == "lock" and c["session_id"].startswith("20261206-2316")], key=lambda x: x["id"])
    d1_2316_pkt_lock = [c for c in d1_2316_lock if c["phone_position"] == "pocket"]
    d2_pkt_lock = sorted([c for c in clean if c["label"] == "lock" and c["session_id"].startswith("20261207")], key=lambda x: x["id"])

    cal_bg_clips = [c for c in clean if c["label"] == "not_lock" and c["session_id"].startswith("20261206-2316")]
    eval_bg_clips = [c for c in clean if c["label"] == "not_lock" and c["session_id"].startswith("20261207")]
    hneg_clips = [c for c in clean if c["label"] in ("door_open", "door_close", "other")]
    hneg_clean_clips = [
        c for c in hneg_clips
        if not (c.get("ambiguous_regions") and any("lock note" in str(r[2]) for r in c["ambiguous_regions"]))
    ]

    cal_bg_ids = [c["id"] for c in cal_bg_clips]
    eval_bg_ids = [c["id"] for c in eval_bg_clips]
    hneg_ids = [c["id"] for c in hneg_clips]

    rng = np.random.default_rng(42)
    hand_k3_sets = [sorted(rng.choice(len(d1_hand), 3, replace=False).tolist()) for _ in range(5)]

    def _mk_k3(pos_clips: list[dict], hn_ids: list[str] = hneg_ids) -> list[dict]:
        return [{
            "refs": [d1_hand[k]["id"] for k in ks],
            "eval_pos": [c["id"] for c in pos_clips],
            "eval_hneg": hn_ids,
            "cal_bg_ids": cal_bg_ids,
            "eval_bg_ids": eval_bg_ids,
        } for ks in hand_k3_sets]

    protocols = {
        "p9a_1_hand_k1_to_d1_pkt": [{
            "refs": [d1_hand[i]["id"]],
            "eval_pos": [c["id"] for c in d1_pkt],
            "eval_hneg": hneg_ids,
            "cal_bg_ids": cal_bg_ids,
            "eval_bg_ids": eval_bg_ids,
        } for i in range(len(d1_hand))],
        "p9a_1b_hand_k3_to_d1_pkt": _mk_k3(d1_pkt),
        "p9a_2_hand_k3_to_d1_2316": _mk_k3(d1_2316_lock),
        "p9a_3_hand_k3_to_d2_day_pkt": _mk_k3(d2_pkt_lock),
        "p9a_4_diverse3_to_d2_day_pkt": [{
            "refs": [d1_hand[i % len(d1_hand)]["id"], d1_pkt[i % len(d1_pkt)]["id"], d1_2316_pkt_lock[(i * 2) % len(d1_2316_pkt_lock)]["id"]],
            "eval_pos": [c["id"] for c in d2_pkt_lock],
            "eval_hneg": hneg_ids,
            "cal_bg_ids": cal_bg_ids,
            "eval_bg_ids": eval_bg_ids,
        } for i in range(5)],
    }

    METHODS = (
        "yamnet_subseq_centered",
        "pcen_int16_centered",
        "prom_128m_zncc",
        "prom_128m_coherent",
        "ast_frame_centered",
        "npu_hybrid_ast_prom_avg",
        "npu_hybrid_ast_prom_max",
        "npu_hybrid_ast_prom_adaptive",
        "npu_hybrid_ast_prom_boost",
    )

    print("\n--- Exp 9A: Official Pixel Door 1 Protocols (Reviewed Spans) ---")
    prot_results = {}
    for pk, folds in protocols.items():
        m_out = {}
        print(f"  {pk} (folds={len(folds)}, pos={len(folds[0]['eval_pos'])})")
        for m in METHODS:
            m_out[m] = eval_friend_protocol(m, folds, cache, dur_map, span_key="spans")
            rm = m_out[m]["mad5.5"]; rk = m_out[m]["k3.5"]
            print(f"    {m:28s} | PR={rm['pr_auc']:.3f} ROC={rm['roc_auc']:.3f} | mad5.5: Rec={rm['recall']:.2f} FA={rm['bg_fa_per_h']:4.1f} | k3.5: Rec={rk['recall']:.2f} FA={rk['bg_fa_per_h']:4.1f}")
        prot_results[pk] = {"methods": m_out}

    # Explicit reviewed-span vs auto-crop ablation & clean-hneg check on Protocol 9A-3
    print("\n--- Exp 9A Span Ablation (Reviewed vs Zero-Annotation Auto-Crop on Day-2 Pocket) ---")
    span_ablation = {}
    folds_9a3_clean_hn = _mk_k3(d2_pkt_lock, [c["id"] for c in hneg_clean_clips])
    for m in ("prom_128m_zncc", "prom_128m_coherent", "ast_frame_centered", "npu_hybrid_ast_prom_max", "npu_hybrid_ast_prom_adaptive", "npu_hybrid_ast_prom_boost"):
        r_auto = eval_friend_protocol(m, protocols["p9a_3_hand_k3_to_d2_day_pkt"], cache, dur_map, span_key="auto_spans")["mad5.5"]
        r_rev = prot_results["p9a_3_hand_k3_to_d2_day_pkt"]["methods"][m]["mad5.5"]
        r_cln = eval_friend_protocol(m, folds_9a3_clean_hn, cache, dur_map, span_key="spans")["mad5.5"]
        span_ablation[m] = {"reviewed_spans": r_rev, "auto_crop_spans": r_auto, "reviewed_clean_hneg56": r_cln}
        print(f"  {m:25s} | rev PR={r_rev['pr_auc']:.3f} Rec={r_rev['recall']:.2f} | auto PR={r_auto['pr_auc']:.3f} Rec={r_auto['recall']:.2f} | hneg56 Rec={r_cln['recall']:.2f} HN_FP={r_cln['hard_neg_fp_rate']:.2f}")

    # Few-shot 98k CNN baseline & Official E0 baseline
    print("\n--- Exp 9A CNN K=1/3/5 & Official final_combined_E0 ---")
    cnn_res = {}
    for k_shot in (1, 3, 5):
        cnn_res[f"k{k_shot}"] = run_friend_cnn_fewshot(
            d1_hand[:k_shot], cal_bg_clips, d2_pkt_lock, hneg_clips, eval_bg_clips, cache["spans"], seed=42 + k_shot
        )
        print(f"  cnn_fewshot K={k_shot}: {cnn_res[f'k{k_shot}']}")

    official_e0 = eval_official_e0(d2_pkt_lock, hneg_clips, eval_bg_clips, user_manifest)
    print(f"  official_e0: D1_Day2_Pkt={official_e0['door1_day2_pocket']} | CrossDoor_D2={official_e0['door2_cross_door']}")

    exp9b = run_exp9b_cross_door(cache, clean, user_manifest)

    results = {
        "experiment": "Exp 9: Official Package Pixel 7a Door 1 & Bidirectional Cross-Door Benchmark",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "scoring_note": "Clip-level peak max(score_stream) evaluated identically on positives & hard negatives; 23.6 min Day-2 not_lock evaluated with 1.5s refractory peak detection.",
        "audit": audit,
        "exp9a_friend_door_a": {
            "protocols": prot_results,
            "span_ablation_d2_day_pkt": span_ablation,
            "cnn_fewshot_d2_day_pocket": cnn_res,
            "official_e0": official_e0,
        },
        "exp9b_cross_door": exp9b,
    }
    (OUT_DIR / "friend_door_a_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_fig8(results, OUT_DIR / "fig8_friend_door_a_benchmark.png")
    print(f"\nSaved friend_door_a_results.json and fig8_friend_door_a_benchmark.png in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
