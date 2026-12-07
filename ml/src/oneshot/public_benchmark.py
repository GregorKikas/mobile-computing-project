"""Experiment 7: Public Dataset Non-Overfitting Validation on ESC-50 (240 clips, 20.0 min).

Tests:
  7A: Public Household & Electronic-Chime Hard-Negative Rejection (0 exposure to ESC-50)
  7B: Same-Source 1-Shot Instance Retrieval across 18 independent multi-take public sources
  7C: Cross-Instance Semantic Generalization (unseen doors/alarms, strictly grouped by src_file)
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.oneshot.audio_utils import load_wav, resample_audio
from src.oneshot.encoders import (
    _get_ast,
    _get_clap,
    _get_mert,
    extract_dsp_features,
    extract_yamnet_stream,
)
from src.oneshot.matchers import (
    build_constellation_hashes,
    calibrate_threshold,
    center_and_normalize,
    enroll_constellation,
    enroll_sequences,
    enroll_vectors,
    l2_normalize,
    score_chroma_dtw,
    score_constellation,
    score_sequence_stream,
    score_vector_stream,
)

torch.set_num_threads(8)

ESC50_DIR = Path("dataset/exports/esc50")
ESC50_AUDIO_DIR = ESC50_DIR / "audio"
ESC50_META_PATH = ESC50_DIR / "esc50.csv"
CACHE_DIR = Path("reports/oneshot/cache/esc50")
OUT_DIR = Path("reports/oneshot")

TARGET_CLASSES = ["door_wood_knock", "door_wood_creaks", "clock_alarm", "church_bells"]
DISTRACTOR_CLASSES = [
    "footsteps",
    "keyboard_typing",
    "mouse_click",
    "clock_tick",
    "glass_breaking",
    "washing_machine",
    "vacuum_cleaner",
    "coughing",
]

RAW_BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def select_curated_subset(rows: list[dict]) -> list[dict]:
    """Deterministically pick 4*40 target clips + 8*10 household distractors = 240 clips."""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    selected: list[dict] = []
    for cat in TARGET_CLASSES:
        selected.extend(sorted(by_cat[cat], key=lambda r: r["filename"]))
    for cat in DISTRACTOR_CLASSES:
        selected.extend(sorted(by_cat[cat], key=lambda r: r["filename"])[:10])
    return selected


def download_esc50_subset() -> list[dict]:
    ESC50_DIR.mkdir(parents=True, exist_ok=True)
    ESC50_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    if not ESC50_META_PATH.exists():
        txt = urllib.request.urlopen(f"{RAW_BASE}/meta/esc50.csv", timeout=20).read().decode("utf-8")
        ESC50_META_PATH.write_text(txt, encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(ESC50_META_PATH.read_text(encoding="utf-8"))))
    subset = select_curated_subset(rows)

    missing = [r for r in subset if not (ESC50_AUDIO_DIR / r["filename"]).exists()]
    if missing:
        print(f"Downloading {len(missing)} ESC-50 WAV files from GitHub...")
        def _dl(fn: str) -> bool:
            url = f"{RAW_BASE}/audio/{fn}"
            data = urllib.request.urlopen(url, timeout=20).read()
            (ESC50_AUDIO_DIR / fn).write_bytes(data)
            return True

        failed = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_dl, r["filename"]): r["filename"] for r in missing}
            for fut in as_completed(futs):
                fn = futs[fut]
                try:
                    fut.result()
                except Exception:
                    failed.append(fn)
        if failed:
            print(f"Raw download failed for {len(failed)} files; falling back to ESC-50 master.zip...")
            zbytes = urllib.request.urlopen(ZIP_URL, timeout=180).read()
            zf = zipfile.ZipFile(io.BytesIO(zbytes))
            want = {r["filename"] for r in missing}
            for name in zf.namelist():
                base = Path(name).name
                if base in want and name.endswith(".wav"):
                    (ESC50_AUDIO_DIR / base).write_bytes(zf.read(name))

    for r in subset:
        assert (ESC50_AUDIO_DIR / r["filename"]).exists(), f"Missing ESC-50 file: {r['filename']}"
    (ESC50_DIR / "curated_240.json").write_text(json.dumps(subset, indent=2), encoding="utf-8")
    return subset


def _auto_active_span(x16: np.ndarray, span_s: float = 1.5) -> tuple[float, float]:
    """Automatic energy-peak span of duration span_s (zero annotation)."""
    dur = len(x16) / 16_000.0
    if dur <= span_s:
        return (0.0, dur)
    hop = int(0.05 * 16_000)
    win_bins = max(1, int(round(span_s / 0.05)))
    rms = np.array([np.mean(x16[i : i + hop] ** 2) for i in range(0, len(x16) - hop + 1, hop)])
    cs = np.convolve(rms, np.ones(win_bins), mode="valid")
    i0 = int(np.argmax(cs))
    t0 = i0 * 0.05
    return (t0, min(dur, t0 + span_s))


def cache_esc50_features(subset: list[dict]) -> dict[str, dict[str, dict]]:
    """Extract and cache dsp, yamnet, ast, mert, clap features for all 240 5-second ESC-50 clips."""
    for enc in ("dsp", "yamnet", "ast", "mert", "clap"):
        (CACHE_DIR / enc).mkdir(parents=True, exist_ok=True)

    # Load 16 kHz audio once for missing clips
    need_any = [
        r for r in subset
        if any(not (CACHE_DIR / enc / f"{Path(r['filename']).stem}.npz").exists() for enc in ("dsp", "yamnet", "ast", "mert", "clap"))
    ]
    if need_any:
        print(f"Extracting ESC-50 features for {len(need_any)} clips...")
        t0 = time.perf_counter()

        # 1. DSP + YAMNet + auto_span
        waves16 = {}
        for idx, r in enumerate(subset, 1):
            stem = Path(r["filename"]).stem
            dsp_p = CACHE_DIR / "dsp" / f"{stem}.npz"
            ym_p = CACHE_DIR / "yamnet" / f"{stem}.npz"
            if not dsp_p.exists() or not ym_p.exists():
                x16, _ = load_wav(ESC50_AUDIO_DIR / r["filename"], target_sr=16_000)
                waves16[stem] = x16
                if not dsp_p.exists():
                    d = extract_dsp_features(x16, 16_000)
                    a0, a1 = _auto_active_span(x16, 1.5)
                    d["auto_span"] = np.array([a0, a1], dtype=np.float32)
                    np.savez_compressed(dsp_p, **d)
                if not ym_p.exists():
                    np.savez_compressed(ym_p, **extract_yamnet_stream(x16, 16_000))
        print(f"  [esc50 dsp+yamnet] done ({time.perf_counter() - t0:.1f}s)")

        # 2. AST batched (each clip is 5.0 s -> 1 chunk padded to 10.24 s; batch=8, valid t <= 5.08 s)
        ast_todo = [r for r in subset if not (CACHE_DIR / "ast" / f"{Path(r['filename']).stem}.npz").exists()]
        if ast_todo:
            fe, model = _get_ast()
            t1 = time.perf_counter()
            ts_full = np.arange(101, dtype=np.float32) * 0.10 + 0.08
            valid = ts_full <= 5.08
            with torch.inference_mode():
                for b0 in range(0, len(ast_todo), 8):
                    batch_rows = ast_todo[b0 : b0 + 8]
                    batch_w = []
                    for r in batch_rows:
                        stem = Path(r["filename"]).stem
                        x16 = waves16[stem] if stem in waves16 else load_wav(ESC50_AUDIO_DIR / r["filename"], target_sr=16_000)[0]
                        waves16[stem] = x16
                        if len(x16) < 160_000:
                            x16_pad = np.pad(x16, (0, 160_000 - len(x16)))
                        else:
                            x16_pad = x16[:160_000]
                        batch_w.append(x16_pad.astype(np.float32))
                    inp = fe(batch_w, sampling_rate=16_000, return_tensors="pt")
                    out = model(**inp)
                    patches = out.last_hidden_state[:, 2:, :].view(len(batch_w), 12, 101, 768).mean(dim=1).cpu().numpy()
                    for row, p_emb in zip(batch_rows, patches):
                        stem = Path(row["filename"]).stem
                        np.savez_compressed(CACHE_DIR / "ast" / f"{stem}.npz", emb=p_emb[valid].astype(np.float32), t=ts_full[valid])
            print(f"  [esc50 ast] {len(ast_todo)} clips done in {time.perf_counter() - t1:.1f}s")

        # 3. MERT (native 5s @ 24 kHz -> 25 Hz frames, batched by 8)
        mert_todo = [r for r in subset if not (CACHE_DIR / "mert" / f"{Path(r['filename']).stem}.npz").exists()]
        if mert_todo:
            fe, model = _get_mert()
            t2 = time.perf_counter()
            with torch.inference_mode():
                for b0 in range(0, len(mert_todo), 8):
                    batch_rows = mert_todo[b0 : b0 + 8]
                    batch_w = []
                    for r in batch_rows:
                        x24, _ = load_wav(ESC50_AUDIO_DIR / r["filename"], target_sr=24_000)
                        if len(x24) < 120_000:
                            x24 = np.pad(x24, (0, 120_000 - len(x24)))
                        else:
                            x24 = x24[:120_000]
                        batch_w.append(x24.astype(np.float32))
                    inp = fe(batch_w, sampling_rate=24_000, return_tensors="pt")
                    out = model(**inp, output_hidden_states=True)
                    hs = torch.stack(out.hidden_states[4:9], dim=0).mean(dim=0)  # [B, T_75hz, 768]
                    n3 = (hs.shape[1] // 3) * 3
                    ds = hs[:, :n3, :].view(len(batch_w), -1, 3, 768).mean(dim=2).cpu().numpy()
                    ts = np.arange(ds.shape[1], dtype=np.float32) * 0.04 + 0.02
                    for row, emb in zip(batch_rows, ds):
                        stem = Path(row["filename"]).stem
                        np.savez_compressed(CACHE_DIR / "mert" / f"{stem}.npz", emb=emb.astype(np.float32), t=ts)
            print(f"  [esc50 mert] {len(mert_todo)} clips done in {time.perf_counter() - t2:.1f}s")

        # 4. CLAP (native 5s @ 48 kHz -> single [512] semantic embedding per clip, batched by 32)
        clap_todo = [r for r in subset if not (CACHE_DIR / "clap" / f"{Path(r['filename']).stem}.npz").exists()]
        if clap_todo:
            proc, model = _get_clap()
            t3 = time.perf_counter()
            with torch.inference_mode():
                for b0 in range(0, len(clap_todo), 32):
                    batch_rows = clap_todo[b0 : b0 + 32]
                    batch_w = [load_wav(ESC50_AUDIO_DIR / r["filename"], target_sr=48_000)[0] for r in batch_rows]
                    inp = proc(audios=batch_w, sampling_rate=48_000, return_tensors="pt", padding=True)
                    feats = model.get_audio_features(**inp).cpu().numpy().astype(np.float32)
                    for row, fvec in zip(batch_rows, feats):
                        stem = Path(row["filename"]).stem
                        np.savez_compressed(CACHE_DIR / "clap" / f"{stem}.npz", emb=fvec[None, :], t=np.array([2.5], dtype=np.float32))
            print(f"  [esc50 clap] {len(clap_todo)} clips done in {time.perf_counter() - t3:.1f}s")

    # Load cache into memory
    esc_cache: dict[str, dict] = {enc: {} for enc in ("dsp", "yamnet", "ast", "mert", "clap")}
    for enc in esc_cache:
        for r in subset:
            stem = Path(r["filename"]).stem
            with np.load(CACHE_DIR / enc / f"{stem}.npz", allow_pickle=False) as z:
                esc_cache[enc][stem] = {k: z[k] for k in z.files}
    return esc_cache


def _slice_span(emb: np.ndarray, ts: np.ndarray, span: tuple[float, float], min_frames: int = 1) -> np.ndarray:
    m = (ts >= span[0]) & (ts <= span[1])
    if np.sum(m) >= min_frames:
        return emb[m]
    mid = 0.5 * (span[0] + span[1])
    order = np.argsort(np.abs(ts - mid))[:min_frames]
    return emb[np.sort(order)]


def _pool_clip(emb: np.ndarray) -> np.ndarray:
    return l2_normalize(emb.mean(axis=0), axis=-1)


def _score_esc_items(
    method: str,
    ref_items: list[tuple[dict, tuple[float, float]]],
    eval_items: list[dict],
    ref_cache: dict,
    eval_cache: dict,
    bg_mean: np.ndarray | None = None,
    use_active_crop_for_pool: bool = False,
    return_curves: bool = False,
) -> list[float] | tuple[list[float], list[tuple[np.ndarray, np.ndarray]]]:
    """Score eval_items against ref_items using method (zero door-specific priors)."""
    centered = method.endswith("_centered")
    base = method[:-9] if centered else method
    enc = "yamnet" if "yamnet" in base else "ast" if "ast" in base else "mert" if "mert" in base else "clap" if "clap" in base else "dsp"

    if base == "constellation":
        banks = []
        for cid, sp in ref_items:
            d = ref_cache["dsp"][cid]
            i0 = int(np.searchsorted(d["const_t"], sp[0]))
            i1 = int(np.searchsorted(d["const_t"], sp[1]))
            sub = [(int(t - i0), int(f)) for t, f in d["const_peaks"] if i0 <= t < i1]
            banks.extend(enroll_constellation([(sub, max(4, i1 - i0))]))
        out = []
        for eid in eval_items:
            d = eval_cache["dsp"][eid]
            peaks = [(int(t), int(f)) for t, f in d["const_peaks"]]
            sc = score_constellation(build_constellation_hashes(peaks), len(d["const_t"]), banks)
            out.append(float(np.max(sc)))
        return out

    if base in ("chroma_dtw", "chroma_dtw_shift"):
        refs = [_slice_span(ref_cache["dsp"][cid]["chroma"], ref_cache["dsp"][cid]["chroma_t"], sp, 3) for cid, sp in ref_items]
        return [
            float(np.max(score_chroma_dtw(eval_cache["dsp"][eid]["chroma"], refs, shift_invariant=(base == "chroma_dtw_shift"))))
            for eid in eval_items
        ]

    if base == "logmel_subseq":
        refs = []
        for cid, sp in ref_items:
            lm = ref_cache["dsp"][cid]["logmel"]
            lm_w = lm - np.median(lm, axis=0, keepdims=True)
            refs.append(_slice_span(lm_w, ref_cache["dsp"][cid]["logmel_t"], sp, 3))
        tpl = enroll_sequences(refs, mode="mean")
        out = []
        for eid in eval_items:
            lm = eval_cache["dsp"][eid]["logmel"]
            lm_w = lm - np.median(lm, axis=0, keepdims=True)
            out.append(float(np.max(score_sequence_stream(lm_w, tpl, metric="cosine_slide"))))
        return out

    if base in ("yamnet_pooled", "ast_pooled", "mert_pooled", "clap_htsat"):
        rvecs = []
        for cid, sp in ref_items:
            d = ref_cache[enc][cid]
            seg = _slice_span(d["emb"], d["t"], sp, 1) if use_active_crop_for_pool else d["emb"]
            rvecs.append(_pool_clip(seg))
        proto = enroll_vectors(rvecs, mode="mean", bg_mean=bg_mean)
        out = []
        for eid in eval_items:
            d = eval_cache[enc][eid]
            if base == "clap_htsat" and d["emb"].shape[0] == 1:
                sc = score_vector_stream(d["emb"], proto, bg_mean=bg_mean)
                out.append(float(sc[0]))
            else:
                sc = score_vector_stream(d["emb"], proto, bg_mean=bg_mean)
                # For full-clip pooled vs sliding pooled: match clip-level mean for semantic retrieval (7C), max over stream for 7A/7B
                out.append(float(np.max(sc)) if use_active_crop_for_pool else float(score_vector_stream(_pool_clip(d["emb"])[None, :], proto, bg_mean=bg_mean)[0]))
        return out

    if base in ("yamnet_subseq", "ast_frame", "mert_frame"):
        min_f = 3 if base != "yamnet_subseq" else 2
        refs = [_slice_span(ref_cache[enc][cid]["emb"], ref_cache[enc][cid]["t"], sp, min_f) for cid, sp in ref_items]
        tpl = enroll_sequences(refs, mode="mean", bg_mean=bg_mean)
        curves = []
        maxes = []
        for eid in eval_items:
            d = eval_cache[enc][eid]
            sc = score_sequence_stream(d["emb"], tpl, metric="cosine_slide", bg_mean=bg_mean)
            maxes.append(float(np.max(sc)))
            if return_curves:
                curves.append((d["t"], sc))
        return (maxes, curves) if return_curves else maxes
    raise ValueError(f"Unknown method: {method}")


def run_public_benchmarks():
    t0 = time.perf_counter()
    subset = download_esc50_subset()
    esc_cache = cache_esc50_features(subset)
    stems = [Path(r["filename"]).stem for r in subset]
    stem_to_row = {Path(r["filename"]).stem: r for r in subset}

    # Load user's Session 1 manifest & caches for Exp 7A (zero exposure)
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    from src.oneshot.run_experiments import load_all_caches, score_method_on_items, score_npu_fusion
    user_cache = load_all_caches(manifest, has_clap=(OUT_DIR / "cache" / "clap").exists())
    s1_lock = [c for c in manifest["clips"] if c["category"] == "locking_sound"]
    s1_bgs = [b for b in manifest["backgrounds"] if b["session"] == "session1_midnight"]
    s1_bg_ids = [b["id"] for b in s1_bgs]
    refs_s1 = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]

    # =========================================================================
    # EXP 7A: Public Household Hard-Negative Rejection (Enrolled on S1 Lock, 0 exposure to ESC-50)
    # =========================================================================
    print("\n=== Experiment 7A: ESC-50 (240 clips, 20 min) Hard-Negative Rejection ===")
    methods_7a = [
        "constellation", "chroma_dtw", "logmel_subseq",
        "yamnet_subseq_centered", "ast_frame_centered", "mert_frame_centered",
    ]
    if "clap" in user_cache:
        methods_7a.append("clap_htsat_centered")
    methods_7a.append("npu_dual_ast_mert")

    exp7a = {}
    for m in methods_7a:
        # Calibrate threshold strictly on Session 1 midnight background (k=4.5)
        if m == "npu_dual_ast_mert":
            r_s1 = score_npu_fusion(("ast_frame_centered", "mert_frame_centered"), refs_s1, [], s1_bg_ids, [], user_cache)
            cal_cat = np.concatenate([b["curve"] for b in r_s1["bgs"]], axis=0)
            th = calibrate_threshold(cal_cat, k=4.5)
            # Get per-branch cal stats
            rb1 = score_method_on_items("ast_frame_centered", refs_s1, [], s1_bg_ids, [], user_cache)
            rb2 = score_method_on_items("mert_frame_centered", refs_s1, [], s1_bg_ids, [], user_cache)
            c1 = np.concatenate([b["curve"] for b in rb1["bgs"]], axis=0)
            c2 = np.concatenate([b["curve"] for b in rb2["bgs"]], axis=0)
            bg_ast = np.concatenate([user_cache["ast"][bid]["emb"] for bid in s1_bg_ids], axis=0).mean(0)
            bg_mert = np.concatenate([user_cache["mert"][bid]["emb"] for bid in s1_bg_ids], axis=0).mean(0)
            _, curves1 = _score_esc_items("ast_frame_centered", refs_s1, stems, user_cache, esc_cache, bg_mean=bg_ast, return_curves=True)
            _, curves2 = _score_esc_items("mert_frame_centered", refs_s1, stems, user_cache, esc_cache, bg_mean=bg_mert, return_curves=True)
            mu1, sd1 = float(c1.mean()), max(1e-4, float(c1.std()))
            mu2, sd2 = float(c2.mean()), max(1e-4, float(c2.std()))
            scores = []
            for (t1, s1), (t2, s2) in zip(curves1, curves2):
                z1 = (s1 - mu1) / sd1
                z2 = (np.interp(t1, t2, s2) - mu2) / sd2
                scores.append(float(np.max(0.5 * z1 + 0.5 * z2)))
        else:
            r_s1 = score_method_on_items(m, refs_s1, [], s1_bg_ids, [], user_cache)
            cal_cat = np.concatenate([b["curve"] for b in r_s1["bgs"]], axis=0)
            th = calibrate_threshold(cal_cat, k=4.5)
            enc = "yamnet" if "yamnet" in m else "ast" if "ast" in m else "mert" if "mert" in m else "clap" if "clap" in m else None
            bg_m = np.concatenate([user_cache[enc][bid]["emb"] for bid in s1_bg_ids], axis=0).mean(0) if (enc and m.endswith("_centered")) else None
            scores = _score_esc_items(m, refs_s1, stems, user_cache, esc_cache, bg_mean=bg_m, use_active_crop_for_pool=(m == "clap_htsat_centered"))

        fps_total = sum(1 for s in scores if s >= th)
        by_cat_fp = defaultdict(int)
        by_cat_n = defaultdict(int)
        for st, sc in zip(stems, scores):
            cat = stem_to_row[st]["category"]
            by_cat_n[cat] += 1
            if sc >= th:
                by_cat_fp[cat] += 1
        exp7a[m] = {
            "threshold": round(float(th), 4),
            "total_fps": fps_total,
            "total_clips": len(stems),
            "fp_rate": round(fps_total / len(stems), 4),
            "by_category_fp_rate": {c: round(by_cat_fp[c] / by_cat_n[c], 3) for c in TARGET_CLASSES + DISTRACTOR_CLASSES},
        }
        print(f"  {m:24s} | Public FP={fps_total:3d}/{len(stems)} ({exp7a[m]['fp_rate']:.1%}) | alarm={exp7a[m]['by_category_fp_rate']['clock_alarm']:.2f} bell={exp7a[m]['by_category_fp_rate']['church_bells']:.2f} knock={exp7a[m]['by_category_fp_rate']['door_wood_knock']:.2f}")

    # =========================================================================
    # EXP 7B: Same-Source 1-Shot Instance Retrieval (18 independent multi-take groups)
    # =========================================================================
    print("\n=== Experiment 7B: ESC-50 Same-Source 1-Shot Retrieval (18 public sources) ===")
    src_groups = defaultdict(list)
    for r in subset:
        if r["category"] in TARGET_CLASSES:
            src_groups[(r["category"], r["src_file"])].append(Path(r["filename"]).stem)
    multi_groups = [(cat, src, sorted(fnames)) for (cat, src), fnames in sorted(src_groups.items()) if len(fnames) >= 2]
    print(f"  Multi-take source groups: {len(multi_groups)} (total clips={sum(len(g[2]) for g in multi_groups)})")

    methods_7b = ["constellation", "chroma_dtw", "logmel_subseq", "yamnet_subseq", "ast_frame", "mert_frame", "clap_htsat", "npu_dual_ast_mert"]
    exp7b = {}
    # Use distractors' mean embedding as generic ambient center for ESC-50
    dist_stems = [Path(r["filename"]).stem for r in subset if r["category"] in DISTRACTOR_CLASSES]
    esc_bg_means = {
        enc: np.concatenate([esc_cache[enc][st]["emb"] for st in dist_stems], axis=0).mean(0).astype(np.float32)
        for enc in ("yamnet", "ast", "mert", "clap")
    }

    for m in methods_7b:
        pr_list, roc_list, r1_list, r5_list = [], [], [], []
        by_cat_pr = defaultdict(list)
        for cat, src, group_stems in multi_groups:
            q_stem = group_stems[0]
            q_span = tuple(esc_cache["dsp"][q_stem]["auto_span"].tolist())
            cand_stems = [st for st in stems if st != q_stem]
            y_true = np.array([1 if st in group_stems[1:] else 0 for st in cand_stems], dtype=int)
            if m == "npu_dual_ast_mert":
                _, curves1 = _score_esc_items("ast_frame_centered", [(q_stem, q_span)], cand_stems, esc_cache, esc_cache, bg_mean=esc_bg_means["ast"], return_curves=True)
                _, curves2 = _score_esc_items("mert_frame_centered", [(q_stem, q_span)], cand_stems, esc_cache, esc_cache, bg_mean=esc_bg_means["mert"], return_curves=True)
                d_mask = [stem_to_row[st]["category"] in DISTRACTOR_CLASSES for st in cand_stems]
                d_c1 = np.concatenate([curves1[i][1] for i, ok in enumerate(d_mask) if ok])
                d_c2 = np.concatenate([curves2[i][1] for i, ok in enumerate(d_mask) if ok])
                mu1, sd1 = float(d_c1.mean()), max(1e-4, float(d_c1.std()))
                mu2, sd2 = float(d_c2.mean()), max(1e-4, float(d_c2.std()))
                scores = []
                for (t1, s1), (t2, s2) in zip(curves1, curves2):
                    z1 = (s1 - mu1) / sd1
                    z2 = (np.interp(t1, t2, s2) - mu2) / sd2
                    scores.append(float(np.max(0.5 * z1 + 0.5 * z2)))
            else:
                use_m = f"{m}_centered" if m in ("yamnet_subseq", "ast_frame", "mert_frame", "clap_htsat") else m
                enc = "yamnet" if "yamnet" in m else "ast" if "ast" in m else "mert" if "mert" in m else "clap" if "clap" in m else None
                bm = esc_bg_means[enc] if enc else None
                scores = _score_esc_items(use_m, [(q_stem, q_span)], cand_stems, esc_cache, esc_cache, bg_mean=bm, use_active_crop_for_pool=False)

            sc_arr = np.array(scores, dtype=np.float64)
            pr = float(average_precision_score(y_true, sc_arr))
            roc = float(roc_auc_score(y_true, sc_arr))
            order = np.argsort(sc_arr)[::-1]
            r1 = float(np.any(y_true[order[:1]] == 1))
            r5 = float(np.any(y_true[order[:5]] == 1))
            pr_list.append(pr); roc_list.append(roc); r1_list.append(r1); r5_list.append(r5)
            by_cat_pr[cat].append(pr)

        exp7b[m] = {
            "mean_pr_auc": round(float(np.mean(pr_list)), 4),
            "mean_roc_auc": round(float(np.mean(roc_list)), 4),
            "recall_at_1": round(float(np.mean(r1_list)), 4),
            "recall_at_5": round(float(np.mean(r5_list)), 4),
            "per_category_pr_auc": {c: round(float(np.mean(by_cat_pr[c])), 4) for c in TARGET_CLASSES},
        }
        print(f"  {m:22s} | PR-AUC={exp7b[m]['mean_pr_auc']:.3f} ROC={exp7b[m]['mean_roc_auc']:.3f} R@1={exp7b[m]['recall_at_1']:.2f} R@5={exp7b[m]['recall_at_5']:.2f}")

    # =========================================================================
    # EXP 7C: Cross-Instance Semantic Generalization (Strictly Grouped by src_file, K=1 and K=3)
    # =========================================================================
    print("\n=== Experiment 7C: ESC-50 Cross-Instance Generalization (Unseen Doors/Alarms, K=1 & K=3) ===")
    methods_7c = ["constellation", "chroma_dtw", "logmel_subseq", "yamnet_pooled", "yamnet_subseq", "ast_pooled", "ast_frame", "mert_frame", "clap_htsat"]
    rng = np.random.default_rng(42)
    exp7c = {"k1": {}, "k3": {}}

    for k_shot, k_key in [(1, "k1"), (3, "k3")]:
        for m in methods_7c:
            cat_prs, cat_rocs = {}, {}
            for cat in TARGET_CLASSES:
                cat_rows = [r for r in subset if r["category"] == cat]
                unique_srcs = sorted({r["src_file"] for r in cat_rows})
                prs, rocs = [], []
                for _ in range(10):
                    chosen_srcs = set(rng.choice(unique_srcs, size=k_shot, replace=False).tolist())
                    refs = []
                    for src_id in chosen_srcs:
                        pick = [r for r in cat_rows if r["src_file"] == src_id][0]
                        st = Path(pick["filename"]).stem
                        refs.append((st, tuple(esc_cache["dsp"][st]["auto_span"].tolist())))
                    # Evaluate ONLY on unseen src_files of target class vs all 200 other-class clips
                    eval_rows = [
                        r for r in subset
                        if (r["category"] == cat and r["src_file"] not in chosen_srcs) or (r["category"] != cat)
                    ]
                    eval_stems = [Path(r["filename"]).stem for r in eval_rows]
                    y_true = np.array([1 if r["category"] == cat else 0 for r in eval_rows], dtype=int)

                    use_m = f"{m}_centered" if m in ("yamnet_pooled", "yamnet_subseq", "ast_pooled", "ast_frame", "mert_frame", "clap_htsat") else m
                    enc = "yamnet" if "yamnet" in m else "ast" if "ast" in m else "mert" if "mert" in m else "clap" if "clap" in m else None
                    bm = esc_bg_means[enc] if enc else None
                    scores = _score_esc_items(use_m, refs, eval_stems, esc_cache, esc_cache, bg_mean=bm, use_active_crop_for_pool=False)
                    prs.append(float(average_precision_score(y_true, scores)))
                    rocs.append(float(roc_auc_score(y_true, scores)))
                cat_prs[cat] = round(float(np.mean(prs)), 4)
                cat_rocs[cat] = round(float(np.mean(rocs)), 4)
            exp7c[k_key][m] = {
                "macro_pr_auc": round(float(np.mean(list(cat_prs.values()))), 4),
                "macro_roc_auc": round(float(np.mean(list(cat_rocs.values()))), 4),
                "per_class_pr_auc": cat_prs,
                "per_class_roc_auc": cat_rocs,
            }
            print(f"  [{k_key}] {m:16s} | Macro PR-AUC={exp7c[k_key][m]['macro_pr_auc']:.3f} ROC={exp7c[k_key][m]['macro_roc_auc']:.3f} | knock={cat_prs['door_wood_knock']:.2f} creak={cat_prs['door_wood_creaks']:.2f} alarm={cat_prs['clock_alarm']:.2f} bell={cat_prs['church_bells']:.2f}")

    out = {
        "dataset_note": "ESC-50 public dataset (240 clips = 20.0 min: 4x40 target classes + 8x10 household distractors).",
        "exp7a_public_hard_neg_rejection": exp7a,
        "exp7b_same_source_1shot_retrieval": exp7b,
        "exp7c_cross_instance_generalization": exp7c,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "public_esc50_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _plot_fig6(out)
    print(f"\nPublic ESC-50 benchmark finished in {out['runtime_s']}s.")


def _plot_fig6(out: dict) -> None:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: 7A Hard-Negative FP rate by ESC-50 category (key methods)
    e7a = out["exp7a_public_hard_neg_rejection"]
    m_list = [m for m in ["constellation", "logmel_subseq", "yamnet_subseq_centered", "ast_frame_centered", "mert_frame_centered", "npu_dual_ast_mert"] if m in e7a]
    cats = ["clock_alarm", "church_bells", "door_wood_knock", "door_wood_creaks", "glass_breaking", "mouse_click"]
    cat_lbls = ["Clock\nAlarm", "Church\nBells", "Door\nKnock", "Door\nCreak", "Glass\nBreak", "Mouse\nClick"]
    mat_a = np.array([[e7a[m]["by_category_fp_rate"][c] for c in cats] for m in m_list])
    im0 = ax0.imshow(mat_a, cmap="Reds", vmin=0.0, vmax=0.6, aspect="auto")
    ax0.set_xticks(range(len(cats)), cat_lbls, fontsize=7.5)
    ax0.set_yticks(range(len(m_list)), [m.replace("_centered", "").replace("_", "\n") for m in m_list], fontsize=7.5)
    for i in range(mat_a.shape[0]):
        for j in range(mat_a.shape[1]):
            ax0.text(j, i, f"{mat_a[i, j]:.2f}", ha="center", va="center", color="white" if mat_a[i, j] > 0.3 else "black", fontsize=7.5)
    ax0.set_title("Exp 7A: Public FP Rate (S1 Lock Enrolled)", fontsize=9.5, fontweight="bold")

    # Panel B: 7B Same-Source 1-Shot Instance Retrieval (18 public sources)
    e7b = out["exp7b_same_source_1shot_retrieval"]
    m_b = list(e7b.keys())
    prs_b = [e7b[m]["mean_pr_auc"] for m in m_b]
    r1_b = [e7b[m]["recall_at_1"] for m in m_b]
    yy = np.arange(len(m_b))
    ax1.barh(yy - 0.18, prs_b, height=0.35, label="Mean PR-AUC", color="#1f77b4")
    ax1.barh(yy + 0.18, r1_b, height=0.35, label="Recall@1", color="#2ca02c")
    ax1.set_yticks(yy, [m.replace("_", " ") for m in m_b], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.08)
    ax1.set_title("Exp 7B: Same-Source 1-Shot (18 Public Sources)", fontsize=9.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.5)

    # Panel C: 7C Cross-Instance Semantic Generalization (Unseen doors/alarms, K=3)
    e7c = out["exp7c_cross_instance_generalization"]["k3"]
    m_c = ["constellation", "chroma_dtw", "logmel_subseq", "yamnet_pooled", "ast_pooled", "ast_frame", "mert_frame", "clap_htsat"]
    xx = np.arange(len(m_c))
    vals_c = [e7c[m]["macro_pr_auc"] for m in m_c]
    cols_c = ["#7f7f7f" if m in ("constellation", "chroma_dtw", "logmel_subseq") else "#ff7f0e" if "yamnet" in m else "#1f77b4" for m in m_c]
    ax2.bar(xx, vals_c, color=cols_c)
    for i, v in enumerate(vals_c):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
    ax2.set_xticks(xx, [m.replace("_", "\n") for m in m_c], fontsize=7.5)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Macro PR-AUC (4 classes, src_file-grouped)")
    ax2.set_title("Exp 7C: Unseen Doors & Alarms (K=3 Semantic)", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Experiment 7: Public Dataset Non-Overfitting Validation (ESC-50, 240 Clips / 20.0 Min)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_public_esc50_benchmark.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run_public_benchmarks()
