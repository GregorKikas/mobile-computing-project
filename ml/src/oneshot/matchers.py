"""Sound-agnostic one-shot matchers, prototype enrollment, ambient calibration, and evaluation metrics.

Zero door-specific frequencies, durations, or priors appear anywhere in this module.
"""
from __future__ import annotations

from collections import defaultdict
import math

import librosa
import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score, roc_auc_score


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return np.where(norm > eps, x / np.maximum(norm, eps), 0.0).astype(np.float32)


def center_and_normalize(x: np.ndarray, bg_mean: np.ndarray | None = None) -> np.ndarray:
    """Subtract ambient background mean (if given) and L2-normalize."""
    if bg_mean is not None:
        x = x - bg_mean
    return l2_normalize(x, axis=-1)


# ---------------------------------------------------------------------------
# 1. Pooled embedding prototype matching
# ---------------------------------------------------------------------------

def enroll_vectors(
    ref_vecs: list[np.ndarray],
    mode: str = "mean",
    bg_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Enroll K reference embedding vectors [D] into a prototype [1, D] or exemplar bank [K, D]."""
    normed = np.stack([center_and_normalize(np.asarray(v, dtype=np.float32), bg_mean) for v in ref_vecs], axis=0)
    if mode == "mean":
        proto = l2_normalize(normed.mean(axis=0, keepdims=True), axis=-1)
        return proto
    if mode == "max":
        return normed
    raise ValueError(f"Unknown enrollment mode: {mode}")


def score_vector_stream(
    stream_vecs: np.ndarray,
    proto: np.ndarray,
    bg_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Cosine similarity of [T, D] stream against [K, D] prototype/bank -> [T] max similarity."""
    s_norm = center_and_normalize(np.asarray(stream_vecs, dtype=np.float32), bg_mean)
    sims = s_norm @ proto.T  # [T, K]
    return sims.max(axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Frame-level sequence matching (subsequence cosine slide & subsequence DTW)
# ---------------------------------------------------------------------------

def _resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample [T, D] sequence along time to [target_len, D]."""
    if len(seq) == target_len:
        return seq.astype(np.float32)
    if len(seq) == 1:
        return np.repeat(seq, target_len, axis=0).astype(np.float32)
    t_old = np.linspace(0.0, 1.0, len(seq))
    t_new = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, seq.shape[1]), dtype=np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(t_new, t_old, seq[:, d])
    return out


def enroll_sequences(
    ref_seqs: list[np.ndarray],
    mode: str = "mean",
    bg_mean: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Enroll K variable-length [T_i, D] sequences into a prototype sequence or exemplar list."""
    normed = [center_and_normalize(np.asarray(s, dtype=np.float32), bg_mean) for s in ref_seqs]
    if mode == "max" or len(normed) == 1:
        return normed
    if mode == "mean":
        target_len = max(1, int(round(float(np.median([len(s) for s in normed])))))
        aligned = np.stack([_resample_sequence(s, target_len) for s in normed], axis=0)
        proto = l2_normalize(aligned.mean(axis=0), axis=-1)
        return [proto]
    raise ValueError(f"Unknown enrollment mode: {mode}")


def _slide_cosine_1d(stream_norm: np.ndarray, ref_norm: np.ndarray) -> np.ndarray:
    """Exact sliding frame-by-frame cosine similarity of ref [L, D] over stream [T, D]. Returns [T] centered."""
    T = len(stream_norm)
    L = len(ref_norm)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    if T < L:
        pad = L - T
        stream_pad = np.pad(stream_norm, ((0, pad), (0, 0)))
        sim = stream_pad @ ref_norm.T  # [L, L]
        val = float(np.trace(sim) / L)
        return np.full(T, val, dtype=np.float32)
    # sim[t, l] = dot(stream[t], ref[l])
    sim = stream_norm @ ref_norm.T  # [T, L]
    n_valid = T - L + 1
    acc = np.zeros(n_valid, dtype=np.float32)
    for l in range(L):
        acc += sim[l : l + n_valid, l]
    acc /= float(L)
    # Center the score at the midpoint of the L-frame match
    out = np.full(T, float(acc.min()) if len(acc) else 0.0, dtype=np.float32)
    half = L // 2
    out[half : half + n_valid] = acc
    if half > 0:
        out[:half] = acc[0]
    if half + n_valid < T:
        out[half + n_valid :] = acc[-1]
    return out


def _subseq_dtw_cosine(stream_norm: np.ndarray, ref_norm: np.ndarray, silent_cost: float = 1.0) -> np.ndarray:
    """Subsequence DTW similarity using pre-normalized [T, D] and [L, D] sequences.

    Zero-norm (silent) stream frames receive silent_cost (=1.0) so silence never falsely aligns.
    Returns [T] similarity scores aligned to the END frame of the match (shifted to midpoint).
    """
    T, L = len(stream_norm), len(ref_norm)
    if T < 2 or L < 1:
        return np.zeros(T, dtype=np.float32)
    # Cost matrix C[l, t] = 1 - dot(ref[l], stream[t]), shape [L, T]
    dots = ref_norm @ stream_norm.T  # [L, T]
    C = np.clip(1.0 - dots, 0.0, 2.0).astype(np.float64)
    # Ensure near-zero stream frames get silent_cost
    s_norms = np.linalg.norm(stream_norm, axis=1)
    C[:, s_norms < 1e-4] = silent_cost
    D, wp = librosa.sequence.dtw(C=C, subseq=True)
    # D[-1, t] is the optimal subsequence cumulative cost ending at frame t
    # Normalize by path length or ref length L
    sim = 1.0 - (D[-1, :] / float(L))
    # Shift backwards by L//2 so peak aligns with event center (same convention as _slide_cosine_1d)
    out = np.full(T, float(np.min(sim)), dtype=np.float32)
    shift = L // 2
    if T > shift:
        out[: T - shift] = sim[shift:].astype(np.float32)
        out[T - shift :] = float(sim[-1])
    else:
        out[:] = sim.astype(np.float32)
    return out


def score_sequence_stream(
    stream_seq: np.ndarray,
    ref_seqs: list[np.ndarray],
    metric: str = "cosine_slide",
    bg_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Score [T, D] stream against enrolled sequence list using cosine_slide or dtw."""
    s_norm = center_and_normalize(np.asarray(stream_seq, dtype=np.float32), bg_mean)
    scores_all = []
    for ref in ref_seqs:
        if metric == "cosine_slide":
            scores_all.append(_slide_cosine_1d(s_norm, ref))
        elif metric == "dtw":
            scores_all.append(_subseq_dtw_cosine(s_norm, ref))
        else:
            raise ValueError(f"Unknown sequence metric: {metric}")
    return np.max(np.stack(scores_all, axis=0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Chromagram + Shift-Invariant Subsequence DTW
# ---------------------------------------------------------------------------

def extract_chroma_stream(x16: np.ndarray, sr: int = 16_000, hop_length: int = 320, rms_gate: float = 5e-4) -> np.ndarray:
    """Compute energy-gated L2-normalized STFT chromagram [T, 12] covering full 0..sr/2 Nyquist."""
    S = np.abs(librosa.stft(x16.astype(np.float32), n_fft=2048, hop_length=hop_length)) ** 2
    chroma = librosa.feature.chroma_stft(S=S, sr=sr, n_fft=2048, hop_length=hop_length)  # [12, T]
    # Frame RMS energy from S
    frame_rms = np.sqrt(np.mean(S, axis=0) + 1e-12)
    # Normalize per frame; zero out frames below rms_gate so background silence never matches
    seq = chroma.T.astype(np.float32)  # [T, 12]
    seq = l2_normalize(seq, axis=-1)
    # Gate relative to absolute floor + very quiet frames
    quiet = frame_rms < rms_gate
    seq[quiet] = 0.0
    return seq


def score_chroma_dtw(
    stream_seq: np.ndarray,
    ref_seqs: list[np.ndarray],
    shift_invariant: bool = False,
) -> np.ndarray:
    """Score chromagram [T, 12] stream with optional 12-semitone circular pitch shift invariance."""
    best = None
    for ref in ref_seqs:
        shifts = range(12) if shift_invariant else [0]
        for sh in shifts:
            r_sh = np.roll(ref, sh, axis=1)
            sc = _subseq_dtw_cosine(stream_seq, r_sh, silent_cost=1.0)
            best = sc if best is None else np.maximum(best, sc)
    return best if best is not None else np.zeros(len(stream_seq), dtype=np.float32)


# ---------------------------------------------------------------------------
# 4. Classic Audio Fingerprinting (Shazam-style Constellation Hashing)
# ---------------------------------------------------------------------------

def extract_constellation_peaks(
    x16: np.ndarray,
    sr: int = 16_000,
    n_fft: int = 1024,
    hop_length: int = 256,
    bg_bin_median: np.ndarray | None = None,
    snr_thresh_db: float = 10.0,
    max_peaks_per_frame: int = 5,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Extract 2D spectrogram local-maxima peaks [(t_frame, f_bin), ...] and times_s."""
    S = np.abs(librosa.stft(x16.astype(np.float32), n_fft=n_fft, hop_length=hop_length)) ** 2
    P = 10.0 * np.log10(S + 1e-12)
    # Restrict to 150..7500 Hz (still completely door-agnostic, avoids DC rumble & Nyquist)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= 150.0) & (freqs <= 7500.0)
    Pm = P[mask]
    med = bg_bin_median if bg_bin_median is not None else np.median(Pm, axis=1, keepdims=True)
    W = Pm - med  # whitened [F, T]
    local_max = maximum_filter(W, size=(9, 9))
    is_peak = (W == local_max) & (W >= snr_thresh_db)
    peaks: list[tuple[int, int]] = []
    for t in range(W.shape[1]):
        f_idxs = np.where(is_peak[:, t])[0]
        if len(f_idxs) > max_peaks_per_frame:
            order = np.argsort(W[f_idxs, t])[::-1][:max_peaks_per_frame]
            f_idxs = f_idxs[order]
        for f in f_idxs:
            peaks.append((int(t), int(f)))
    times_s = (np.arange(W.shape[1]) * hop_length + n_fft // 2) / float(sr)
    return peaks, times_s.astype(np.float32)


def build_constellation_hashes(
    peaks: list[tuple[int, int]],
    dt_min: int = 2,
    dt_max: int = 20,
    df_max: int = 80,
    fanout: int = 5,
) -> list[tuple[tuple[int, int, int], int]]:
    """Build landmark hashes ((f1, f2, dt), t1) from sorted (t, f) peaks."""
    peaks_sorted = sorted(peaks)
    hashes: list[tuple[tuple[int, int, int], int]] = []
    n = len(peaks_sorted)
    for i in range(n):
        t1, f1 = peaks_sorted[i]
        paired = 0
        for j in range(i + 1, n):
            t2, f2 = peaks_sorted[j]
            dt = t2 - t1
            if dt < dt_min:
                continue
            if dt > dt_max:
                break
            if abs(f2 - f1) <= df_max:
                hashes.append(((f1, f2, dt), t1))
                paired += 1
                if paired >= fanout:
                    break
    return hashes


def score_constellation(
    stream_hashes: list[tuple[tuple[int, int, int], int]],
    n_frames: int,
    ref_hash_banks: list[tuple[dict[tuple[int, int, int], list[int]], int, int]],
) -> np.ndarray:
    """Score stream constellation hashes against reference template(s). Returns [n_frames] in [0, 1]."""
    stream_map: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for h, t in stream_hashes:
        stream_map[h].append(t)

    best_curve = np.zeros(n_frames, dtype=np.float32)
    for ref_map, n_ref_hashes, ref_span_frames in ref_hash_banks:
        if n_ref_hashes == 0:
            continue
        hist = np.zeros(n_frames, dtype=np.float32)
        for h, ref_ts in ref_map.items():
            s_ts = stream_map.get(h)
            if not s_ts:
                continue
            for st in s_ts:
                for rt in ref_ts:
                    # Shift to event midpoint
                    t_center = st - rt + ref_span_frames // 2
                    if 0 <= t_center < n_frames:
                        hist[t_center] += 1.0
        # Allow ±2 frame (~32 ms) tolerance via boxcar sum
        kernel = np.ones(5, dtype=np.float32)
        smoothed = np.convolve(hist, kernel, mode="same") / float(n_ref_hashes)
        best_curve = np.maximum(best_curve, np.clip(smoothed, 0.0, 1.0))
    return best_curve


def enroll_constellation(ref_peak_lists: list[tuple[list[tuple[int, int]], int]]) -> list[tuple[dict, int, int]]:
    """Convert [(peaks, span_frames), ...] into hash-lookup banks."""
    banks = []
    for peaks, span_frames in ref_peak_lists:
        hashes = build_constellation_hashes(peaks)
        rmap: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for h, t in hashes:
            rmap[h].append(t)
        banks.append((dict(rmap), len(hashes), span_frames))
    return banks


# ---------------------------------------------------------------------------
# 5. Calibration, Z-Score Fusion, Event NMS & Honest Metrics
# ---------------------------------------------------------------------------

def calibrate_threshold(
    bg_scores: np.ndarray,
    method: str = "std_k",
    k: float = 4.5,
    q: float = 99.9,
    margin: float = 0.05,
) -> float:
    """Compute detection threshold purely from ambient calibration scores."""
    s = np.asarray(bg_scores, dtype=np.float64)
    if len(s) == 0:
        return 0.5
    if method == "std_k":
        return float(np.mean(s) + k * max(1e-4, np.std(s)))
    if method == "percentile":
        return float(np.percentile(s, q) + margin)
    if method == "max_margin":
        return float(np.max(s) + margin)
    raise ValueError(f"Unknown calibration method: {method}")


def z_normalize_against_bg(scores: np.ndarray, bg_scores: np.ndarray) -> np.ndarray:
    mu = float(np.mean(bg_scores))
    sd = max(1e-4, float(np.std(bg_scores)))
    return ((np.asarray(scores, dtype=np.float32) - mu) / sd).astype(np.float32)


def detect_events(
    times_s: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    refractory_s: float = 1.5,
) -> list[tuple[float, float]]:
    """Greedy peak-picking NMS over a score stream -> [(peak_time_s, peak_score), ...]."""
    if len(times_s) == 0:
        return []
    above = np.where(scores >= threshold)[0]
    if len(above) == 0:
        return []
    # Sort candidate indices descending by score and suppress within refractory_s
    order = above[np.argsort(scores[above])[::-1]]
    selected: list[tuple[float, float]] = []
    for idx in order:
        t = float(times_s[idx])
        if all(abs(t - st) >= refractory_s for st, _ in selected):
            selected.append((t, float(scores[idx])))
    selected.sort(key=lambda x: x[0])
    return selected


def span_max_score(times_s: np.ndarray, scores: np.ndarray, span: tuple[float, float], tol_s: float = 0.6) -> float:
    """Maximum similarity score within [span[0]-tol_s, span[1]+tol_s]."""
    if len(times_s) == 0:
        return 0.0
    m = (times_s >= span[0] - tol_s) & (times_s <= span[1] + tol_s)
    if not np.any(m):
        # Nearest frame fallback
        mid = 0.5 * (span[0] + span[1])
        return float(scores[int(np.argmin(np.abs(times_s - mid)))])
    return float(np.max(scores[m]))


def summarize_binary_scores(
    pos_scores: list[float],
    hard_neg_scores: list[float],
    bg_peak_scores: list[float],
    bg_stream_scores: list[np.ndarray],
    bg_stream_times: list[np.ndarray],
    bg_total_min: float,
    threshold: float,
    refractory_s: float = 1.5,
) -> dict:
    """Compute ROC-AUC, PR-AUC, Recall, Hard-Neg FP rate, and held-out Background FA/h."""
    y_true = np.array([1] * len(pos_scores) + [0] * (len(hard_neg_scores) + len(bg_peak_scores)), dtype=int)
    y_score = np.array(list(pos_scores) + list(hard_neg_scores) + list(bg_peak_scores), dtype=np.float64)
    roc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None
    pr = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None

    pos_arr = np.asarray(pos_scores, dtype=np.float64)
    hneg_arr = np.asarray(hard_neg_scores, dtype=np.float64)
    recall = float(np.mean(pos_arr >= threshold)) if len(pos_arr) else None
    hneg_fp_rate = float(np.mean(hneg_arr >= threshold)) if len(hneg_arr) else None

    bg_fa_count = 0
    for ts, sc in zip(bg_stream_times, bg_stream_scores):
        bg_fa_count += len(detect_events(ts, sc, threshold, refractory_s=refractory_s))
    bg_fa_per_h = (bg_fa_count / (bg_total_min / 60.0)) if bg_total_min > 0 else None
    # Exact 95% Poisson upper bound on FA count (chi2 / rule-of-3 when 0)
    from scipy.stats import chi2
    upper_count_95 = 0.5 * float(chi2.ppf(0.95, 2 * (bg_fa_count + 1)))
    upper_fa_h_95 = (upper_count_95 / (bg_total_min / 60.0)) if bg_total_min > 0 else None

    margin_vs_hneg = float(np.min(pos_arr) - np.max(hneg_arr)) if len(pos_arr) and len(hneg_arr) else None
    return {
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "threshold": round(float(threshold), 4),
        "recall": round(recall, 4) if recall is not None else None,
        "pos_hits": int(np.sum(pos_arr >= threshold)) if len(pos_arr) else 0,
        "pos_total": int(len(pos_arr)),
        "hard_neg_fp_rate": round(hneg_fp_rate, 4) if hneg_fp_rate is not None else None,
        "hard_neg_fps": int(np.sum(hneg_arr >= threshold)) if len(hneg_arr) else 0,
        "hard_neg_total": int(len(hneg_arr)),
        "bg_fa_count": int(bg_fa_count),
        "bg_minutes": round(float(bg_total_min), 2),
        "bg_fa_per_h": round(bg_fa_per_h, 2) if bg_fa_per_h is not None else None,
        "bg_fa_per_h_95_upper": round(upper_fa_h_95, 2) if upper_fa_h_95 is not None else None,
        "separation_margin": round(margin_vs_hneg, 4) if margin_vs_hneg is not None else None,
        "pos_min": round(float(np.min(pos_arr)), 4) if len(pos_arr) else None,
        "pos_mean": round(float(np.mean(pos_arr)), 4) if len(pos_arr) else None,
        "hard_neg_max": round(float(np.max(hneg_arr)), 4) if len(hneg_arr) else None,
    }
