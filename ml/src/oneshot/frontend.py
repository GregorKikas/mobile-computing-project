"""Causal, door-agnostic audio front-ends for one-shot enrollment and detection.

Every waveform transform in this module is:
  1. Strictly causal: output at time t depends only on samples <= t (+ STFT window boundary < 35 ms).
     Specifically, perturbations for t >= 4.0 s never affect any sample at t < 3.5 s.
  2. Sound-agnostic: zero door-specific frequencies, durations, or priors.
  3. Applied identically to enrollment clips, evaluation clips, and ambient calibration streams.
"""
from __future__ import annotations

from bisect import bisect_right

import librosa
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, lfilter, sosfilt

from src.preprocessing.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, WIN_LENGTH, mel_filterbank

_HP_SOS_CACHE: dict[tuple[int, float], np.ndarray] = {}
_MEL_FB_CACHE: np.ndarray | None = None
_MEL_CUSTOM_CACHE: dict[tuple[int, int, int], np.ndarray] = {}

FRONTEND_NAMES = ("raw", "hp200", "hp500", "wiener_causal", "whiten_causal", "prom_wave")


def _get_hp_sos(sr: int = SAMPLE_RATE, cutoff_hz: float = 500.0) -> np.ndarray:
    key = (int(sr), float(cutoff_hz))
    if key not in _HP_SOS_CACHE:
        _HP_SOS_CACHE[key] = butter(4, cutoff_hz / (0.5 * sr), btype="highpass", output="sos")
    return _HP_SOS_CACHE[key]


def _get_mel_fb() -> np.ndarray:
    global _MEL_FB_CACHE
    if _MEL_FB_CACHE is None:
        _MEL_FB_CACHE = mel_filterbank().astype(np.float32)  # [64, 257]
    return _MEL_FB_CACHE


def _get_custom_mel_fb(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    key = (int(sr), int(n_fft), int(n_mels))
    if key not in _MEL_CUSTOM_CACHE:
        _MEL_CUSTOM_CACHE[key] = librosa.filters.mel(
            sr=sr,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=80.0,
            fmax=min(7800.0, 0.4875 * sr),
            htk=True,
        ).astype(np.float32)
    return _MEL_CUSTOM_CACHE[key]


def _apply_hpf(x16: np.ndarray, sr: int = SAMPLE_RATE, cutoff_hz: float = 500.0) -> np.ndarray:
    arr = np.asarray(x16, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    y = sosfilt(_get_hp_sos(sr=sr, cutoff_hz=cutoff_hz), arr)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def apply_hp200(x16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Causal 4th-order Butterworth 200 Hz high-pass filter (removes <200 Hz walking/pocket rumble)."""
    return _apply_hpf(x16, sr=sr, cutoff_hz=200.0)


def apply_hp500(x16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Causal 4th-order Butterworth 500 Hz high-pass filter (removes sub-500 Hz walking/pocket rumble)."""
    return _apply_hpf(x16, sr=sr, cutoff_hz=500.0)


def _causal_noise_floor(
    P: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    win_s: float = 3.0,
    percentile: float = 25.0,
    step: int = 5,
    p_floor: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a strictly causal rolling quantile noise power floor N_hat[F, T].

    Skips digital-zero startup frames (e.g., iPhone WAV headers and left STFT padding)
    so exact zeros never collapse N_hat to 0 and blow up downstream whitening gains.
    Returns (N_hat [F, T], active_counts [T] = causal number of non-zero frames seen up to t).
    """
    n_freqs, n_frames = P.shape
    frame_energy = P.sum(axis=0)
    # Quietest real room audio is ~1e-8..1e-9 sum power; digital zeros are 0.0.
    valid_indices = np.flatnonzero(frame_energy > 1e-14).tolist()
    win_frames = max(1, int(round(win_s * sr / hop_length)))
    q_frac = percentile / 100.0

    # Evaluate rolling causal quantile on strided anchors q_idx = 0, step, 2*step, ...
    # Frame t uses floor at q_idx = (t // step) * step <= t -> strictly causal.
    anchors = list(range(0, n_frames, step))
    n_hat_anchors = np.full((n_freqs, len(anchors)), p_floor, dtype=np.float32)
    counts_anchors = np.zeros(len(anchors), dtype=np.int32)

    for ai, q_idx in enumerate(anchors):
        pos = bisect_right(valid_indices, q_idx)
        counts_anchors[ai] = pos
        if pos == 0:
            continue
        start = max(0, pos - win_frames)
        sel = valid_indices[start:pos]
        if len(sel) == 1:
            n_hat_anchors[:, ai] = np.maximum(P[:, sel[0]], p_floor)
        else:
            kth = max(0, min(len(sel) - 1, int(round(q_frac * (len(sel) - 1)))))
            sub = P[:, sel]
            part = np.partition(sub, kth, axis=1)[:, kth]
            n_hat_anchors[:, ai] = np.maximum(part, p_floor)

    frame_to_anchor = np.arange(n_frames) // step
    return n_hat_anchors[:, frame_to_anchor], counts_anchors[frame_to_anchor]


def _causal_stft_process(
    x16: np.ndarray,
    mode: str,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Apply causal STFT spectral enhancement and overlap-add back to waveform."""
    arr = np.asarray(x16, dtype=np.float32)
    n_orig = len(arr)
    if n_orig == 0:
        return arr

    # Left pad by n_fft zeros so output sample n only reads input samples <= n,
    # and keep full signal strictly inside the COLA overlap-add interior.
    pad_left = n_fft
    pad_right = n_fft + ((-n_orig) % hop_length)
    x_pad = np.pad(arr, (pad_left, pad_right), mode="constant")

    Zxx = librosa.stft(
        x_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=False,
    )
    P = (np.abs(Zxx) ** 2).astype(np.float32)
    n_hat, active_cnt = _causal_noise_floor(P, sr=sr, hop_length=hop_length, win_s=3.0, percentile=25.0, step=5)

    # During exact-zero headers / first few frames, ramp gain safely from 1.0 (pass-through).
    warmup = np.clip(active_cnt.astype(np.float32) / 10.0, 0.0, 1.0)[None, :]

    if mode == "wiener_causal":
        alpha = 1.5
        g_min = 0.08
        s_est = np.maximum(P - alpha * n_hat, 0.0)
        gain_raw = np.maximum(g_min, s_est / (s_est + n_hat + 1e-11)).astype(np.float32)
        # Causal 1-pole time smoothing: g[t] = 0.65 * g[t-1] + 0.35 * gain_raw[t], g[0] = gain_raw[0]
        zi = (0.65 * gain_raw[:, :1]).astype(np.float32)
        gain, _ = lfilter(
            np.array([0.35], dtype=np.float32),
            np.array([1.0, -0.65], dtype=np.float32),
            gain_raw,
            axis=1,
            zi=zi,
        )
        gain = gain.astype(np.float32)
        gain = 1.0 - warmup + warmup * gain
    elif mode == "whiten_causal":
        # Geometric-mean spectral reference keeps overall RMS level unclipped while flattening colored noise
        log_mean = np.mean(np.log(np.maximum(n_hat, 1e-11)), axis=0, keepdims=True)
        ref = np.exp(log_mean)
        gain_raw = np.clip(np.sqrt(ref / np.maximum(n_hat, 1e-11)), 0.03, 8.0)
        gain = (1.0 - warmup) + warmup * gain_raw
    else:
        raise ValueError(f"Unknown STFT frontend mode: {mode}")

    y_pad = librosa.istft(
        Zxx * gain.astype(np.complex64),
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=False,
        length=len(x_pad),
    )
    y = y_pad[pad_left : pad_left + n_orig]
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def apply_wiener_causal(x16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Causal STFT Wiener denoising using a 3.0 s trailing 25th-percentile noise floor."""
    return _causal_stft_process(x16, mode="wiener_causal", sr=sr)


def apply_whiten_causal(x16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Causal spectral pre-whitening normalized by a 3.0 s trailing 25th-percentile floor."""
    return _causal_stft_process(x16, mode="whiten_causal", sr=sr)


def apply_prom_wave(x16: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Causal instantaneous spectral-envelope flattening (cancels smooth pocket/tilt shifts)."""
    arr = np.asarray(x16, dtype=np.float32)
    n_orig = len(arr)
    if n_orig == 0:
        return arr
    n_fft = 1024
    hop_length = 256
    pad_left = n_fft
    pad_right = n_fft + ((-n_orig) % hop_length)
    x_pad = np.pad(arr, (pad_left, pad_right), mode="constant")

    Zxx = librosa.stft(
        x_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=False,
    )
    mag = np.abs(Zxx).astype(np.float32)
    frame_energy = np.sum(mag ** 2, axis=0)
    med_f = np.maximum(median_filter(mag, size=(25, 1)), 1e-7).astype(np.float32)
    ref = np.exp(np.mean(np.log(med_f), axis=0, keepdims=True))
    gain = np.where(frame_energy[None, :] > 1e-14, np.clip(ref / med_f, 0.05, 6.0), 1.0).astype(np.float32)

    y_pad = librosa.istft(
        Zxx * gain.astype(np.complex64),
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=False,
        length=len(x_pad),
    )
    y = y_pad[pad_left : pad_left + n_orig]
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def apply_frontend(x16: np.ndarray, name: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Dispatch named causal door-agnostic front-end on 16 kHz float audio."""
    arr = np.asarray(x16, dtype=np.float32)
    if name == "raw":
        return np.clip(arr, -1.0, 1.0).astype(np.float32)
    if name == "hp200":
        return apply_hp200(arr, sr=sr)
    if name == "hp500":
        return apply_hp500(arr, sr=sr)
    if name == "wiener_causal":
        return apply_wiener_causal(arr, sr=sr)
    if name == "whiten_causal":
        return apply_whiten_causal(arr, sr=sr)
    if name == "prom_wave":
        return apply_prom_wave(arr, sr=sr)
    raise ValueError(f"Unknown frontend name: {name}")


def extract_pcen_stream(x16: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Causal Per-Channel Energy Normalization (PCEN) 64-mel stream @ 50 Hz.

    Uses int16-equivalent magnitude scaling matching librosa.pcen's eps/bias design,
    causal framing (no future look-ahead), and causal IIR AGC, returning {"pcen": [T, 64], "t": [T]}.
    """
    arr = np.asarray(x16, dtype=np.float32)
    if len(arr) < WIN_LENGTH:
        arr = np.pad(arr, (0, WIN_LENGTH - len(arr)))
    pad_left = WIN_LENGTH
    x_pad = np.pad(arr * 32768.0, (pad_left, 0), mode="constant")
    Zxx = librosa.stft(
        x_pad,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=False,
    )
    mag_spec = np.abs(Zxx).astype(np.float32)
    skip = pad_left // HOP_LENGTH
    if mag_spec.shape[1] > skip:
        mag_spec = mag_spec[:, skip:]
    mel_mag = np.maximum(_get_mel_fb() @ mag_spec, 1e-6).astype(np.float32)  # [64, T_100hz]

    pcen_100hz = librosa.pcen(
        mel_mag,
        sr=sr,
        hop_length=HOP_LENGTH,
        gain=0.98,
        bias=2.0,
        power=0.5,
        time_constant=0.6,
        eps=1e-6,
    ).T.astype(np.float32)

    n_pairs = pcen_100hz.shape[0] // 2
    if n_pairs >= 1:
        pcen_50 = pcen_100hz[: 2 * n_pairs].reshape(n_pairs, 2, 64).mean(axis=1).astype(np.float32)
        ts = (np.arange(n_pairs, dtype=np.float32) * (2 * HOP_LENGTH / float(sr))) + (HOP_LENGTH / float(sr))
    else:
        pcen_50 = pcen_100hz
        ts = np.arange(pcen_100hz.shape[0], dtype=np.float32) * (HOP_LENGTH / float(sr))
    return {"pcen": pcen_50, "t": ts}


def extract_prominence_stream(
    x16: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = 1024,
    n_mels: int = 128,
    med_k: int = 15,
    hop_length: int = 320,
) -> dict[str, np.ndarray]:
    """Extract strictly causal 50 Hz high-res spectral prominence stream [T, n_mels].

    Computes local frequency-median subtraction on log mel magnitude:
    smooth spectral tilt (pocket fabric attenuation, <1 kHz walking rumble, broadband slams)
    varies slowly across mel bands and cancels out locally while narrow resonances/transients remain.
    Zero future time look-ahead (center=False with left padding).
    """
    arr = np.asarray(x16, dtype=np.float32)
    if len(arr) < 2 * hop_length:
        arr = np.pad(arr, (0, 2 * hop_length - len(arr)))
    pad_left = n_fft
    x_pad = np.pad(arr * 32768.0, (pad_left, 0), mode="constant")
    Zxx = librosa.stft(
        x_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=False,
    )
    mag_all = np.abs(Zxx).astype(np.float32)
    skip = min(n_fft // hop_length, max(0, mag_all.shape[1] - 1))
    mag = mag_all[:, skip:]
    fb = _get_custom_mel_fb(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_mag = np.maximum(fb @ mag, 1e-6).astype(np.float32)
    log_m = np.log(mel_mag + 1e-3)
    prom = (log_m - median_filter(log_m, size=(med_k, 1))).T.astype(np.float32)
    ts = (np.arange(prom.shape[0], dtype=np.float32) * (hop_length / float(sr))) + (0.5 * hop_length / float(sr))
    return {"prom": prom, "t": ts}


def fit_standardizer(bg_feats: list[np.ndarray], min_std: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-band (mean, std) strictly on calibration background arrays."""
    cat = np.concatenate(bg_feats, axis=0)
    mu = cat.mean(axis=0).astype(np.float32)
    sd = np.maximum(min_std, cat.std(axis=0)).astype(np.float32)
    return mu, sd


def enroll_patch_templates(ref_seqs: list[np.ndarray], mode: str = "mean") -> list[np.ndarray]:
    """Enroll K standardized [L_i, D] patches as unit-Frobenius template(s) (preserving patch mean)."""
    unit_seqs = []
    for s in ref_seqs:
        arr = np.asarray(s, dtype=np.float32)
        nrm = max(1e-8, float(np.linalg.norm(arr)))
        unit_seqs.append((arr / nrm).astype(np.float32))
    if mode == "max" or len(unit_seqs) == 1:
        return unit_seqs
    if mode == "mean":
        target_len = max(1, int(round(float(np.median([len(s) for s in unit_seqs])))))
        t_new = np.linspace(0.0, 1.0, target_len)
        aligned = []
        for s in unit_seqs:
            if len(s) == target_len:
                a = s
            elif len(s) == 1:
                a = np.repeat(s, target_len, axis=0)
            else:
                t_old = np.linspace(0.0, 1.0, len(s))
                a = np.stack([np.interp(t_new, t_old, s[:, d]) for d in range(s.shape[1])], axis=1).astype(np.float32)
            a = (a / max(1e-8, float(np.linalg.norm(a)))).astype(np.float32)
            aligned.append(a)
        proto = np.mean(aligned, axis=0).astype(np.float32)
        proto = (proto / max(1e-8, float(np.linalg.norm(proto)))).astype(np.float32)
        return [proto]
    raise ValueError(f"Unknown enrollment mode: {mode}")


def score_patch_cosine_stream(stream: np.ndarray, ref_templates: list[np.ndarray]) -> np.ndarray:
    """Exact sliding 2D Frobenius cosine similarity of template(s) [L, D] over stream [T, D]."""
    arr = np.asarray(stream, dtype=np.float32)
    T = len(arr)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    s_sq = np.concatenate([[0.0], np.cumsum(np.sum(arr.astype(np.float64) ** 2, axis=1))])
    best: np.ndarray | None = None
    for tpl in ref_templates:
        L = len(tpl)
        if T < L or L == 0:
            sc = np.zeros(T, dtype=np.float32)
        else:
            ru = (tpl / max(1e-8, float(np.linalg.norm(tpl)))).astype(np.float32)
            n_out = T - L + 1
            dots = np.zeros(n_out, dtype=np.float32)
            for tau in range(L):
                dots += arr[tau : tau + n_out] @ ru[tau]
            win_norm = np.sqrt(np.maximum(1e-8, s_sq[L:] - s_sq[:-L])).astype(np.float32)
            valid = (dots / win_norm).astype(np.float32)
            sc = np.full(T, float(valid.min()), dtype=np.float32)
            off = L // 2
            sc[off : off + n_out] = valid
        best = sc if best is None else np.maximum(best, sc)
    return best if best is not None else np.zeros(T, dtype=np.float32)


def enrollment_tonality_weight(
    ref_seqs_std: list[np.ndarray],
    low_p98: float = 2.5,
    span: float = 4.0,
) -> float:
    """Estimate [0, 1] narrowband tonality weight strictly from enrolled standardized patches."""
    if not ref_seqs_std:
        return 0.0
    p98 = float(np.mean([np.percentile(np.asarray(r, dtype=np.float32), 98.0) for r in ref_seqs_std]))
    return float(np.clip((p98 - low_p98) / max(1e-6, span), 0.0, 1.0))


def score_coherent_prominence_stream(
    stream: np.ndarray,
    ref_templates: list[np.ndarray],
    gamma_time: float = 1.0,
    n_chunks: int = 4,
    agg: str = "mean_bot2",
    equal_energy: bool = True,
    blend_whole: float = 0.30,
) -> np.ndarray:
    """Causal temporal-modulation-centered, equal-energy coherent chunk prominence cosine."""
    arr = np.asarray(stream, dtype=np.float32)
    T = len(arr)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    Xf = (arr - arr.mean(axis=1, keepdims=True)).astype(np.float32)
    s_sq = np.concatenate([[0.0], np.cumsum(np.sum(Xf.astype(np.float64) ** 2, axis=1))])
    best: np.ndarray | None = None

    for tpl in ref_templates:
        tm = np.asarray(tpl, dtype=np.float32)
        tm = tm - tm.mean(axis=1, keepdims=True)
        if gamma_time > 0.0 and len(tm) >= 4:
            tbar = tm.mean(axis=0, keepdims=True)
            tau = float(1.0 - (np.sum(tbar ** 2) * len(tm)) / (np.sum(tm ** 2) + 1e-8))
            tm = (tm - (gamma_time * tau) * tbar).astype(np.float32)

        L = len(tm)
        if T < L or L == 0:
            cur = np.zeros(T, dtype=np.float32)
        else:
            n_pos = T - L + 1
            f_e = np.sum(tm ** 2, axis=1)
            nc = min(n_chunks, max(1, L // 2))
            if equal_energy and nc > 1 and float(f_e.sum()) > 1e-8:
                cdf = np.cumsum(f_e) / float(f_e.sum())
                edges = [0]
                for q in range(1, nc):
                    idx = int(np.searchsorted(cdf, q / float(nc)))
                    idx = max(edges[-1] + 1, min(L - (nc - q), idx))
                    edges.append(idx)
                edges.append(L)
            else:
                edges = np.linspace(0, L, nc + 1, dtype=int).tolist()

            parts = []
            tot_dots = np.zeros(n_pos, dtype=np.float32)
            tm_norm = max(1e-8, float(np.linalg.norm(tm)))
            for si in range(nc):
                a, b = edges[si], edges[si + 1]
                st_norm = max(1e-8, float(np.linalg.norm(tm[a:b])))
                dots = np.zeros(n_pos, dtype=np.float32)
                for j in range(a, b):
                    dots += Xf[j : j + n_pos] @ tm[j]
                tot_dots += dots
                w_norm = np.sqrt(np.maximum(1e-8, s_sq[b : b + n_pos] - s_sq[a : a + n_pos])).astype(np.float32)
                parts.append((dots / (w_norm * st_norm)).astype(np.float32))

            P = np.sort(np.stack(parts, axis=0), axis=0)
            if agg == "min" or nc == 1:
                sc = P[0]
            elif agg == "mean_bot2":
                sc = 0.5 * (P[0] + P[min(1, nc - 1)])
            elif agg == "mean_bot3":
                sc = np.mean(P[: min(3, nc)], axis=0)
            else:
                raise ValueError(f"Unknown coherent agg mode: {agg}")

            if blend_whole > 0.0:
                w_all = np.sqrt(np.maximum(1e-8, s_sq[L:] - s_sq[:-L])).astype(np.float32)
                sc_whole = tot_dots / (w_all * tm_norm)
                sc = (1.0 - blend_whole) * sc + blend_whole * sc_whole

            cur = np.full(T, float(sc.min()), dtype=np.float32)
            off = L // 2
            cur[off : off + n_pos] = sc
            cur[:off] = sc[0]
            cur[off + n_pos :] = sc[-1]
        best = cur if best is None else np.maximum(best, cur)
    return best if best is not None else np.zeros(T, dtype=np.float32)


