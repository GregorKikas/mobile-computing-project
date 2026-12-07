"""Unit tests for the one-shot metric learning and audio enrollment modules."""
from __future__ import annotations

import numpy as np
import pytest

from src.oneshot.audio_utils import count_leading_zeros, resample_audio, sim_pitch_shift, trim_clip
from src.oneshot.matchers import (
    build_constellation_hashes,
    calibrate_threshold,
    center_and_normalize,
    detect_events,
    enroll_constellation,
    enroll_sequences,
    enroll_vectors,
    extract_chroma_stream,
    extract_constellation_peaks,
    score_chroma_dtw,
    score_constellation,
    score_sequence_stream,
    score_vector_stream,
    summarize_binary_scores,
)


def _synth_melody(sr: int = 16_000, freqs=(1200.0, 1600.0, 2000.0), note_s: float = 0.2) -> np.ndarray:
    parts = []
    for f in freqs:
        t = np.arange(int(note_s * sr)) / float(sr)
        env = np.hanning(len(t))
        parts.append((0.4 * env * np.sin(2.0 * np.pi * f * t)).astype(np.float32))
    return np.concatenate(parts)


def test_leading_zeros_trim_and_resample():
    x = np.concatenate([np.zeros(2205, np.float32), np.ones(22050, np.float32) * 0.5])
    assert count_leading_zeros(x) == 2205
    xt = trim_clip(x, 22050, start_s=0.2, end_s=0.1)
    assert len(xt) == len(x) - int(round(0.3 * 22050))
    y16 = resample_audio(x, 22050, 16000)
    assert abs(len(y16) - int(round(len(x) * 16000 / 22050))) <= 2


def test_constellation_matches_shifted_melody_and_rejects_noise():
    rng = np.random.default_rng(7)
    sr = 16_000
    mel = _synth_melody(sr=sr, freqs=(1400.0, 2100.0, 2800.0), note_s=0.18)
    ref_peaks, ref_t = extract_constellation_peaks(mel, sr=sr)
    banks = enroll_constellation([(ref_peaks, len(ref_t))])

    stream = np.concatenate([
        rng.standard_normal(sr * 2).astype(np.float32) * 0.005,
        mel,
        rng.standard_normal(sr * 2).astype(np.float32) * 0.005,
    ])
    st_peaks, st_t = extract_constellation_peaks(stream, sr=sr)
    scores = score_constellation(build_constellation_hashes(st_peaks), len(st_t), banks)

    noise_only = rng.standard_normal(sr * 3).astype(np.float32) * 0.01
    n_peaks, n_t = extract_constellation_peaks(noise_only, sr=sr)
    n_scores = score_constellation(build_constellation_hashes(n_peaks), len(n_t), banks)

    assert scores.max() > 0.35
    assert scores.max() > n_scores.max() + 0.25
    assert 1.9 <= float(st_t[int(np.argmax(scores))]) <= 2.7


def test_shift_invariant_chroma_dtw_handles_pitch_shift():
    sr = 16_000
    mel = _synth_melody(sr=sr, freqs=(1000.0, 1335.0, 1500.0), note_s=0.20)
    mel_shifted = sim_pitch_shift(mel, sr, n_steps=3.0)
    stream = np.concatenate([np.zeros(sr, np.float32), mel_shifted, np.zeros(sr, np.float32)])

    c_ref = extract_chroma_stream(mel, sr=sr)
    c_str = extract_chroma_stream(stream, sr=sr)
    sc_fixed = score_chroma_dtw(c_str, [c_ref], shift_invariant=False)
    sc_shift = score_chroma_dtw(c_str, [c_ref], shift_invariant=True)

    assert sc_shift.max() > 0.75
    assert sc_shift.max() > sc_fixed.max() + 0.15


def test_prototype_centering_and_sequence_scoring():
    rng = np.random.default_rng(11)
    bg = rng.standard_normal((100, 16)).astype(np.float32) * 0.1 + 5.0  # strong constant bias
    bg_mean = bg.mean(axis=0)
    signal = np.zeros(16, dtype=np.float32)
    signal[3] = 2.0
    ref1 = bg_mean + signal
    ref2 = bg_mean + signal * 0.9

    proto_mean = enroll_vectors([ref1, ref2], mode="mean", bg_mean=bg_mean)
    assert proto_mean.shape == (1, 16)
    stream = np.vstack([bg, ref1[None, :], bg])
    scores = score_vector_stream(stream, proto_mean, bg_mean=bg_mean)
    assert float(scores[100]) > 0.95
    assert float(np.median(scores[:100])) < 0.3

    seq_ref = enroll_sequences([np.vstack([ref1, ref2])], mode="mean", bg_mean=bg_mean)
    seq_stream = np.vstack([bg, ref1[None, :], ref2[None, :], bg])
    seq_scores = score_sequence_stream(seq_stream, seq_ref, metric="cosine_slide", bg_mean=bg_mean)
    assert len(seq_scores) == len(seq_stream)
    assert float(seq_scores.max()) > 0.9


def test_calibration_nms_and_summary():
    bg_scores = np.linspace(-0.1, 0.1, 600, dtype=np.float32)
    th = calibrate_threshold(bg_scores, method="std_k", k=4.5)
    assert th > 0.2
    times = np.arange(100, dtype=np.float32) * 0.1
    sc = np.zeros(100, dtype=np.float32)
    sc[20] = 0.9; sc[22] = 0.85  # within 1.5s refractory -> should collapse to 1 peak
    sc[60] = 0.8
    events = detect_events(times, sc, th, refractory_s=1.5)
    assert len(events) == 2
    assert events[0][0] == pytest.approx(2.0, abs=1e-4)

    summ = summarize_binary_scores([0.9, 0.85], [0.2], [0.1, 0.15], [bg_scores], [np.arange(600) * 0.5], 5.0, th)
    assert summ["roc_auc"] == 1.0 and summ["recall"] == 1.0 and summ["bg_fa_count"] == 0
    assert summ["bg_fa_per_h_95_upper"] > 0.0


def test_esc50_curated_subset_selection():
    from src.oneshot.public_benchmark import DISTRACTOR_CLASSES, TARGET_CLASSES, select_curated_subset
    rows = []
    for cat in TARGET_CLASSES + DISTRACTOR_CLASSES + ["dog", "rain"]:
        for i in range(40):
            rows.append({"filename": f"1-{i:04d}-A-0.wav", "category": cat, "src_file": str(i)})
    sub = select_curated_subset(rows)
    assert len(sub) == 4 * 40 + 8 * 10 == 240
    assert all(r["category"] in TARGET_CLASSES + DISTRACTOR_CLASSES for r in sub)


def test_yamnet_keras_backbone_parity():
    from pathlib import Path
    from src.oneshot.yamnet_tflite import build_yamnet_keras_backbone, verify_parity
    p = Path("dataset/exports/door-audio-2026-12-07/locking sound")
    wavs = sorted(p.glob("*.wav"))[:1]
    if not wavs:
        pytest.skip("Door audio export not present")
    keras_m, hub_m = build_yamnet_keras_backbone(bn_eps=1e-4)
    res = verify_parity(keras_m, hub_m, [str(wavs[0])])
    assert res["max_abs_diff"] < 1e-4
    assert res["min_cosine_sim"] > 0.99999


def test_frontend_strict_causality_and_range():
    from src.oneshot.frontend import apply_frontend, extract_pcen_stream

    sr = 16_000
    rng = np.random.default_rng(7)
    x1 = (rng.standard_normal(sr * 6) * 2e-3).astype(np.float32)
    x1[: int(0.18 * sr)] = 0.0  # Simulate leading zero header
    x2 = x1.copy()
    x2[int(4.2 * sr) :] += 0.5  # Large future perturbation after 4.2 s

    n_safe = int(3.5 * sr)
    for fe in ("hp200", "hp500", "wiener_causal", "whiten_causal", "prom_wave"):
        y1 = apply_frontend(x1, fe, sr=sr)
        y2 = apply_frontend(x2, fe, sr=sr)
        assert y1.shape == x1.shape and y2.shape == x2.shape
        assert np.all(np.isfinite(y1)) and np.all(np.abs(y1) <= 1.0)
        assert np.max(np.abs(y1[:n_safe] - y2[:n_safe])) == 0.0

    from src.oneshot.frontend import extract_prominence_stream

    for extractor, key in ((extract_pcen_stream, "pcen"), (extract_prominence_stream, "prom")):
        f1 = extractor(x1, sr=sr)
        f2 = extractor(x2, sr=sr)
        mask = f1["t"] < 3.5
        assert np.all(np.isfinite(f1[key]))
        assert np.max(np.abs(f1[key][mask] - f2[key][mask])) == 0.0


def test_frontend_improves_snr_under_lowfreq_rumble():
    from src.oneshot.frontend import apply_frontend

    sr = 16_000
    dur_s = 8.0
    t = np.arange(int(dur_s * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(11)
    # Generic stationary low-frequency rumble (90 Hz + 170 Hz) + broadband floor
    rumble = 0.12 * np.sin(2 * np.pi * 90.0 * t) + 0.08 * np.sin(2 * np.pi * 170.0 * t) + 0.002 * rng.standard_normal(len(t)).astype(np.float32)
    sig = rumble.copy()
    # Generic broadband transient burst at t = 5.0..5.5 s
    burst_m = (t >= 5.0) & (t < 5.5)
    tb = t[burst_m] - 5.0
    sig[burst_m] += 0.03 * np.sin(2 * np.pi * (1600.0 + 1400.0 * tb) * tb)

    def _snr_db(y: np.ndarray) -> float:
        p_sig = float(np.mean(y[(t >= 5.0) & (t < 5.5)] ** 2))
        p_bg = float(np.mean(y[(t >= 1.0) & (t < 4.5)] ** 2)) + 1e-12
        return 10.0 * float(np.log10(max(1e-12, p_sig - p_bg) / p_bg))

    snr_raw = _snr_db(sig)
    for fe in ("hp500", "wiener_causal", "whiten_causal"):
        y_fe = apply_frontend(sig, fe, sr=sr)
        assert _snr_db(y_fe) > snr_raw + 3.0


def test_pcen_stream_shape_and_buried_chirp_detection():
    from src.oneshot.frontend import extract_pcen_stream
    from src.oneshot.matchers import enroll_sequences, score_sequence_stream

    sr = 16_000
    t = np.arange(int(6.0 * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(19)
    x = 0.10 * np.sin(2 * np.pi * 80.0 * t) + 0.002 * rng.standard_normal(len(t)).astype(np.float32)
    for onset in (1.2, 4.5):
        m = (t >= onset) & (t < onset + 0.4)
        tt = t[m] - onset
        x[m] += 0.04 * np.sin(2 * np.pi * (1500.0 + 2500.0 * tt) * tt)

    out = extract_pcen_stream(x, sr=sr)
    pcen, ts = out["pcen"], out["t"]
    assert pcen.ndim == 2 and pcen.shape[1] == 64 and len(ts) == pcen.shape[0]
    assert np.all(np.isfinite(pcen))

    ref = pcen[(ts >= 1.15) & (ts <= 1.65)]
    tpl = enroll_sequences([ref], mode="mean")
    sc = score_sequence_stream(pcen, tpl, metric="cosine_slide")
    peak_target = float(np.max(sc[(ts >= 4.2) & (ts <= 5.2)]))
    bg_med = float(np.median(sc[(ts >= 2.2) & (ts <= 3.8)]))
    assert peak_target > bg_med + 0.15


def test_prominence_tilt_invariance_and_buried_detection():
    from scipy.signal import butter, sosfilt
    from src.oneshot.frontend import (
        enroll_patch_templates,
        extract_prominence_stream,
        fit_standardizer,
        score_patch_cosine_stream,
    )

    sr = 16_000
    t = np.arange(int(7.0 * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(29)
    bg_clean = 0.002 * rng.standard_normal(len(t)).astype(np.float32)

    def _add_pattern(arr: np.ndarray, onset: float, gain: float) -> np.ndarray:
        out = arr.copy()
        m = (t >= onset) & (t < onset + 0.5)
        tt = t[m] - onset
        tone = np.where(tt < 0.25, np.sin(2 * np.pi * 1650.0 * tt), np.sin(2 * np.pi * 2450.0 * tt))
        out[m] += gain * tone.astype(np.float32)
        return out

    x_clean = _add_pattern(bg_clean, 1.2, 0.05)
    # Heavy low-frequency colored rumble + simulated pocket fabric low-pass attenuation (1st-order @ 2.5 kHz)
    sos_lp = butter(1, 2500.0 / (0.5 * sr), btype="lowpass", output="sos")
    x_buried = _add_pattern(bg_clean, 4.8, 0.02)
    x_buried = sosfilt(sos_lp, x_buried).astype(np.float32)
    x_buried += 0.12 * np.sin(2 * np.pi * 85.0 * t) + 0.08 * np.sin(2 * np.pi * 165.0 * t)

    p_clean = extract_prominence_stream(x_clean, sr=sr)
    p_buried = extract_prominence_stream(x_buried, sr=sr)
    assert p_clean["prom"].ndim == 2 and p_clean["prom"].shape[1] == 128

    # Smooth tilt invariance: unit patch similarity of same clean pattern before vs after low-pass tilt > 0.90
    x_tilt = sosfilt(sos_lp, x_clean).astype(np.float32)
    p_tilt = extract_prominence_stream(x_tilt, sr=sr)
    m_ref = (p_clean["t"] >= 1.22) & (p_clean["t"] <= 1.68)
    v1 = p_clean["prom"][m_ref].ravel()
    v2 = p_tilt["prom"][m_ref].ravel()
    cos_tilt = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
    assert cos_tilt > 0.90

    # Detection under heavy colored rumble + tilt
    bg_region = p_clean["prom"][(p_clean["t"] >= 2.2) & (p_clean["t"] <= 4.0)]
    mu, sd = fit_standardizer([bg_region], min_std=0.05)
    ref_std = ((p_clean["prom"][m_ref] - mu) / sd).astype(np.float32)
    tpl = enroll_patch_templates([ref_std], mode="mean")
    sc = score_patch_cosine_stream(((p_buried["prom"] - mu) / sd).astype(np.float32), tpl)
    peak_buried = float(np.max(sc[(p_buried["t"] >= 4.5) & (p_buried["t"] <= 5.5)]))
    bg_med = float(np.median(sc[(p_buried["t"] >= 2.2) & (p_buried["t"] <= 4.0)]))
    assert peak_buried > bg_med + 0.25


def test_coherent_prominence_rejects_impulse_and_separates_tonality():
    from src.oneshot.frontend import (
        enroll_patch_templates,
        enrollment_tonality_weight,
        extract_prominence_stream,
        fit_standardizer,
        score_coherent_prominence_stream,
    )

    sr = 16_000
    t = np.arange(int(7.0 * sr), dtype=np.float32) / sr
    rng = np.random.default_rng(31)
    bg = 0.002 * rng.standard_normal(len(t)).astype(np.float32)

    # Tonal multi-step melody at t=1.0..1.5s and repeat at t=3.2..3.7s
    sig = bg.copy()
    for onset in (1.0, 3.2):
        m = (t >= onset) & (t < onset + 0.5)
        tt = t[m] - onset
        mel = np.where(
            tt < 0.25,
            np.sin(2 * np.pi * 1900.0 * tt) + 0.7 * np.sin(2 * np.pi * 3800.0 * tt),
            np.sin(2 * np.pi * 2700.0 * tt) + 0.7 * np.sin(2 * np.pi * 5400.0 * tt),
        )
        sig[m] += (0.04 * mel).astype(np.float32)
    # Single brief broadband click at t=5.0s (impulse) and broadband burst at t=5.8s
    m_imp = (t >= 5.0) & (t < 5.03)
    sig[m_imp] += (0.20 * rng.standard_normal(int(np.sum(m_imp)))).astype(np.float32)
    m_bb = (t >= 5.8) & (t < 6.3)
    sig[m_bb] += (0.04 * rng.standard_normal(int(np.sum(m_bb)))).astype(np.float32)

    pr = extract_prominence_stream(sig, sr=sr)
    bg_reg = pr["prom"][(pr["t"] >= 1.8) & (pr["t"] <= 2.8)]
    mu, sd = fit_standardizer([bg_reg], min_std=0.05)
    std_stream = ((pr["prom"] - mu) / sd).astype(np.float32)

    ref_tonal = std_stream[(pr["t"] >= 1.02) & (pr["t"] <= 1.48)]
    ref_broad = std_stream[(pr["t"] >= 5.82) & (pr["t"] <= 6.28)]
    assert enrollment_tonality_weight([ref_tonal]) > 0.5
    assert enrollment_tonality_weight([ref_broad]) < 0.2

    tpl = enroll_patch_templates([ref_tonal], mode="mean")
    sc = score_coherent_prominence_stream(std_stream, tpl)
    sc_repeat = float(np.max(sc[(pr["t"] >= 3.0) & (pr["t"] <= 3.9)]))
    sc_impulse = float(np.max(sc[(pr["t"] >= 4.7) & (pr["t"] <= 5.4)]))
    assert sc_repeat > sc_impulse + 0.20


def test_sym_depth_crossing_detector_catches_out_and_in():
    def _eval_sym_depth(dip: float, step: float, sym_th: float = 11.0, step_min: float = 1.5) -> str | None:
        rebound = dip + step
        sym_d = max(dip, rebound)
        if sym_d >= sym_th and abs(step) >= step_min:
            return "OUT" if step > 0 else "IN"
        return None

    assert _eval_sym_depth(dip=5.0, step=+8.0) == "OUT"
    assert _eval_sym_depth(dip=15.0, step=-3.0) == "IN"
    assert _eval_sym_depth(dip=6.0, step=0.0) is None
    assert _eval_sym_depth(dip=4.8, step=+4.7) is None  # ordinary walking rebound 9.5 < 11.0


def test_gravity_aligned_3d_mag_rotation_invariance():
    rng = np.random.default_rng(41)
    g = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    B = np.array([12.5, -31.0, -40.2], dtype=np.float64)

    def _proj(gv: np.ndarray, bv: np.ndarray) -> tuple[float, float]:
        ghat = gv / np.linalg.norm(gv)
        b_vert = float(np.dot(bv, ghat))
        b_horiz = float(np.linalg.norm(bv - b_vert * ghat))
        return b_vert, b_horiz

    v0, h0 = _proj(g, B)
    from scipy.spatial.transform import Rotation
    for _ in range(5):
        R = Rotation.random(random_state=rng).as_matrix()
        v1, h1 = _proj(R @ g, R @ B)
        assert abs(v1 - v0) < 1e-5
        assert abs(h1 - h0) < 1e-5


def test_hard_negative_margin_subtraction_improves_separation():
    # Positive target has high match to pos proto & low to neg proto; structured distractor matches both partially
    s_pos_target, s_neg_target = 0.85, 0.05
    s_pos_hneg, s_neg_hneg = 0.55, 0.70
    lam = 0.5
    m_raw = s_pos_target - s_pos_hneg
    m_adj = (s_pos_target - lam * max(0.0, s_neg_target)) - (s_pos_hneg - lam * max(0.0, s_neg_hneg))
    assert m_adj > m_raw + 0.25



