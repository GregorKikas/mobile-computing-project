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
