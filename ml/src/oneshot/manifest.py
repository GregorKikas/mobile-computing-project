"""Acoustic audit, verified ground-truth event localization, and diagnostic plots for both iPhone 15 Pro sessions.

NOTE: Door-specific frequencies (2584/4177/3467/5211 Hz lock, 4048/4307 Hz unlock, 2390 Hz pre-beeps)
are used ONLY here to build verified human-audit event spans (like annotation). They are NEVER used
inside any detector, encoder, or matcher in encoders.py / matchers.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

from src.oneshot.audio_utils import (
    count_leading_zeros,
    load_wav,
    slice_seconds,
    trim_clip,
)
from src.preprocessing.features import log_mel
from src.preprocessing.onset import detect_onsets

S1_ROOT = Path("dataset/exports/door-audio-2026-12-07")
S2_ROOT = Path("dataset/exports/hand-pocket-audio-2026-12-07")
OUT_DIR = Path("reports/oneshot")

POCKET_TRIM_START_S = 4.5
POCKET_TRIM_END_S = 3.5


def _whitened_narrowband(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, Z = stft(x, fs=sr, nperseg=1024, noverlap=1024 - 220)
    P = 10.0 * np.log10(np.abs(Z) ** 2 + 1e-12)
    mask = (f >= 1500.0) & (f <= 6500.0)
    fm = f[mask]
    Pm = P[mask]
    W = Pm - np.median(Pm, axis=1, keepdims=True)
    N = W - np.median(W, axis=0, keepdims=True)
    return fm, t, N


def _best_span(scores: np.ndarray, t: np.ndarray, span_s: float) -> tuple[float, float, float]:
    dt = float(t[1] - t[0])
    win_f = max(1, int(round(span_s / dt)))
    cs = np.convolve(scores, np.ones(win_f) / win_f, mode="valid")
    i0 = int(np.argmax(cs))
    return float(t[i0]), float(t[i0] + span_s), float(cs[i0])


def _mechanical_span(x: np.ndarray, sr: int, min_dur_s: float = 0.6) -> tuple[float, float, float]:
    hop = int(0.05 * sr)
    rms = np.array(
        [20.0 * np.log10(np.sqrt(np.mean(x[i : i + hop] ** 2)) + 1e-12) for i in range(0, len(x) - hop + 1, hop)]
    )
    med = float(np.median(rms))
    active = np.where(rms > med + 6.0)[0]
    if len(active) == 0:
        peak_i = int(np.argmax(rms))
        t0 = max(0.0, peak_i * 0.05 - 0.25)
        t1 = min(len(x) / sr, t0 + min_dur_s)
        return t0, t1, float(rms[peak_i] - med)
    # Cluster active 50ms bins with gap <= 0.45s, pick cluster with highest total excess energy
    clusters = [[int(active[0]), int(active[0])]]
    for idx in active[1:]:
        if (int(idx) - clusters[-1][1]) * 0.05 <= 0.45:
            clusters[-1][1] = int(idx)
        else:
            clusters.append([int(idx), int(idx)])
    best_c = max(clusters, key=lambda c: float(np.sum(np.maximum(0.0, rms[c[0] : c[1] + 1] - med))))
    t0 = max(0.0, best_c[0] * 0.05 - 0.15)
    t1 = min(len(x) / sr, (best_c[1] + 1) * 0.05 + 0.15)
    if t1 - t0 < min_dur_s:
        pad = 0.5 * (min_dur_s - (t1 - t0))
        t0 = max(0.0, t0 - pad)
        t1 = min(len(x) / sr, t1 + pad)
    return float(t0), float(t1), float(np.max(rms[best_c[0] : best_c[1] + 1]) - med)


def _onset_diagnostic(x16: np.ndarray, lz_samples_16k: int) -> dict:
    raw_onsets = detect_onsets(x16)
    trimmed = x16[lz_samples_16k:]
    trim_onsets = detect_onsets(trimmed)
    return {
        "raw_onset_count": len(raw_onsets),
        "raw_first_onsets_s": [round(o / 16000.0, 3) for o in raw_onsets[:5]],
        "trimmed_onset_count": len(trim_onsets),
        "trimmed_first_onsets_s": [round(o / 16000.0, 3) for o in trim_onsets[:5]],
    }


def _rms_stats(x: np.ndarray, sr: int) -> dict:
    hop = sr // 4
    vals = [
        20.0 * np.log10(np.sqrt(np.mean(x[i : i + hop] ** 2)) + 1e-12)
        for i in range(0, max(hop, len(x) - hop + 1), hop)
    ]
    return {
        "peak_dbfs": round(float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12)), 2),
        "median_rms_dbfs": round(float(np.median(vals)), 2),
        "p95_rms_dbfs": round(float(np.percentile(vals, 95)), 2),
    }


def build_manifest(s1_root: Path = S1_ROOT, s2_root: Path = S2_ROOT, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict] = []

    # 1. Session 1: locking sound
    for p in sorted((s1_root / "locking sound").glob("*.wav")):
        x, sr = load_wav(p)
        x16, _ = load_wav(p, target_sr=16_000)
        lz = count_leading_zeros(x)
        lz16 = count_leading_zeros(x16)
        fm, t, N = _whitened_narrowband(x, sr)
        score = np.max(N[[np.argmin(np.abs(fm - tf)) for tf in (2584, 4177, 5211, 3467)]], axis=0)
        t0, t1, snr = _best_span(score, t, 0.55)
        assert snr >= 18.0 and (t1 - t0) >= 0.45, f"Unexpected low lock SNR in {p}: {snr}"
        clips.append(
            {
                "id": f"s1_lock_{p.stem}",
                "session": "session1_midnight",
                "category": "locking_sound",
                "target_type": "lock_melody",
                "position": "hand",
                "path": str(p),
                "sr": sr,
                "duration_s": round(len(x) / sr, 3),
                "leading_zeros_ms": round(lz / sr * 1000.0, 1),
                "spans": {"lock_melody": [round(t0, 3), round(t1, 3)]},
                "snr_db": round(snr, 2),
                "stats": _rms_stats(x, sr),
                "onset_diag": _onset_diagnostic(x16, lz16),
            }
        )

    # 2. Session 1: opening the door
    for p in sorted((s1_root / "opening the door").glob("*.wav")):
        x, sr = load_wav(p)
        x16, _ = load_wav(p, target_sr=16_000)
        lz = count_leading_zeros(x)
        lz16 = count_leading_zeros(x16)
        fm, t, N = _whitened_narrowband(x, sr)
        score_u = np.max(N[[np.argmin(np.abs(fm - tf)) for tf in (4048, 4307)]], axis=0)
        u0, u1, snr = _best_span(score_u, t, 0.50)
        assert snr >= 8.0, f"Unexpected low unlock SNR in {p}: {snr}"
        clips.append(
            {
                "id": f"s1_open_{p.stem}",
                "session": "session1_midnight",
                "category": "opening_the_door",
                "target_type": "unlock_melody",
                "position": "hand",
                "path": str(p),
                "sr": sr,
                "duration_s": round(len(x) / sr, 3),
                "leading_zeros_ms": round(lz / sr * 1000.0, 1),
                "spans": {"unlock_melody": [round(u0, 3), round(u1, 3)]},
                "snr_db": round(snr, 2),
                "stats": _rms_stats(x, sr),
                "onset_diag": _onset_diagnostic(x16, lz16),
            }
        )

    # 3. Session 1: door sounds (mechanical)
    for p in sorted((s1_root / "door sounds").glob("*.wav")):
        x, sr = load_wav(p)
        x16, _ = load_wav(p, target_sr=16_000)
        lz = count_leading_zeros(x)
        lz16 = count_leading_zeros(x16)
        d0, d1, exc = _mechanical_span(x, sr, min_dur_s=0.8)
        note = "contains stray 4867 Hz beep around 3.2s" if p.stem == "20261207-002654" else None
        clips.append(
            {
                "id": f"s1_door_{p.stem}",
                "session": "session1_midnight",
                "category": "door_sounds",
                "target_type": "mechanical_door",
                "position": "hand",
                "path": str(p),
                "sr": sr,
                "duration_s": round(len(x) / sr, 3),
                "leading_zeros_ms": round(lz / sr * 1000.0, 1),
                "spans": {"mechanical_door": [round(d0, 3), round(d1, 3)]},
                "snr_db": round(exc, 2),
                "note": note,
                "stats": _rms_stats(x, sr),
                "onset_diag": _onset_diagnostic(x16, lz16),
            }
        )

    # 4. Session 2: in hand and in pocket
    for sub, cat, pos in [("in hand", "s2_in_hand", "hand"), ("in pocket", "s2_in_pocket", "pocket")]:
        for p in sorted((s2_root / sub).glob("*.wav")):
            x, sr = load_wav(p)
            x16, _ = load_wav(p, target_sr=16_000)
            lz = count_leading_zeros(x)
            lz16 = count_leading_zeros(x16)
            fm, t, N = _whitened_narrowband(x, sr)
            b2390 = np.argmin(np.abs(fm - 2390))
            b_times = t[N[b2390] > 14.0]
            t_beep2 = None
            for bt in b_times:
                if np.any((b_times >= bt - 0.50) & (b_times <= bt - 0.20)):
                    t_beep2 = float(bt)
            assert t_beep2 is not None, f"Could not find 2390Hz double-beep in {p}"
            t_beep1 = float(b_times[b_times <= t_beep2 - 0.20][-1])
            win = (t >= t_beep2 + 1.5) & (t <= t_beep2 + 2.8)
            tw = t[win]
            score_l = np.max(N[[np.argmin(np.abs(fm - tf)) for tf in (2584, 4177, 5211, 3467)]][:, win], axis=0)
            l0, l1, l_snr = _best_span(score_l, tw, 0.55)
            # Also locate double-beep span [t_beep1 - 0.15, t_beep2 + 0.15]
            bb0 = max(0.0, t_beep1 - 0.12)
            bb1 = min(len(x) / sr, t_beep2 + 0.12)
            spans = {
                "lock_melody": [round(l0, 3), round(l1, 3)],
                "double_beep": [round(bb0, 3), round(bb1, 3)],
            }
            trimmed_spans = None
            trimmed_dur = None
            if pos == "pocket":
                xt = trim_clip(x, sr, POCKET_TRIM_START_S, POCKET_TRIM_END_S)
                trimmed_dur = round(len(xt) / sr, 3)
                tl0 = round(l0 - POCKET_TRIM_START_S, 3)
                tl1 = round(l1 - POCKET_TRIM_START_S, 3)
                tb0 = round(bb0 - POCKET_TRIM_START_S, 3)
                tb1 = round(bb1 - POCKET_TRIM_START_S, 3)
                assert tb0 >= 0.5 and tl1 <= trimmed_dur - 0.5, f"Trimmed pocket bounds violated in {p}"
                trimmed_spans = {"lock_melody": [tl0, tl1], "double_beep": [tb0, tb1]}
            clips.append(
                {
                    "id": f"s2_{pos}_{p.stem}",
                    "session": "session2_daytime",
                    "category": cat,
                    "target_type": "lock_melody",
                    "position": pos,
                    "path": str(p),
                    "sr": sr,
                    "duration_s": round(len(x) / sr, 3),
                    "trimmed_duration_s": trimmed_dur,
                    "trim_s": [POCKET_TRIM_START_S, POCKET_TRIM_END_S] if pos == "pocket" else None,
                    "leading_zeros_ms": round(lz / sr * 1000.0, 1),
                    "spans": spans,
                    "trimmed_spans": trimmed_spans,
                    "snr_db": round(l_snr, 2),
                    "stats": _rms_stats(x, sr),
                    "onset_diag": _onset_diagnostic(x16, lz16),
                }
            )

    # 5. Background noise across both sessions
    backgrounds = []
    for session_name, root in [("session1_midnight", s1_root), ("session2_daytime", s2_root)]:
        for p in sorted((root / "background noise").glob("*.wav")):
            x, sr = load_wav(p)
            lz = count_leading_zeros(x)
            backgrounds.append(
                {
                    "id": f"{session_name}_bg_{p.stem}",
                    "session": session_name,
                    "path": str(p),
                    "sr": sr,
                    "duration_s": round(len(x) / sr, 3),
                    "leading_zeros_ms": round(lz / sr * 1000.0, 1),
                    "stats": _rms_stats(x, sr),
                }
            )

    # 6. Measure real physical pocket vs hand spectral attenuation during lock melody (Session 2)
    hand_specs, pocket_specs = [], []
    freqs_ref = None
    for c in clips:
        if c["session"] != "session2_daytime":
            continue
        x16, _ = load_wav(c["path"], target_sr=16_000)
        l0, l1 = c["spans"]["lock_melody"]
        seg = slice_seconds(x16, 16_000, l0, l1)
        f, _, Z = stft(seg, fs=16_000, nperseg=512, noverlap=256)
        freqs_ref = f
        psd = 10.0 * np.log10(np.mean(np.abs(Z) ** 2, axis=1) + 1e-12)
        if c["position"] == "hand":
            hand_specs.append(psd)
        else:
            pocket_specs.append(psd)
    hand_mean = np.mean(hand_specs, axis=0)
    pocket_mean = np.mean(pocket_specs, axis=0)
    diff_db = pocket_mean - hand_mean
    bands = [(100, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6500)]
    pocket_attenuation = {}
    for lo, hi in bands:
        m = (freqs_ref >= lo) & (freqs_ref < hi)
        pocket_attenuation[f"{lo}-{hi}Hz_delta_db"] = round(float(np.mean(diff_db[m])), 2)

    s1_bg_min = sum(b["duration_s"] for b in backgrounds if b["session"] == "session1_midnight") / 60.0
    s2_bg_min = sum(b["duration_s"] for b in backgrounds if b["session"] == "session2_daytime") / 60.0
    manifest = {
        "device_note": "Recorded on iPhone 15 Pro (22,050 Hz mono PCM-16 WAV; ~143-194 ms leading digital zeros).",
        "pocket_trim_policy": f"Uniform deterministic trim of first {POCKET_TRIM_START_S}s and last {POCKET_TRIM_END_S}s on in_pocket clips to remove phone placement/removal fabric noise.",
        "summary": {
            "total_foreground_clips": len(clips),
            "total_background_files": len(backgrounds),
            "s1_bg_minutes": round(s1_bg_min, 2),
            "s2_bg_minutes": round(s2_bg_min, 2),
            "total_bg_minutes": round(s1_bg_min + s2_bg_min, 2),
        },
        "pocket_vs_hand_attenuation_db": pocket_attenuation,
        "clips": clips,
        "backgrounds": backgrounds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _plot_fig1(manifest, freqs_ref, hand_mean, pocket_mean, out_dir / "fig1_dataset_spectrograms.png")
    return manifest


def _plot_fig1(manifest: dict, freqs: np.ndarray, hand_psd: np.ndarray, pocket_psd: np.ndarray, path: Path) -> None:
    clips_by_cat = {}
    for c in manifest["clips"]:
        clips_by_cat.setdefault(c["category"], []).append(c)

    picks = [
        ("locking_sound", "S1: Lock Melody (Midnight, Hand)", "lock_melody", [6.0, 11.5]),
        ("opening_the_door", "S1: Opening + Keypad + Unlock", "unlock_melody", [2.0, 7.5]),
        ("door_sounds", "S1: Mechanical Door Sound", "mechanical_door", [0.5, 9.5]),
        ("s2_in_hand", "S2: Departure Sequence (Daytime, Hand)", "lock_melody", [4.5, 11.0]),
        ("s2_in_pocket", "S2: Departure Sequence (Daytime, Pocket)", "lock_melody", [0.0, 19.3]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    axes_flat = axes.ravel()

    mel_hz = np.linspace(0, 8000, 65)
    for ax, (cat, title, span_key, xlim) in zip(axes_flat[:5], picks):
        c = clips_by_cat[cat][0]
        x16, _ = load_wav(c["path"], target_sr=16_000)
        lm = log_mel(x16).T  # [64, T]
        dur = len(x16) / 16_000.0
        ax.imshow(lm, origin="lower", aspect="auto", extent=[0, dur, 0, 64], cmap="magma", vmin=-11, vmax=1.5)
        s0, s1 = c["spans"][span_key]
        ax.axvspan(s0, s1, color="cyan", alpha=0.22, label=f"{span_key} [{s0:.1f}–{s1:.1f}s]")
        if "double_beep" in c["spans"]:
            b0, b1 = c["spans"]["double_beep"]
            ax.axvspan(b0, b1, color="lime", alpha=0.20, label=f"2390Hz beeps [{b0:.1f}–{b1:.1f}s]")
        if cat == "s2_in_pocket":
            ax.axvline(POCKET_TRIM_START_S, color="white", ls="--", lw=1.4, label=f"trim {POCKET_TRIM_START_S}s / -{POCKET_TRIM_END_S}s")
            ax.axvline(dur - POCKET_TRIM_END_S, color="white", ls="--", lw=1.4)
        ax.set_xlim(xlim[0], min(xlim[1], dur))
        ax.set_yticks([0, 16, 32, 48, 63])
        ax.set_yticklabels(["0", "0.8k", "2.1k", "4.3k", "8.0k"])
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mel band (~Hz)")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.8)

    ax5 = axes_flat[5]
    m = freqs >= 80
    ax5.plot(freqs[m] / 1000.0, hand_psd[m], label="S2 In-Hand lock (mean of 5)", lw=2.0, color="#1f77b4")
    ax5.plot(freqs[m] / 1000.0, pocket_psd[m], label="S2 In-Pocket lock (mean of 5)", lw=2.0, color="#d62728")
    ax5.fill_between(freqs[m] / 1000.0, pocket_psd[m], hand_psd[m], color="#ff9896", alpha=0.35, label="Pocket attenuation")
    ax5.set_title("Real Pocket vs Hand Spectrum (Lock Span)", fontsize=10, fontweight="bold")
    ax5.set_xlabel("Frequency (kHz)")
    ax5.set_ylabel("Mean PSD (dB)")
    ax5.set_xlim(0.1, 7.5)
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=8)

    fig.suptitle("HearDeLock One-Shot Audio Audit: Midnight + Daytime Hand/Pocket Sessions (iPhone 15 Pro)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    m = build_manifest()
    print("Manifest summary:", json.dumps(m["summary"], indent=2))
    print("Real pocket vs hand attenuation (dB):", json.dumps(m["pocket_vs_hand_attenuation_db"], indent=2))
    raw_ons = [c["onset_diag"]["raw_onset_count"] for c in m["clips"]]
    trm_ons = [c["onset_diag"]["trimmed_onset_count"] for c in m["clips"]]
    print(f"OnsetGate diagnostic across 35 clips: raw mean={np.mean(raw_ons):.1f} onsets, leading-zero-trimmed mean={np.mean(trm_ons):.1f} onsets")
