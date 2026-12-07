"""Experiment 10: Substantially Improving Apartment-Leaving Detection & False-Positive Reduction.

Part 10A — Tier-1 Apartment-Leaving & Crossing Detection:
  1. Shadow Deployment Replay (shadow_20261206_200015, 1.39 h, 26 lock melodies, 0.73 h ordinary):
     - Evaluates Existing MagneticFrame (E), Shadow MagneticStep (F), Union (E U F), and proposed
       Unified Symmetric-Depth Detector G1 (sym_depth = max(dip, rebound) >= 11.0 uT, |step| >= 1.5 uT)
       & Motion-Gated G2 across OUT departures, IN arrivals, and ordinary activity FA/h.
     - Computes exact lock-melody lead-time CDF and mic exposure savings (180 s -> 25 s -> 15 s).
  2. Multi-Sensor Feasibility Replay (session_20261205_222713 & 20261205_211122):
     - Causal Python replay of Barometer, Scalar MagneticFrame, StepCrossing, proposed SymDepth,
       Gravity-Aligned 3D Mag Decomposition (B_vert, B_horiz from 0.5 s LPF accel, ZERO gyro!),
       and Multi-Modal Fusion (GravityAligned3D + Accel Motion + Baro boost).
  3. Cross-Door 3D World-Frame & One-Shot Magnetic Signature Enrollment (4 SensorLogger traces):
     - Door 1 (Pixel) & Door 2 (iPhone, where scalar |B| < 4.7 uT fails completely).
     - Quantifies world-frame B_world = R(q) B_body variance reduction and One-Shot 3D Magnetic
       trajectory matching vs scalar |B| thresholds.

Part 10B — Tier-2 Audio False-Positive Reduction & System Compounding:
  - Evaluates teammate's official final_combined_E0 CNN on the exact final test split (11 locks +
    33.45 min negs from evaluation_history.json) + 59 Pixel hard negs + 240 ESC-50 clips (20.0 min):
    1. Temporal persistence (K=1/2/3 @ 0.25 s hop) & threshold tuning (T=0.5 vs 0.8) on E0.
    2. Two-Stage Audio Cascades:
       - Cascade A: E0 (T=0.5) fast gate -> Hybrid (AST + Prominence) NPU verifier.
       - Cascade B: Universal Door-Agnostic Prom_128m (<1 ms) gate -> AST/Hybrid NPU verifier
         (works on BOTH Door 1 AND Door 2!).
    3. Hard-Negative Prototype Margin Subtraction (S_lock - lambda * max(S_neg_proto)) across
       Door 1 Pixel & Door 2 User unlock/keypad/door hard negatives.
    4. End-to-End System Compounding Table (Tier-1 x Mic Window x Tier-2 -> False Alerts/Week & Mic-On Min/Day).

Outputs:
  - reports/oneshot/departure_fp_results.json
  - reports/oneshot/fig9_departure_and_fp_reduction.png
"""
from __future__ import annotations

import csv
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
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from src.oneshot.audio_utils import load_wav, trim_clip
from src.oneshot.frontend import (
    enroll_patch_templates,
    enrollment_tonality_weight,
    extract_prominence_stream,
    fit_standardizer,
    score_coherent_prominence_stream,
    score_patch_cosine_stream,
)
from src.oneshot.friend_benchmark import (
    CACHE_DIR as D1_CACHE,
    E0_DIR,
    FRIEND_ROOT,
    PKG_ROOT,
    _mad_threshold,
    load_clean_pixel_door1,
)
from src.oneshot.matchers import (
    calibrate_threshold,
    detect_events,
    enroll_sequences,
    score_sequence_stream,
    span_max_score,
)
from src.oneshot.public_benchmark import download_esc50_subset
from src.oneshot.run_experiments import _slice_stream
from src.preprocessing.features import SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from src.training.prepare import crop

ANNOT_DIR = PKG_ROOT / "annotations"
OUT_DIR = Path("reports/oneshot")


def _poisson_ub_rate(count: int, hours: float) -> float | None:
    if hours <= 0:
        return None
    u95 = 0.5 * float(chi2.ppf(0.95, 2 * (count + 1)))
    return round(u95 / hours, 2)


# ---------------------------------------------------------------------------
# PART 10A-1: Shadow Deployment Replay (shadow_20261206_200015)
# ---------------------------------------------------------------------------

def run_part10a_shadow() -> dict:
    shadow_csv = PKG_ROOT / "sensors/shadow_logs/shadow_20261206_200015/shadow_20261206_200015/shadow_log.csv"
    rows = list(csv.DictReader(shadow_csv.open(encoding="utf-8")))

    ord_wins: list[tuple[float, float]] = []
    ord_s = None
    sess_spans: list[tuple[float, float]] = []
    sess_s = None
    for r in rows:
        t = int(r["t_ns"]) / 1e9
        k = r["kind"]
        if k == "SHADOW_START":
            sess_s = t
        elif k == "SHADOW_STOP" and sess_s is not None:
            sess_spans.append((sess_s, t))
            sess_s = None
        elif k == "ORDINARY_START":
            ord_s = t
        elif k == "ORDINARY_END" and ord_s is not None:
            ord_wins.append((ord_s, t))
            ord_s = None

    melodies: list[float] = []
    manual_crossings: list[tuple[float, str]] = []
    existing_trigs: list[tuple[float, bool]] = []
    shadow_crossings: list[tuple[float, str, float, float, float, float, bool]] = []
    cands: list[tuple[float, str, str, float, float, float, float, bool]] = []

    for r in rows:
        t = int(r["t_ns"]) / 1e9
        k = r["kind"]
        is_ord = any(a <= t <= b for a, b in ord_wins)
        if k == "LOCK_MELODY":
            melodies.append(t)
        elif k == "MANUAL_CROSSING":
            manual_crossings.append((t, r["direction"]))
        elif k == "EXISTING_TRIGGER":
            existing_trigs.append((t, is_ord))
        elif k == "SHADOW_CROSSING":
            shadow_crossings.append((
                t, r["direction"], float(r["dip_ut"]), float(r["step_ut"]),
                float(r["last_ut"]), float(r["rebound_ut"]), is_ord
            ))
        if k in ("SHADOW_CROSSING", "SHADOW_REJECTED") and r["step_ut"]:
            cands.append((
                t, r["activity"], r["direction"], float(r["dip_ut"]), float(r["step_ut"]),
                float(r["last_ut"]), float(r["rebound_ut"]), is_ord
            ))

    ord_hours = sum(b - a for a, b in ord_wins) / 3600.0
    total_span_h = (sum(b - a for a, b in sess_spans) / 3600.0) if sess_spans else (
        (max(int(r["t_ns"]) for r in rows) - min(int(r["t_ns"]) for r in rows)) / 1e9 / 3600.0
    )

    # Pair melodies to closest preceding manual crossing (if within [-30, +5]s) to know OUT vs IN
    mel_dir = {}
    for mt in melodies:
        near_m = [(abs(mt - mct), d) for mct, d in manual_crossings if -20.0 <= mt - mct <= 25.0]
        mel_dir[mt] = min(near_m)[1] if near_m else "UNKNOWN"

    def _eval_trig_list(trig_events: list[tuple[float, str, bool]], label: str) -> dict:
        # trig_events: [(t, dir, is_ord), ...]
        ord_fas = sum(1 for _, _, io in trig_events if io)
        det_mels, det_out, det_in, leads = 0, 0, 0, []
        total_out = sum(1 for d in mel_dir.values() if d == "OUT")
        total_in = sum(1 for d in mel_dir.values() if d == "IN")
        for mt in melodies:
            hits = [te for te, _, _ in trig_events if 0.5 <= (mt - te) <= 22.0]
            if hits:
                det_mels += 1
                leads.append(mt - max(hits))
                if mel_dir[mt] == "OUT":
                    det_out += 1
                elif mel_dir[mt] == "IN":
                    det_in += 1
        # Unmatched non-ordinary triggers (> 25s away from any manual crossing & any melody)
        unmatched = sum(
            1 for te, _, io in trig_events
            if not io
            and all(abs(te - mt) > 25.0 for mt in melodies)
            and all(abs(te - mc) > 25.0 for mc, _ in manual_crossings)
        )
        return {
            "label": label,
            "total_activations": len(trig_events),
            "melodies_detected": det_mels,
            "total_melodies": len(melodies),
            "melody_recall": round(det_mels / max(1, len(melodies)), 4),
            "out_detected": det_out, "out_total": total_out,
            "in_detected": det_in, "in_total": total_in,
            "ordinary_fas": ord_fas,
            "ordinary_hours": round(ord_hours, 3),
            "ordinary_fa_per_h": round(ord_fas / ord_hours, 2) if ord_hours > 0 else 0.0,
            "ordinary_fa_per_h_95_upper": _poisson_ub_rate(ord_fas, ord_hours),
            "unmatched_non_ordinary": unmatched,
            "lead_times_s": {
                "n": len(leads),
                "min": round(min(leads), 2) if leads else None,
                "p50": round(float(np.median(leads)), 2) if leads else None,
                "p90": round(float(np.percentile(leads, 90)), 2) if leads else None,
                "max": round(max(leads), 2) if leads else None,
            },
        }

    # Baselines: E (existing), F (shadow), E U F (combined)
    e_trigs = [(t, "UNKNOWN", io) for t, io in existing_trigs]
    f_trigs = [(t, d, io) for t, d, _, _, _, _, io in shadow_crossings]
    # Deduplicated 15s union (exact Combined E U F rule from shadow_report)
    comb_raw = sorted([(t, d, io) for t, d, io in (e_trigs + f_trigs)], key=lambda x: x[0])
    comb_trigs = []
    for ev in comb_raw:
        if not comb_trigs or (ev[0] - comb_trigs[-1][0]) >= 15.0:
            comb_trigs.append(ev)

    # Proposed G1: Unified Symmetric Depth (max(dip, rebound) >= 11.0 uT, |step| >= 1.5 uT, persistent last)
    g1_trigs = []
    for t, act, dr, dip, step, last, reb, io in cands:
        sym_d = max(dip, reb)
        if sym_d >= 11.0 and abs(step) >= 1.5 and (last * step > 0) and abs(last) >= 0.75:
            d_est = "OUT" if step > 0 else "IN"
            g1_trigs.append((t, d_est, io))

    # Union G1 U E_deep (or check if E fired where G1 wasn't scored due to refractory; check union of G1 + safe E >= 15uT)
    g2_trigs = []
    for t, act, dr, dip, step, last, reb, io in cands:
        sym_d = max(dip, reb)
        has_walk = "walking" in act
        if sym_d >= 11.0 and abs(step) >= 1.5 and (last * step > 0) and abs(last) >= 0.75 and has_walk:
            g2_trigs.append((t, "OUT" if step > 0 else "IN", io))

    # G1 + G1_strict union (note: on shadow_log some IN crossings weren't scored as G1 because `dip_ut >= 15` triggered existing or wasn't logged differently; G1 includes all SHADOW_CROSSING + SHADOW_REJECTED!)
    out_summary = {
        "session_hours": round(total_span_h, 2),
        "ordinary_hours": round(ord_hours, 2),
        "existing_E": _eval_trig_list(e_trigs, "Existing MagneticFrame (dip>=8.5 uT)"),
        "shadow_F": _eval_trig_list(f_trigs, "Shadow StepCrossing (reb>=11.0, |step|>=3.0)"),
        "combined_E_union_F": _eval_trig_list(comb_trigs, "Combined E U F (15s dedup)"),
        "proposed_sym_depth_G1": _eval_trig_list(g1_trigs, "Proposed SymDepth G1 (max(dip,reb)>=11.0, |step|>=1.5)"),
        "proposed_sym_depth_walk_G2": _eval_trig_list(g2_trigs, "Proposed SymDepth+Walking G2"),
    }

    # Adaptive mic-window exposure calculation over all melodies detected by E U F or G1
    all_leads = []
    all_t = sorted({t for t, _, _ in (comb_trigs + g1_trigs)})
    for mt in melodies:
        hits = [te for te in all_t if 0.5 <= (mt - te) <= 22.0]
        if hits:
            all_leads.append(mt - max(hits))
    max_lead = max(all_leads) if all_leads else 10.0
    out_summary["adaptive_mic_window"] = {
        "lead_times_s_all_detected": {
            "n": len(all_leads),
            "min": round(min(all_leads), 2),
            "p50": round(float(np.median(all_leads)), 2),
            "p95": round(float(np.percentile(all_leads, 95)), 2),
            "max": round(max_lead, 2),
        },
        "window_180s_recall_retained": round(sum(1 for l in all_leads if l <= 180.0) / max(1, len(all_leads)), 4),
        "window_25s_recall_retained": round(sum(1 for l in all_leads if l <= 25.0) / max(1, len(all_leads)), 4),
        "window_15s_recall_retained": round(sum(1 for l in all_leads if l <= 15.0) / max(1, len(all_leads)), 4),
        "fp_exposure_reduction_180_to_25s": round(180.0 / 25.0, 2),
        "fp_exposure_reduction_180_to_15s": round(180.0 / 15.0, 2),
    }
    return out_summary


# ---------------------------------------------------------------------------
# PART 10A-2: Full Causal Multi-Sensor Feasibility Replay (20261205_222713 & 211122)
# ---------------------------------------------------------------------------

def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _replay_feasibility_session(sess_dir: Path) -> dict:
    rows = []
    t0_ns = None
    for ln in (sess_dir / "trace.csv").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or ln.startswith("t_ns") or not ln.strip():
            continue
        p = ln.split(",", 6)
        tns = int(p[0])
        if t0_ns is None:
            t0_ns = tns
        rows.append((tns, p[1], float(p[2]), float(p[3]), float(p[4]), float(p[5]), p[6] if len(p) > 6 else ""))

    phs = [((tns - t0_ns) / 1e9, lbl) for tns, k, _, _, _, _, lbl in rows if k == "PH"]
    stage_bounds: dict[str, tuple[float, float]] = {}
    for i in range(len(phs) - 1):
        stage_bounds[phs[i][1]] = (phs[i][0], phs[i + 1][0])

    # Load confident strict lock cycles & stage windows
    strict_locks = []
    ae_path = sess_dir / "acoustic_events.csv"
    if ae_path.exists():
        for r in csv.DictReader(ae_path.open(encoding="utf-8")):
            if r["type"] == "LOCK_SOUND" and float(r["confidence"]) >= 0.7:
                strict_locks.append((float(r["t_rel_s"]), int(r["cycle"]) if r["cycle"] else len(strict_locks) + 1))

    neg_stages = ("BASELINE", "WALKING", "STANDING_SITTING")
    neg_intervals = [stage_bounds[s] for s in neg_stages if s in stage_bounds]
    neg_min = sum(b - a for a, b in neg_intervals) / 60.0

    # Causal Detector States
    # 1. Existing MagneticFrameDetector (dip >= 8.5 uT) vs StepCrossing F (rebound >= 14.0, |step| >= 3.0)
    #    vs SymDepth G1 (max(dip, rebound) >= 11.0, |step| >= 1.5)
    class _FrameDet:
        def __init__(self, dip_th=8.5, sym_mode=False, sym_th=11.0, step_min=1.5, rebound_only=False):
            self.dip_th = dip_th; self.sym_mode = sym_mode; self.sym_th = sym_th
            self.step_min = step_min; self.rebound_only = rebound_only
            self.state = "IDLE"; self.hist = []; self.post = []; self.sm = None; self.last_t = 0
            self.ref = 0.0; self.d_start = 0.0; self.d_min = 0.0; self.d_end = 0.0; self.refrac_until = 0.0
            self.triggers: list[tuple[float, str]] = []

        def on_mag(self, t_s: float, val: float, allow_trigger: bool = True):
            dt = 0.0 if self.last_t == 0 else (t_s - self.last_t)
            self.last_t = t_s
            self.sm = val if self.sm is None else self.sm + min(1.0, dt / 0.2) * (val - self.sm)
            if self.state == "REFRAC" and t_s >= self.refrac_until:
                self.state = "IDLE"
            if self.state in ("IDLE", "REFRAC"):
                self.hist.append((t_s, self.sm))
                while len(self.hist) > 2 and (t_s - self.hist[0][0]) > 3.0:
                    self.hist.pop(0)
                if self.state == "IDLE" and len(self.hist) >= 10 and (t_s - self.hist[0][0]) >= 2.4:
                    self.ref = _median([v for _, v in self.hist])
                    th = 3.0 if self.sym_mode else self.dip_th
                    if self.ref - self.sm >= th:
                        self.d_start = t_s; self.d_min = self.sm; self.state = "DIP"
                        if (not self.sym_mode) and allow_trigger:
                            self.triggers.append((t_s, "UNK"))
            elif self.state == "DIP":
                self.d_min = min(self.d_min, self.sm)
                if self.sm >= self.ref - (self.ref - self.d_min) / 2.0:
                    dur = t_s - self.d_start
                    if dur >= 0.2:
                        self.d_end = t_s; self.post = []; self.state = "POST"
                    else:
                        self._refrac(t_s)
                elif (t_s - self.d_start) > 2.5:
                    self._refrac(t_s)
            elif self.state == "POST":
                post_lo = 1.0 if self.sym_mode else 0.0
                post_hi = 3.0 if self.sym_mode else 2.5
                if (t_s - self.d_end) >= post_lo:
                    self.post.append((t_s, self.sm))
                if (t_s - self.d_end) >= post_hi:
                    if self.sym_mode and len(self.post) >= 3:
                        lvl = _median([v for _, v in self.post])
                        tail = [v for ts, v in self.post if (t_s - ts) <= 0.5] or [self.post[-1][1]]
                        step = lvl - self.ref
                        last = _median(tail) - self.ref
                        dip = self.ref - self.d_min
                        reb = lvl - self.d_min
                        depth_score = reb if self.rebound_only else max(dip, reb)
                        if depth_score >= self.sym_th and abs(step) >= self.step_min and (last * step > 0) and abs(last) >= self.step_min / 2.0 and allow_trigger:
                            self.triggers.append((t_s, "OUT" if step > 0 else "IN"))
                    self._refrac(t_s)

        def _refrac(self, t_s: float):
            self.state = "REFRAC"; self.refrac_until = t_s + 4.0; self.hist.clear(); self.post.clear()

    # 2. Gravity-Aligned 2D Vector (B_vert, B_horiz) Symmetric Crossing Detector (ZERO gyroscope!)
    class _Grav3DDet:
        def __init__(self, excursion_th=11.0, step_min=1.5, motion_gate=True):
            self.excursion_th = excursion_th; self.step_min = step_min; self.motion_gate = motion_gate
            self.g_ema = None; self.last_ac_t = 0.0
            self.ac_hist: list[tuple[float, float]] = []
            self.bh_hist: list[tuple[float, float, float]] = []  # (t_s, b_vert, b_horiz)
            self.sm_v = None; self.sm_h = None; self.last_m_t = 0.0
            self.state = "IDLE"; self.ref_v = 0.0; self.ref_h = 0.0
            self.d_start = 0.0; self.peak_ex = 0.0; self.refrac_until = 0.0
            self.triggers: list[tuple[float, str]] = []
            self.steps_t: list[float] = []

        def on_step(self, t_s: float):
            self.steps_t.append(t_s)

        def on_accel(self, t_s: float, ax: float, ay: float, az: float):
            dt = 0.02 if self.last_ac_t == 0 else max(1e-3, t_s - self.last_ac_t)
            self.last_ac_t = t_s
            v = np.array([ax, ay, az], dtype=np.float64)
            alpha = min(1.0, dt / 0.5)
            self.g_ema = v.copy() if self.g_ema is None else self.g_ema + alpha * (v - self.g_ema)
            amag = float(np.linalg.norm(v))
            self.ac_hist.append((t_s, amag))
            while self.ac_hist and (t_s - self.ac_hist[0][0]) > 5.0:
                self.ac_hist.pop(0)

        def _is_active_motion(self, t_s: float) -> bool:
            recent_step = any(0.0 <= (t_s - st) <= 10.0 for st in self.steps_t[-10:])
            if recent_step:
                return True
            vals = [v for _, v in self.ac_hist]
            return len(vals) >= 20 and float(np.std(vals)) >= 0.25

        def on_mag(self, t_s: float, bx: float, by: float, bz: float):
            if self.g_ema is None or np.linalg.norm(self.g_ema) < 1e-3:
                return
            ghat = self.g_ema / np.linalg.norm(self.g_ema)
            b = np.array([bx, by, bz], dtype=np.float64)
            bv = float(np.dot(b, ghat))
            bh = float(np.linalg.norm(b - bv * ghat))
            dt = 0.05 if self.last_m_t == 0 else max(1e-3, t_s - self.last_m_t)
            self.last_m_t = t_s
            al = min(1.0, dt / 0.2)
            self.sm_v = bv if self.sm_v is None else self.sm_v + al * (bv - self.sm_v)
            self.sm_h = bh if self.sm_h is None else self.sm_h + al * (bh - self.sm_h)

            if self.state == "REFRAC" and t_s >= self.refrac_until:
                self.state = "IDLE"
            if self.state in ("IDLE", "REFRAC"):
                self.bh_hist.append((t_s, self.sm_v, self.sm_h))
                while len(self.bh_hist) > 2 and (t_s - self.bh_hist[0][0]) > 3.0:
                    self.bh_hist.pop(0)
                if self.state == "IDLE" and len(self.bh_hist) >= 10 and (t_s - self.bh_hist[0][0]) >= 2.4:
                    self.ref_v = _median([x[1] for x in self.bh_hist])
                    self.ref_h = _median([x[2] for x in self.bh_hist])
                    ex = float(np.hypot(self.sm_v - self.ref_v, self.sm_h - self.ref_h))
                    if ex >= 4.0:
                        self.d_start = t_s; self.peak_ex = ex; self.state = "EXC"
            elif self.state == "EXC":
                ex = float(np.hypot(self.sm_v - self.ref_v, self.sm_h - self.ref_h))
                self.peak_ex = max(self.peak_ex, ex)
                if (t_s - self.d_start) >= 2.6:
                    # Compute 2D post-excursion step vector ||post_vh - ref_vh||
                    dv = self.sm_v - self.ref_v
                    dh = self.sm_h - self.ref_h
                    step_2d = float(np.hypot(dv, dh))
                    ok_mot = (not self.motion_gate) or self._is_active_motion(t_s)
                    if self.peak_ex >= self.excursion_th and step_2d >= self.step_min and ok_mot:
                        self.triggers.append((t_s, "MAG3D"))
                    self.state = "REFRAC"; self.refrac_until = t_s + 4.0; self.bh_hist.clear()

    det_e = _FrameDet(dip_th=8.5, sym_mode=False)
    det_f = _FrameDet(sym_mode=True, sym_th=14.0, step_min=3.0, rebound_only=True)
    det_g1 = _FrameDet(sym_mode=True, sym_th=11.0, step_min=1.5, rebound_only=False)
    det_g1_10 = _FrameDet(sym_mode=True, sym_th=10.0, step_min=1.5, rebound_only=False)
    det_3d = _Grav3DDet(excursion_th=11.0, step_min=1.5, motion_gate=True)
    det_3d_nomot = _Grav3DDet(excursion_th=11.0, step_min=1.5, motion_gate=False)

    # Also Barometer default (|rate| >= 0.06, |delta| >= 0.05) + Step-counter for G2 motion check
    steps_list: list[float] = []
    baro_pts: list[tuple[float, float]] = []
    baro_trigs: list[tuple[float, str]] = []
    baro_refrac = 0.0

    for tns, k, a, b, c, d, lbl in rows:
        t_s = (tns - t0_ns) / 1e9
        if k == "S":
            steps_list.append(t_s)
            det_3d.on_step(t_s); det_3d_nomot.on_step(t_s)
        elif k == "AC":
            det_3d.on_accel(t_s, a, b, c); det_3d_nomot.on_accel(t_s, a, b, c)
        elif k == "M":
            det_e.on_mag(t_s, d)
            det_f.on_mag(t_s, d)
            det_g1.on_mag(t_s, d)
            det_g1_10.on_mag(t_s, d)
            det_3d.on_mag(t_s, a, b, c)
            det_3d_nomot.on_mag(t_s, a, b, c)
        elif k == "P":
            baro_pts.append((t_s, a))
            while baro_pts and (t_s - baro_pts[0][0]) > 4.0:
                baro_pts.pop(0)
            if t_s >= baro_refrac and len(baro_pts) >= 15 and (t_s - baro_pts[0][0]) >= 3.0:
                recent = [p for pt, p in baro_pts if (t_s - pt) <= 0.5]
                base = [p for pt, p in baro_pts if (t_s - pt) >= 1.5]
                if len(recent) >= 3 and len(base) >= 5:
                    rate = (recent[-1] - recent[0]) / max(0.1, (t_s - max(baro_pts[0][0], t_s - 0.5)))
                    delta = abs(_median(recent) - _median(base))
                    if abs(rate) >= 0.06 and delta >= 0.05:
                        baro_trigs.append((t_s, "BARO"))
                        baro_refrac = t_s + 4.0

    # Filter det_g1 with steps_in_10s >= 1 -> G2
    g2_trigs = [(t, dr) for t, dr in det_g1.triggers if any(0.0 <= (t - st) <= 13.0 for st in steps_list)]

    def _eval_replay(trigs: list[tuple[float, str]]) -> dict:
        det_cyc = 0; leads = []
        for lt, _ in strict_locks:
            hits = [t for t, _ in trigs if 1.0 <= (lt - t) <= 20.0]
            if hits:
                det_cyc += 1
                leads.append(lt - max(hits))
        neg_fa = sum(1 for t, _ in trigs if any(a <= t <= b for a, b in neg_intervals))
        return {
            "strict_detected": det_cyc, "strict_total": len(strict_locks),
            "strict_recall": round(det_cyc / max(1, len(strict_locks)), 4) if strict_locks else None,
            "neg_fas": neg_fa,
            "neg_min": round(neg_min, 2),
            "neg_fa_per_h": round(neg_fa / (neg_min / 60.0), 2) if neg_min > 0 else 0.0,
            "median_lead_s": round(float(np.median(leads)), 2) if leads else None,
        }

    return {
        "session": sess_dir.name,
        "strict_cycles": len(strict_locks),
        "neg_min": round(neg_min, 2),
        "baro_default": _eval_replay(baro_trigs),
        "mag_frame_E_8_5": _eval_replay(det_e.triggers),
        "step_crossing_F_14": _eval_replay(det_f.triggers),
        "sym_depth_G1": _eval_replay(det_g1.triggers),
        "sym_depth_G1_10": _eval_replay(det_g1_10.triggers),
        "sym_depth_motion_G2": _eval_replay(g2_trigs),
        "gravity_3d_mag": _eval_replay(det_3d.triggers),
        "gravity_3d_mag_nomot": _eval_replay(det_3d_nomot.triggers),
    }


# ---------------------------------------------------------------------------
# PART 10A-3: Cross-Door 3D World-Frame & One-Shot Magnetic Signature Matching
# ---------------------------------------------------------------------------

def run_part10a_world_3d_oneshot() -> dict:
    """Compare scalar |B| vs 3D B_world = R(q) B_body + 1-shot 3D magnetic matching across Door 1 & Door 2."""
    sl_root = PKG_ROOT / "sensors/sensorlogger"
    out = {}
    for sd in sorted(sl_root.iterdir()):
        if not sd.is_dir():
            continue

        def _read_csv(p: Path):
            with p.open(encoding="utf-8") as f:
                r = csv.DictReader(f)
                cols = {k: [] for k in r.fieldnames}
                for row in r:
                    for k, v in row.items():
                        cols[k].append(float(v))
                return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}

        m = _read_csv(sd / "Magnetometer.csv")
        o = _read_csv(sd / "Orientation.csv")
        tm = m["seconds_elapsed"]; to = o["seconds_elapsed"]
        q = np.stack([np.interp(tm, to, o[k]) for k in ("qx", "qy", "qz", "qw")], axis=1)
        q /= np.maximum(1e-8, np.linalg.norm(q, axis=1, keepdims=True))
        B_body = np.stack([m["x"], m["y"], m["z"]], axis=1)
        rot = Rotation.from_quat(q)
        Bw1 = rot.apply(B_body); Bw2 = rot.inv().apply(B_body)
        Bw = Bw1 if np.sum(np.var(Bw1, 0)) < np.sum(np.var(Bw2, 0)) else Bw2

        # Downsample cleanly to 20 Hz for causal signal analysis
        dt_med = float(np.median(np.diff(tm)))
        stride = max(1, int(round(0.05 / max(1e-4, dt_med))))
        t20 = tm[::stride]
        bw20 = Bw[::stride].astype(np.float32)
        bn20 = np.linalg.norm(B_body[::stride], axis=1).astype(np.float32)

        # Causal 6.0 s trailing local baseline subtraction (5.0s..1.0s ago? -> simple trailing [i-120 : i-20])
        def _causal_dev(arr: np.ndarray) -> np.ndarray:
            out_arr = np.zeros_like(arr, dtype=np.float32)
            for i in range(len(arr)):
                lo = max(0, i - 140)
                hi = max(1, i - 20) if i > 20 else i
                if hi > lo:
                    base = np.median(arr[lo:hi], axis=0)
                    out_arr[i] = arr[i] - base
            return out_arr

        dev_scalar = np.abs(_causal_dev(bn20[:, None])[:, 0])
        dev_3d_vec = _causal_dev(bw20)
        dev_3d_mag = np.linalg.norm(dev_3d_vec, axis=1)

        # Find distinct crossing excursion peaks (>= 8 s separation, height >= max(3.0, 0.45 * p99))
        pk_h = max(3.0, 0.45 * float(np.percentile(dev_3d_mag, 99.5)))
        from scipy.signal import find_peaks
        pks, _ = find_peaks(dev_3d_mag, height=pk_h, distance=int(8.0 / 0.05))
        # One-shot 3D template matching: enroll first detected crossing (4.0 s window), match remaining crossings!
        oneshot_res = {}
        if len(pks) >= 2:
            half_w = int(2.0 / 0.05)  # 4.0 s total
            c0 = pks[0]
            lo = max(0, c0 - half_w); hi = min(len(bw20), c0 + half_w)
            tpl_3d = dev_3d_vec[lo:hi]
            tpl_3d_u = (tpl_3d / max(1e-6, float(np.linalg.norm(tpl_3d)))).astype(np.float32)
            # Polarity-invariant matching covers both OUT (+step) and IN (-step) traversals
            sc_3d = score_patch_cosine_stream(dev_3d_vec, [tpl_3d_u, -tpl_3d_u])

            tpl_sc = (bn20[lo:hi] - np.median(bn20[max(0, lo - 40):max(1, lo)]))[:, None]
            tpl_sc_u = (tpl_sc / max(1e-6, float(np.linalg.norm(tpl_sc)))).astype(np.float32)
            sc_1d = score_patch_cosine_stream(_causal_dev(bn20[:, None]), [tpl_sc_u, -tpl_sc_u])

            # Non-peak background p95 threshold bounded in [-1, 1]
            bg_mask = np.ones(len(t20), dtype=bool)
            for p_i in pks:
                bg_mask[max(0, p_i - half_w * 2) : min(len(t20), p_i + half_w * 2)] = False
            for m_nm, sc in (("oneshot_3d_world", sc_3d), ("oneshot_1d_scalar", sc_1d)):
                bg_vals = sc[bg_mask] if np.any(bg_mask) else sc
                th = float(np.percentile(bg_vals, 95.0))
                hits = sum(1 for p_i in pks[1:] if float(np.max(sc[max(0, p_i - 20) : min(len(t20), p_i + 20)])) >= th)
                pk_med = float(np.median([np.max(sc[max(0, p_i - 20) : min(len(t20), p_i + 20)]) for p_i in pks[1:]]))
                oneshot_res[m_nm] = {
                    "test_crossings_detected": hits,
                    "test_crossings_total": len(pks) - 1,
                    "recall": round(hits / max(1, len(pks) - 1), 4),
                    "peak_median_score": round(pk_med, 3),
                    "bg_threshold_p95": round(th, 3),
                }

        var_body = float(np.sum(np.var(B_body, axis=0)))
        var_world = float(np.sum(np.var(Bw, axis=0)))
        out[sd.name] = {
            "duration_s": round(float(tm[-1] - tm[0]), 1),
            "var_body_ut2": round(var_body, 1),
            "var_world_ut2": round(var_world, 1),
            "variance_reduction_factor": round(var_body / max(1e-4, var_world), 1),
            "scalar_max_dev_ut": round(float(dev_scalar.max()), 2),
            "world3d_max_dev_ut": round(float(dev_3d_mag.max()), 2),
            "scalar_th85_recall": round(sum(1 for p_i in pks if np.max(dev_scalar[max(0, p_i - 20):min(len(t20), p_i + 20)]) >= 8.5) / max(1, len(pks)), 4),
            "detected_crossing_peaks": len(pks),
            "oneshot_matching": oneshot_res,
        }
    return out


# ---------------------------------------------------------------------------
# PART 10B: Audio False-Positive Reduction & System Compounding
# ---------------------------------------------------------------------------

def _eval_e0_windows_on_clips(clips: list[dict], path_root: Path, hop_samples: int = 4000) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import tensorflow as tf

    meta = json.loads((E0_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    lock_idx = meta["class_order"].index("lock")
    interp = tf.lite.Interpreter(model_path=str(E0_DIR / "model_fp32.tflite"))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    preds = {}
    for c in clips:
        key = c.get("id", c.get("_key"))
        p = path_root / c["filename"] if "filename" in c else Path(c["path"])
        x16, _ = load_wav(p, target_sr=SAMPLE_RATE)
        if c.get("trim_s"):
            x16 = trim_clip(x16, SAMPLE_RATE, c["trim_s"][0], c["trim_s"][1])
        starts = list(range(0, max(1, len(x16) - WINDOW_SAMPLES + 1), hop_samples))
        wins = np.stack([log_mel(crop(x16, s))[..., None] for s in starts], axis=0).astype(np.float32)
        if wins.shape[0] != in_det["shape"][0]:
            interp.resize_tensor_input(in_det["index"], list(wins.shape))
            interp.allocate_tensors()
        interp.set_tensor(in_det["index"], wins)
        interp.invoke()
        probs = interp.get_tensor(out_det["index"])[:, lock_idx].astype(np.float32)
        ts = np.array([(s + WINDOW_SAMPLES // 2) / float(SAMPLE_RATE) for s in starts], dtype=np.float32)
        preds[key] = (ts, probs)
    return preds


def _consecutive_mask(probs: np.ndarray, th: float, k_consec: int) -> np.ndarray:
    m = probs >= th
    if k_consec <= 1:
        return m
    out = np.zeros_like(m)
    run = 0
    for i, ok in enumerate(m):
        run = run + 1 if ok else 0
        if run >= k_consec:
            out[i] = True
    return out


def _count_masked_events(ts: np.ndarray, probs: np.ndarray, th: float, k_consec: int, refractory_s: float = 1.5) -> int:
    ok = _consecutive_mask(probs, th, k_consec)
    n_evt = 0
    last_t = -1e9
    for i, flag in enumerate(ok):
        if flag and (ts[i] - last_t) >= refractory_s:
            n_evt += 1
            last_t = float(ts[i])
    return n_evt


def run_part10b_fp_reduction(clean_d1: list[dict]) -> dict:
    print("\n=== Part 10B: Audio False-Positive Reduction across Door 1 Test, Hard Negs & ESC-50 ===")
    eval_hist = json.loads((ANNOT_DIR / "evaluation_history.json").read_text(encoding="utf-8"))
    ft_key = [k for k in eval_hist if "final test" in k][0]
    ft_files = set(eval_hist[ft_key]["recordings"])

    d1_locks_test = [c for c in clean_d1 if c["label"] == "lock" and c["filename"] in ft_files]
    d1_nl_test = [c for c in clean_d1 if c["label"] == "not_lock" and c["filename"] in ft_files]
    d1_hneg = [c for c in clean_d1 if c["label"] in ("door_open", "door_close", "other")]
    d1_cal_bg = [c for c in clean_d1 if c["label"] == "not_lock" and c["session_id"].startswith("20261206-2316")]
    d1_hand = sorted([c for c in clean_d1 if c["label"] == "lock" and c["session_id"] == "20261206-1227_door_A_hand"], key=lambda x: x["id"])

    # Also User S2 (Door 2) locks & 9.84m BG (plus S1 locks/bgs)
    user_manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    s1_lock = [c for c in user_manifest["clips"] if c["category"] == "locking_sound"]
    s1_open = [c for c in user_manifest["clips"] if c["category"] == "opening_the_door"]
    s1_door = [c for c in user_manifest["clips"] if c["category"] == "door_sounds"]
    s2_hand = [c for c in user_manifest["clips"] if c["category"] == "s2_in_hand"]
    s2_pkt = [c for c in user_manifest["clips"] if c["category"] == "s2_in_pocket"]
    s1_bgs = [b for b in user_manifest["backgrounds"] if b["session"] == "session1_midnight"]
    s2_bgs = [b for b in user_manifest["backgrounds"] if b["session"] == "session2_daytime"]

    esc_subset = download_esc50_subset()
    esc_stems = [Path(r["filename"]).stem for r in esc_subset]

    # 1. Compute E0 @ 0.25s hop across Door 1 test (11 locks + 10 BG), Door 1 hneg (59), Door 2 S2 (10 locks + 1 BG), ESC-50 (240)
    e0_d1 = _eval_e0_windows_on_clips(d1_locks_test + d1_nl_test + d1_hneg, FRIEND_ROOT, hop_samples=4000)
    e0_d2 = _eval_e0_windows_on_clips(s2_hand + s2_pkt + s2_bgs, Path("."), hop_samples=4000)
    esc_list = [{"id": Path(r["filename"]).stem, "path": str(Path("dataset/exports/esc50/audio") / r["filename"])} for r in esc_subset]
    e0_esc = _eval_e0_windows_on_clips(esc_list, Path("."), hop_samples=4000)

    d1_bg_min = sum(c["duration_s"] for c in d1_nl_test) / 60.0
    d2_bg_min = sum(b["duration_s"] for b in s2_bgs) / 60.0
    comb_bg_min = d1_bg_min + d2_bg_min

    lever1_e0 = {}
    for hop_lbl, stride in [("0.50s_hop", 2), ("0.25s_hop", 1)]:
        for th, k_c in [(0.50, 1), (0.50, 2), (0.50, 3), (0.80, 1), (0.80, 2)]:
            key_n = f"E0_{hop_lbl}_T{th:.2f}_K{k_c}"
            l_hits = sum(1 for c in d1_locks_test if np.any(_consecutive_mask(e0_d1[c["id"]][1][::stride], th, k_c)))
            hn_fps = sum(1 for c in d1_hneg if np.any(_consecutive_mask(e0_d1[c["id"]][1][::stride], th, k_c)))
            d1_fas = sum(_count_masked_events(e0_d1[c["id"]][0][::stride], e0_d1[c["id"]][1][::stride], th, k_c) for c in d1_nl_test)
            d2_fas = sum(_count_masked_events(e0_d2[b["id"]][0][::stride], e0_d2[b["id"]][1][::stride], th, k_c) for b in s2_bgs)
            esc_fps = sum(1 for st in esc_stems if np.any(_consecutive_mask(e0_esc[st][1][::stride], th, k_c)))
            tot_fas = d1_fas + d2_fas
            lever1_e0[key_n] = {
                "d1_lock_hits": l_hits, "d1_lock_total": len(d1_locks_test),
                "d1_hneg_fps": hn_fps, "d1_hneg_total": len(d1_hneg),
                "d1_bg_fas": d1_fas, "d1_bg_fa_per_h": round(d1_fas / (d1_bg_min / 60.0), 2),
                "combined_bg_fas": tot_fas, "combined_bg_min": round(comb_bg_min, 2),
                "combined_bg_fa_per_h": round(tot_fas / (comb_bg_min / 60.0), 2),
                "combined_fa_per_h_95_upper": _poisson_ub_rate(tot_fas, comb_bg_min / 60.0),
                "esc50_fps": esc_fps, "esc50_total": len(esc_stems),
            }
            print(f"  {key_n:26s} | D1 Lock={l_hits}/11 HN={hn_fps}/59 | Comb_BG={tot_fas} ({lever1_e0[key_n]['combined_bg_fa_per_h']:.2f}/h) | ESC={esc_fps}/240")

    # 2. Load cached AST + Prom_128m for Door 1, Door 2, and ESC-50 for Cascade & Hard-Negative Margin
    d1_cache: dict[str, dict] = {"ast": {}, "prom_128m": {}, "spans": {}}
    span_map = {c["id"]: (float(c["melody_start_s"]), float(c["melody_end_s"])) for c in clean_d1 if c.get("melody_start_s") is not None}
    for c in clean_d1:
        cid = c["id"]
        with np.load(D1_CACHE / "ast" / f"{cid}.npz", allow_pickle=False) as z:
            d1_cache["ast"][cid] = {f: z[f] for f in z.files}
        with np.load(D1_CACHE / "prom_128m" / f"{cid}.npz", allow_pickle=False) as z:
            d1_cache["prom_128m"][cid] = {f: z[f] for f in z.files}
        d1_cache["spans"][cid] = span_map.get(cid, (0.5, 1.5))

    u_cache: dict[str, dict] = {"ast": {}, "prom_128m": {}}
    for k in [c["id"] for c in user_manifest["clips"]] + [f"{c['id']}_trimmed" for c in s2_pkt] + [b["id"] for b in s1_bgs + s2_bgs]:
        with np.load(OUT_DIR / "cache" / "ast" / f"{k}.npz", allow_pickle=False) as z:
            u_cache["ast"][k] = {f: z[f] for f in z.files}
        with np.load(OUT_DIR / "cache" / "fe_raw" / "prom_128m" / f"{k}.npz", allow_pickle=False) as z:
            u_cache["prom_128m"][k] = {f: z[f] for f in z.files}

    esc_cache: dict[str, dict] = {"ast": {}, "prom_128m": {}}
    for st in esc_stems:
        with np.load(OUT_DIR / "cache" / "esc50" / "ast" / f"{st}.npz", allow_pickle=False) as z:
            esc_cache["ast"][st] = {f: z[f] for f in z.files}
        with np.load(OUT_DIR / "cache" / "fe_raw_esc50" / "prom_128m" / f"{st}.npz", allow_pickle=False) as z:
            esc_cache["prom_128m"][st] = {f: z[f] for f in z.files}

    # Build Hybrid (AST + Whole/Coherent Prom_128m) scorer for Door 1 and Door 2
    def _build_hybrid_detector(src_cache: dict, refs: list[tuple[str, tuple[float, float]]], cal_ids: list[str], cal_method: str = "mad5.5"):
        mu_p, sd_p = fit_standardizer([src_cache["prom_128m"][bid]["prom"] for bid in cal_ids], min_std=0.05)
        bm_a = np.concatenate([src_cache["ast"][bid]["emb"] for bid in cal_ids], axis=0).mean(0).astype(np.float32)
        r_prm = [((_slice_stream(src_cache["prom_128m"][cid]["prom"], src_cache["prom_128m"][cid]["t"], sp, 3) - mu_p) / sd_p).astype(np.float32) for cid, sp in refs]
        w_tonal = enrollment_tonality_weight(r_prm)
        tpl_p = enroll_patch_templates(r_prm, mode="mean")
        tpl_a = enroll_sequences([_slice_stream(src_cache["ast"][cid]["emb"], src_cache["ast"][cid]["t"], sp, 3) for cid, sp in refs], mode="mean", bg_mean=bm_a)

        cp = {bid: score_patch_cosine_stream(((src_cache["prom_128m"][bid]["prom"] - mu_p) / sd_p).astype(np.float32), tpl_p) for bid in cal_ids}
        cpc = {bid: score_coherent_prominence_stream(((src_cache["prom_128m"][bid]["prom"] - mu_p) / sd_p).astype(np.float32), tpl_p) for bid in cal_ids}
        ca = {bid: score_sequence_stream(src_cache["ast"][bid]["emb"], tpl_a, "cosine_slide", bg_mean=bm_a) for bid in cal_ids}
        cat_p = np.concatenate(list(cp.values())); cat_pc = np.concatenate(list(cpc.values())); cat_a = np.concatenate(list(ca.values()))
        mu1, sd1 = float(cat_a.mean()), max(1e-4, float(cat_a.std()))
        mu2, sd2 = float(cat_p.mean()), max(1e-4, float(cat_p.std()))
        mu2c, sd2c = float(cat_pc.mean()), max(1e-4, float(cat_pc.std()))

        c_avg, c_max, c_adapt, c_boost = [], [], [], []
        for bid in cal_ids:
            tp = src_cache["prom_128m"][bid]["t"]; ta = src_cache["ast"][bid]["t"]
            z1 = (np.interp(tp, ta, ca[bid]) - mu1) / sd1
            z2 = (cp[bid] - mu2) / sd2
            z2c = (cpc[bid] - mu2c) / sd2c
            c_avg.append(0.5 * (z1 + z2)); c_max.append(np.maximum(z1, z2))
            c_adapt.append(np.maximum(z1, w_tonal * z2c))
            c_boost.append(z1 + 0.90 * w_tonal * np.maximum(0.0, z2c - 2.5))

        def _cal_th(arr_list: list[np.ndarray]) -> float:
            cat = np.concatenate(arr_list)
            if cal_method == "mad5.5":
                return _mad_threshold(cat, 5.5)
            return calibrate_threshold(cat, k=float(cal_method[1:]))

        ths = {
            "avg": _cal_th(c_avg),
            "max": _cal_th(c_max),
            "adaptive": _cal_th(c_adapt),
            "boost": _cal_th(c_boost),
            "pgate": calibrate_threshold(cat_p, k=2.0),
            "pgate_coh": calibrate_threshold(cat_pc, k=2.0),
        }

        def _score(tgt_cache: dict, iid: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            tp = tgt_cache["prom_128m"][iid]["t"]; ta = tgt_cache["ast"][iid]["t"]
            X = ((tgt_cache["prom_128m"][iid]["prom"] - mu_p) / sd_p).astype(np.float32)
            sp = score_patch_cosine_stream(X, tpl_p)
            spc = score_coherent_prominence_stream(X, tpl_p)
            sa = score_sequence_stream(tgt_cache["ast"][iid]["emb"], tpl_a, "cosine_slide", bg_mean=bm_a)
            z1 = (np.interp(tp, ta, sa) - mu1) / sd1
            z2 = (sp - mu2) / sd2
            z2c = (spc - mu2c) / sd2c
            return {
                "tp": tp, "sp": sp, "spc": spc,
                "avg": (0.5 * (z1 + z2)).astype(np.float32),
                "max": np.maximum(z1, z2).astype(np.float32),
                "adaptive": np.maximum(z1, w_tonal * z2c).astype(np.float32),
                "boost": (z1 + 0.90 * w_tonal * np.maximum(0.0, z2c - 2.5)).astype(np.float32),
            }

        return _score, ths

    d1_refs = [(d1_hand[k]["id"], d1_cache["spans"][d1_hand[k]["id"]]) for k in (0, 2, 4)]
    d1_cal_ids = [c["id"] for c in d1_cal_bg]
    d1_score_fn, d1_ths = _build_hybrid_detector(d1_cache, d1_refs, d1_cal_ids, "mad5.5")

    d2_refs = [(s1_lock[k]["id"], tuple(s1_lock[k]["spans"]["lock_melody"])) for k in (0, 3, 7)]
    d2_cal_ids = [b["id"] for b in s1_bgs]
    d2_score_fn, d2_ths = _build_hybrid_detector(u_cache, d2_refs, d2_cal_ids, "k3.5")

    # Lever 2: Cascades across E0 -> Hybrid and PromGate -> Adaptive/Boost Hybrids
    print("\n--- Lever 2: Two-Stage Cascades across Door 1 Test, Door 2 S2, and ESC-50 ---")
    lever2_cascade = {}

    def _run_d1_cascade(name: str, gate_type: str, score_mode: str):
        th = d1_ths[score_mode]
        th_g = d1_ths["pgate_coh"] if score_mode in ("adaptive", "boost") else d1_ths["pgate"]
        l_hits = 0; hn_fps = 0; bg_fas = 0; esc_fps = 0
        total_frames = 0; gated_frames = 0

        def _check_stream(cache_src, iid: str, e0_pair=None, allow_events=False):
            nonlocal total_frames, gated_frames
            out_s = d1_score_fn(cache_src, iid)
            tp = out_s["tp"]
            h_sc = out_s[score_mode]
            g_feat = out_s["spc"] if score_mode in ("adaptive", "boost") else out_s["sp"]
            if gate_type == "none":
                gate_m = np.ones(len(tp), dtype=bool)
            elif gate_type == "prom_gate":
                gate_m = g_feat >= th_g
            else:
                te, pe = e0_pair
                gate_m = np.interp(tp, te, pe) >= 0.50
            total_frames += len(tp)
            if gate_type != "none" and np.any(gate_m):
                from scipy.ndimage import binary_dilation
                gate_m = binary_dilation(gate_m, structure=np.ones(25))
            gated_frames += int(np.sum(gate_m))
            masked_sc = np.where(gate_m, h_sc, -99.0)
            if allow_events:
                return len(detect_events(tp, masked_sc, th, refractory_s=1.5))
            return int(float(np.max(masked_sc)) >= th)

        for c in d1_locks_test:
            l_hits += _check_stream(d1_cache, c["id"], e0_d1[c["id"]])
        for c in d1_hneg:
            hn_fps += _check_stream(d1_cache, c["id"], e0_d1[c["id"]])
        for c in d1_nl_test:
            bg_fas += _check_stream(d1_cache, c["id"], e0_d1[c["id"]], allow_events=True)
        for st in esc_stems:
            esc_fps += _check_stream(esc_cache, st, e0_esc[st])

        return {
            "d1_lock_hits": l_hits, "d1_lock_total": len(d1_locks_test),
            "d1_hneg_fps": hn_fps, "d1_hneg_total": len(d1_hneg),
            "d1_bg_fas": bg_fas, "d1_bg_fa_per_h": round(bg_fas / (d1_bg_min / 60.0), 2),
            "d1_bg_fa_per_h_95_upper": _poisson_ub_rate(bg_fas, d1_bg_min / 60.0),
            "esc50_fps": esc_fps, "esc50_total": len(esc_stems),
            "npu_duty_cycle_pct": round(100.0 * gated_frames / max(1, total_frames), 2),
        }

    for nm, gt, sm in [
        ("Door1_Hybrid_Avg_Full", "none", "avg"),
        ("Door1_Hybrid_Max_Full", "none", "max"),
        ("Door1_Hybrid_Adaptive_Full", "none", "adaptive"),
        ("Door1_CascadeA_E0_then_HybridAvg", "e0", "avg"),
        ("Door1_CascadeA_E0_then_HybridAdaptive", "e0", "adaptive"),
        ("Door1_CascadeB_PromGate_then_HybridAvg", "prom_gate", "avg"),
        ("Door1_CascadeB_PromGate_then_HybridMax", "prom_gate", "max"),
        ("Door1_CascadeB_PromGate_then_HybridAdaptive", "prom_gate", "adaptive"),
        ("Door1_CascadeB_PromGate_then_HybridBoost", "prom_gate", "boost"),
    ]:
        lever2_cascade[nm] = _run_d1_cascade(nm, gt, sm)
        print(f"  {nm:44s} | Lock={lever2_cascade[nm]['d1_lock_hits']}/11 HN={lever2_cascade[nm]['d1_hneg_fps']}/59 BG={lever2_cascade[nm]['d1_bg_fa_per_h']}/h ESC={lever2_cascade[nm]['esc50_fps']}/240 NPU={lever2_cascade[nm]['npu_duty_cycle_pct']:.1f}%")

    # Also evaluate Universal Cascade B on Door 2 (S2 Hand & Pocket Trimmed + S2 9.84m BG) where E0 fails (0/10)!
    def _run_d2_cascade(gate_type: str, score_mode: str) -> dict:
        th = d2_ths[score_mode]
        th_g = d2_ths["pgate_coh"] if score_mode in ("adaptive", "boost") else d2_ths["pgate"]
        tot_f = 0; gate_f = 0
        from scipy.ndimage import binary_dilation
        def _chk(iid: str, allow_events=False):
            nonlocal tot_f, gate_f
            out_s = d2_score_fn(u_cache, iid)
            tp = out_s["tp"]; sc = out_s[score_mode]
            g_feat = out_s["spc"] if score_mode in ("adaptive", "boost") else out_s["sp"]
            gm = np.ones(len(tp), dtype=bool) if gate_type == "none" else (g_feat >= th_g)
            if gate_type != "none" and np.any(gm):
                gm = binary_dilation(gm, structure=np.ones(25))
            tot_f += len(tp); gate_f += int(np.sum(gm))
            ms = np.where(gm, sc, -99.0)
            return len(detect_events(tp, ms, th, 1.5)) if allow_events else int(float(np.max(ms)) >= th)

        h_hits = sum(_chk(c["id"]) for c in s2_hand)
        p_hits = sum(_chk(f"{c['id']}_trimmed") for c in s2_pkt)
        bg_fas = sum(_chk(b["id"], allow_events=True) for b in s2_bgs)
        return {
            "s2_hand_hits": h_hits, "s2_hand_total": len(s2_hand),
            "s2_pocket_hits": p_hits, "s2_pocket_total": len(s2_pkt),
            "s2_bg_fas": bg_fas, "s2_bg_fa_per_h": round(bg_fas / (d2_bg_min / 60.0), 2),
            "npu_duty_cycle_pct": round(100.0 * gate_f / max(1, tot_f), 2),
        }

    lever2_cascade["Door2_PromGate_then_HybridMax"] = _run_d2_cascade("prom_gate", "max")
    lever2_cascade["Door2_PromGate_then_HybridAdaptive"] = _run_d2_cascade("prom_gate", "adaptive")
    print(f"  Door2_PromGate_then_HybridAdaptive       | Hand={lever2_cascade['Door2_PromGate_then_HybridAdaptive']['s2_hand_hits']}/5 Pkt={lever2_cascade['Door2_PromGate_then_HybridAdaptive']['s2_pocket_hits']}/5 BG={lever2_cascade['Door2_PromGate_then_HybridAdaptive']['s2_bg_fa_per_h']}/h NPU={lever2_cascade['Door2_PromGate_then_HybridAdaptive']['npu_duty_cycle_pct']:.1f}%")

    # Lever 3: Hard-Negative Prototype Margin Subtraction (S_lock - lambda * max(S_neg_proto))
    print("\n--- Lever 3: Hard-Negative Prototype Margin Subtraction ---")
    lever3_margin = {}
    # Test on Door 2 (Enroll Lock=s1_lock[0,3,7], NegProtos=[s1_open[0] unlock + s1_door[0] mech_door], Eval Unseen S1 Lock(7)+S2 Hand(5) vs Unseen Unlock(9)+MechDoor(4)+S2 BG)
    def _eval_margin_d2(lam: float):
        cal_ids = [b["id"] for b in s1_bgs]
        mu_p, sd_p = fit_standardizer([u_cache["prom_128m"][bid]["prom"] for bid in cal_ids], min_std=0.05)
        pos_refs = [((_slice_stream(u_cache["prom_128m"][s1_lock[k]["id"]]["prom"], u_cache["prom_128m"][s1_lock[k]["id"]]["t"], tuple(s1_lock[k]["spans"]["lock_melody"]), 3) - mu_p) / sd_p).astype(np.float32) for k in (0, 3, 7)]
        neg_refs = [
            ((_slice_stream(u_cache["prom_128m"][s1_open[0]["id"]]["prom"], u_cache["prom_128m"][s1_open[0]["id"]]["t"], tuple(s1_open[0]["spans"]["unlock_melody"]), 3) - mu_p) / sd_p).astype(np.float32),
            ((_slice_stream(u_cache["prom_128m"][s1_door[0]["id"]]["prom"], u_cache["prom_128m"][s1_door[0]["id"]]["t"], tuple(s1_door[0]["spans"]["mechanical_door"]), 3) - mu_p) / sd_p).astype(np.float32),
        ]
        tpl_pos = enroll_patch_templates(pos_refs, mode="mean")
        tpl_neg = enroll_patch_templates(neg_refs, mode="max")

        def _sc(iid: str):
            d = u_cache["prom_128m"][iid]
            X = ((d["prom"] - mu_p) / sd_p).astype(np.float32)
            s_p = score_patch_cosine_stream(X, tpl_pos)
            s_n = score_patch_cosine_stream(X, tpl_neg)
            return d["t"], (s_p - lam * np.maximum(0.0, s_n)).astype(np.float32)

        cal_cat = np.concatenate([_sc(bid)[1] for bid in cal_ids])
        th = calibrate_threshold(cal_cat, k=3.5)
        unseen_pos = [float(np.max(_sc(s1_lock[k]["id"])[1])) for k in range(10) if k not in (0, 3, 7)] + [float(np.max(_sc(c["id"])[1])) for c in s2_hand]
        unseen_neg = [float(np.max(_sc(c["id"])[1])) for c in s1_open[1:] + s1_door[1:]]
        bg_fas = sum(len(detect_events(*_sc(b["id"]), th, 1.5)) for b in s2_bgs)
        return {
            "lambda": lam,
            "pos_recall": round(sum(s >= th for s in unseen_pos) / len(unseen_pos), 4),
            "hneg_fp_rate": round(sum(s >= th for s in unseen_neg) / len(unseen_neg), 4),
            "pos_median_minus_hneg_max": round(float(np.median(unseen_pos) - max(unseen_neg)), 4),
            "s2_bg_fa_per_h": round(bg_fas / (d2_bg_min / 60.0), 2),
        }

    # Test on Door 1 (Enroll Lock=d1_hand[0,2,4], NegProtos=[first door_open + first door_close + first other])
    d1_open = [c for c in clean_d1 if c["label"] == "door_open"]
    d1_close = [c for c in clean_d1 if c["label"] == "door_close" and not (c.get("ambiguous_regions") and any("lock note" in str(r[2]) for r in c["ambiguous_regions"]))]
    d1_oth = [c for c in clean_d1 if c["label"] == "other"]

    def _eval_margin_d1(lam: float):
        mu_p, sd_p = fit_standardizer([d1_cache["prom_128m"][bid]["prom"] for bid in d1_cal_ids], min_std=0.05)
        pos_refs = [((_slice_stream(d1_cache["prom_128m"][d1_hand[k]["id"]]["prom"], d1_cache["prom_128m"][d1_hand[k]["id"]]["t"], d1_cache["spans"][d1_hand[k]["id"]], 3) - mu_p) / sd_p).astype(np.float32) for k in (0, 2, 4)]
        neg_refs = [
            ((_slice_stream(d1_cache["prom_128m"][c["id"]]["prom"], d1_cache["prom_128m"][c["id"]]["t"], (1.0, 1.5), 3) - mu_p) / sd_p).astype(np.float32)
            for c in (d1_open[0], d1_close[0], d1_oth[0])
        ]
        tpl_pos = enroll_patch_templates(pos_refs, mode="mean")
        tpl_neg = enroll_patch_templates(neg_refs, mode="max")
        eval_hn = d1_open[1:] + d1_close[1:] + d1_oth[1:]

        def _sc(iid: str):
            d = d1_cache["prom_128m"][iid]
            X = ((d["prom"] - mu_p) / sd_p).astype(np.float32)
            s_p = score_patch_cosine_stream(X, tpl_pos)
            s_n = score_patch_cosine_stream(X, tpl_neg)
            return d["t"], (s_p - lam * np.maximum(0.0, s_n)).astype(np.float32)

        cal_cat = np.concatenate([_sc(bid)[1] for bid in d1_cal_ids])
        med = float(np.median(cal_cat)); mad = 1.4826 * float(np.median(np.abs(cal_cat - med)))
        th = float(med + 5.5 * max(1e-4, mad))
        unseen_pos = [float(np.max(_sc(c["id"])[1])) for c in d1_locks_test]
        unseen_hn = [float(np.max(_sc(c["id"])[1])) for c in eval_hn]
        bg_fas = sum(len(detect_events(*_sc(c["id"]), th, 1.5)) for c in d1_nl_test)
        return {
            "lambda": lam,
            "pos_recall": round(sum(s >= th for s in unseen_pos) / len(unseen_pos), 4),
            "hneg_fp_rate": round(sum(s >= th for s in unseen_hn) / len(unseen_hn), 4),
            "pos_median_minus_hneg_max": round(float(np.median(unseen_pos) - max(unseen_hn)), 4),
            "d1_bg_fa_per_h": round(bg_fas / (d1_bg_min / 60.0), 2),
        }

    for lam in (0.0, 0.3, 0.5):
        lever3_margin[f"door2_lam{lam:.1f}"] = _eval_margin_d2(lam)
        lever3_margin[f"door1_lam{lam:.1f}"] = _eval_margin_d1(lam)
        print(f"  Margin lam={lam:.1f} | D2: Rec={lever3_margin[f'door2_lam{lam:.1f}']['pos_recall']:.2f} HN_FP={lever3_margin[f'door2_lam{lam:.1f}']['hneg_fp_rate']:.2f} Margin={lever3_margin[f'door2_lam{lam:.1f}']['pos_median_minus_hneg_max']:+.3f} | D1: Rec={lever3_margin[f'door1_lam{lam:.1f}']['pos_recall']:.2f} HN_FP={lever3_margin[f'door1_lam{lam:.1f}']['hneg_fp_rate']:.2f}")

    return {
        "lever1_e0_persistence": lever1_e0,
        "lever2_cascades": lever2_cascade,
        "lever3_hard_neg_margin": lever3_margin,
    }


def compute_system_compounding(part10a_shadow: dict, part10b: dict) -> dict:
    """Compute exact Weekly False Alerts and Daily Mic-On Minutes from measured Tier-1 x Window x Tier-2."""
    # Assume 16h/day active home/commuting monitoring + 4 real crossings/day (out+in * 2)
    h_day = 16.0; real_cross_day = 4.0
    l1 = part10a_shadow["existing_E"]["ordinary_fa_per_h"]
    # Tier-1 false rates measured & 95% UB:
    e_fa_h = part10a_shadow["existing_E"]["ordinary_fa_per_h"]
    sym_fa_h = part10a_shadow["proposed_sym_depth_G1"]["ordinary_fa_per_h"]
    sym_ub_h = part10a_shadow["proposed_sym_depth_G1"]["ordinary_fa_per_h_95_upper"]
    e0_k1_fa = part10b["lever1_e0_persistence"]["E0_0.50s_hop_T0.50_K1"]["combined_bg_fa_per_h"]
    e0_k2_fa = part10b["lever1_e0_persistence"]["E0_0.50s_hop_T0.50_K2"]["combined_bg_fa_per_h"]
    casc_d1_fa = part10b["lever2_cascades"]["Door1_CascadeB_PromGate_then_HybridAdaptive"]["d1_bg_fa_per_h"]
    casc_d1_ub = part10b["lever2_cascades"]["Door1_CascadeB_PromGate_then_HybridAdaptive"]["d1_bg_fa_per_h_95_upper"]

    def _row(name: str, t1_fa_h: float, win_s: float, t2_fa_h: float) -> dict:
        false_acts_day = t1_fa_h * h_day
        tot_acts_day = real_cross_day + false_acts_day
        # Expected daily mic-on time (worst-case false triggers stay open full win_s; real crossings stay ~10s avg)
        mic_min_day = (real_cross_day * min(win_s, 10.0) + false_acts_day * win_s) / 60.0
        # Background-listening false lock alerts originate from false Tier-1 activations + trailing mic window
        false_alerts_day = (tot_acts_day * win_s / 3600.0) * t2_fa_h
        return {
            "config": name,
            "tier1_fa_per_h": t1_fa_h,
            "mic_window_s": win_s,
            "tier2_fa_per_h": t2_fa_h,
            "daily_mic_min": round(mic_min_day, 2),
            "false_alerts_per_week": round(false_alerts_day * 7.0, 4),
        }

    return {
        "assumptions": "16 h/day active monitoring, 4 real crossings/day (~10 s lock sound arrival).",
        "current_production": _row("Current: MagFrame E + 180s Mic + E0(K=1)", e_fa_h, 180.0, e0_k1_fa),
        "improved_tier1_window_e0k2": _row("Tier-1 SymDepth G1 (pt est) + 25s Mic + E0(K=2)", sym_fa_h, 25.0, e0_k2_fa),
        "proposed_full_point_est": _row("Proposed: SymDepth G1 + 25s Mic + PromGate->Hybrid (pt est)", sym_fa_h, 25.0, casc_d1_fa),
        "proposed_conservative_95ub": _row("Proposed Conservative (95% Poisson UB on zero-FA metrics)", sym_ub_h, 25.0, casc_d1_ub),
    }


# ---------------------------------------------------------------------------
# Figure 9 Generation
# ---------------------------------------------------------------------------

def plot_fig9(results: dict, out_path: Path):
    plt.rcParams.update({"font.size": 8.4, "axes.titlesize": 9.8, "axes.labelsize": 8.4})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=300)

    # Panel A: Tier-1 Apartment-Leaving Recall vs Ordinary FA/h (Shadow Log)
    ax = axes[0, 0]
    sh = results["part10a_shadow"]
    configs_a = [
        ("Existing E\n(dip>=8.5)", sh["existing_E"]),
        ("Shadow F\n(reb>=11)", sh["shadow_F"]),
        ("Combined\nE U F", sh["combined_E_union_F"]),
        ("Proposed\nSymDepth G1", sh["proposed_sym_depth_G1"]),
    ]
    xa = np.arange(len(configs_a)); wa = 0.25
    rec_all = [100.0 * c[1]["melody_recall"] for c in configs_a]
    rec_out = [100.0 * (c[1]["out_detected"] / max(1, c[1]["out_total"])) for c in configs_a]
    fa_h = [c[1]["ordinary_fa_per_h"] for c in configs_a]
    ax.bar(xa - wa / 2, rec_all, wa, label="All Crossings Recall (%)", color="#1b9e77")
    ax.bar(xa + wa / 2, rec_out, wa, label="OUT Departure Recall (%)", color="#386cb0")
    ax2 = ax.twinx()
    ax2.plot(xa, fa_h, color="#d95f02", marker="D", linewidth=2.0, markersize=7, label="Ordinary FA/h")
    ax2.set_ylabel("Ordinary-Activity False Activations / h", color="#d95f02")
    ax2.set_ylim(-0.2, max(4.0, max(fa_h) * 1.4))
    ax.set_xticks(xa); ax.set_xticklabels([c[0] for c in configs_a], fontsize=8.0)
    ax.set_ylim(0.0, 115.0); ax.set_ylabel("Crossing Detection Recall (%)")
    ax.set_title("A. Tier-1 Apartment-Leaving Detection (1.39 h Shadow Log)")
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    # Panel B: Multi-Door Magnetic Excursion (Scalar |B| vs 3D B_world) & 1-Shot Matching
    ax = axes[0, 1]
    w3 = results["part10a_world3d_oneshot"]
    traces = sorted(w3.keys())
    short_n = ["Door1 Pixel\nHand", "Door1 Pixel\nPocket", "Door2 iPhone\nHand", "Door2 iPhone\nPocket"]
    sc_dev = [w3[t]["scalar_max_dev_ut"] for t in traces]
    wd_dev = [w3[t]["world3d_max_dev_ut"] for t in traces]
    os_rec = [100.0 * w3[t]["oneshot_matching"].get("oneshot_3d_world", {}).get("recall", 0.0) for t in traces]
    xb = np.arange(len(traces)); wb = 0.25
    ax.bar(xb - wb, sc_dev, wb, label="Scalar |B| Max Dev (uT)", color="#999999")
    ax.bar(xb, wd_dev, wb, label="3D B_world Max Dev (uT)", color="#1b9e77")
    ax.axhline(8.5, color="#b2182b", linestyle="--", linewidth=1.1, label="Fixed Scalar Threshold (8.5 uT)")
    ax_b2 = ax.twinx()
    ax_b2.plot(xb + wb, os_rec, color="#d95f02", marker="o", linewidth=1.8, linestyle=":", label="1-Shot 3D Mag Recall (%)")
    ax_b2.set_ylabel("1-Shot 3D Crossing Recall (%)", color="#d95f02"); ax_b2.set_ylim(0, 115)
    ax.set_xticks(xb); ax.set_xticklabels(short_n, fontsize=8.0)
    ax.set_ylabel("Magnetic Excursion (uT)")
    ax.set_title("B. Cross-Door 3D World-Frame B_world & 1-Shot Mag Matching")
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax_b2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper right")

    # Panel C: Tier-2 Audio FP Reduction (E0 K=1 vs K=2/3 vs Cascades)
    ax = axes[1, 0]
    l1 = results["part10b_fp_reduction"]["lever1_e0_persistence"]
    l2 = results["part10b_fp_reduction"]["lever2_cascades"]
    m_list = [
        ("E0 K=1\n(0.5s)", l1["E0_0.50s_hop_T0.50_K1"]["d1_bg_fa_per_h"], l1["E0_0.50s_hop_T0.50_K1"]["esc50_fps"], l1["E0_0.50s_hop_T0.50_K1"]["d1_lock_hits"] / 11.0),
        ("E0 K=2\n(0.25s)", l1["E0_0.25s_hop_T0.50_K2"]["d1_bg_fa_per_h"], l1["E0_0.25s_hop_T0.50_K2"]["esc50_fps"], l1["E0_0.25s_hop_T0.50_K2"]["d1_lock_hits"] / 11.0),
        ("E0 T0.8\nK=1", l1["E0_0.25s_hop_T0.80_K1"]["d1_bg_fa_per_h"], l1["E0_0.25s_hop_T0.80_K1"]["esc50_fps"], l1["E0_0.25s_hop_T0.80_K1"]["d1_lock_hits"] / 11.0),
        ("Cascade A\nE0->Adapt", l2["Door1_CascadeA_E0_then_HybridAdaptive"]["d1_bg_fa_per_h"], l2["Door1_CascadeA_E0_then_HybridAdaptive"]["esc50_fps"], l2["Door1_CascadeA_E0_then_HybridAdaptive"]["d1_lock_hits"] / 11.0),
        ("Cascade B\nPrm->Adapt", l2["Door1_CascadeB_PromGate_then_HybridAdaptive"]["d1_bg_fa_per_h"], l2["Door1_CascadeB_PromGate_then_HybridAdaptive"]["esc50_fps"], l2["Door1_CascadeB_PromGate_then_HybridAdaptive"]["d1_lock_hits"] / 11.0),
    ]
    xc = np.arange(len(m_list)); wc = 0.25
    ax.bar(xc - wc, [m[1] for m in m_list], wc, label="Door 1 Unseen BG FA/h", color="#b2182b")
    ax.bar(xc, [m[2] for m in m_list], wc, label="ESC-50 FPs (/240 clips)", color="#7570b3")
    for xi, m_row in enumerate(m_list):
        ax.text(xi - wc, m_row[1] + 2.5, f"{m_row[1]:.1f}", ha="center", fontsize=6.6, color="#b2182b")
        ax.text(xi, m_row[2] + 2.5, f"{m_row[2]}", ha="center", fontsize=6.6, color="#7570b3")
    ax_c2 = ax.twinx()
    ax_c2.plot(xc + wc, [100.0 * m[3] for m in m_list], color="#1b9e77", marker="s", linewidth=2.0, label="Door 1 Day-2 Recall (%)")
    ax_c2.set_ylabel("Door 1 Lock Recall (%)", color="#1b9e77"); ax_c2.set_ylim(0, 115)
    ax.set_xticks(xc); ax.set_xticklabels([m[0] for m in m_list], fontsize=7.8)
    ax.set_ylabel("False Positives (FA/h or ESC-50 Count)")
    ax.set_title("C. Tier-2 Audio FP Reduction Across Persistence & Cascades")
    ax.grid(axis="y", alpha=0.3)
    h1, l1_ = ax.get_legend_handles_labels(); h2, l2_ = ax_c2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1_ + l2_, fontsize=7.3, loc="upper right")

    # Panel D: End-to-End Compounding (Weekly False Lock Alerts & Daily Mic-On Minutes)
    ax = axes[1, 1]
    sc_d = results["system_compounding"]
    s_items = [
        ("Current\nProd\n(180s)", sc_d["current_production"]),
        ("SymDepth +\n25s + E0 K2", sc_d["improved_tier1_window_e0k2"]),
        ("Proposed\nFull\n(Pt Est)", sc_d["proposed_full_point_est"]),
        ("Proposed\n(95% UB)", sc_d["proposed_conservative_95ub"]),
    ]
    xd = np.arange(len(s_items)); wd = 0.30
    mic_m = [s[1]["daily_mic_min"] for s in s_items]
    fa_wk = [s[1]["false_alerts_per_week"] for s in s_items]
    b1 = ax.bar(xd - wd / 2, mic_m, wd, label="Daily Mic-On Time (min/day)", color="#386cb0")
    ax_d2 = ax.twinx()
    b2 = ax_d2.bar(xd + wd / 2, fa_wk, wd, label="Expected False Alerts / Week", color="#d95f02")
    for xi, (mm, fw) in enumerate(zip(mic_m, fa_wk)):
        ax.text(xi - wd / 2, mm + max(1.8, 0.025 * max(mic_m)), f"{mm:.1f}m", ha="center", fontsize=7.4, color="#386cb0")
        ax_d2.text(xi + wd / 2, fw + max(0.35, 0.02 * max(fa_wk)), f"{fw:.2f}", ha="center", fontsize=7.4, color="#d95f02")
    ax.set_xticks(xd); ax.set_xticklabels([s[0] for s in s_items], fontsize=8.0)
    ax.set_ylim(0, max(mic_m) * 1.22); ax.set_ylabel("Daily Mic-On Exposure (min/day)", color="#386cb0")
    ax_d2.set_ylim(0, max(1.0, max(fa_wk) * 1.25)); ax_d2.set_ylabel("False Lock Alerts / Week", color="#d95f02")
    ax.set_title("D. End-to-End System Compounding (16 h/day, 4 Crossings)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend([b1, b2], ["Daily Mic-On Time (min/day)", "Expected False Alerts / Week"], fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    print("=== Experiment 10: Apartment-Leaving Detection & False-Positive Reduction ===")

    part10a_shadow = run_part10a_shadow()
    print(f"  [10A Shadow] E={part10a_shadow['existing_E']['melody_recall']:.2f} ({part10a_shadow['existing_E']['ordinary_fa_per_h']}/h) | "
          f"F={part10a_shadow['shadow_F']['melody_recall']:.2f} ({part10a_shadow['shadow_F']['ordinary_fa_per_h']}/h) | "
          f"G1={part10a_shadow['proposed_sym_depth_G1']['melody_recall']:.2f} ({part10a_shadow['proposed_sym_depth_G1']['ordinary_fa_per_h']}/h)")

    feas_root = PKG_ROOT / "sensors/feasibility"
    s1_dir = next((feas_root / "feasibility_20261205_211122_with_audio").glob("session_*"))
    s2_dir = next((feas_root / "feasibility_20261205_222713_with_audio").glob("session_*"))
    part10a_feas = {
        "session_20261205_222713": _replay_feasibility_session(s2_dir),
        "session_20261205_211122": _replay_feasibility_session(s1_dir),
    }
    print(f"  [10A Feasibility 222713] E={part10a_feas['session_20261205_222713']['mag_frame_E_8_5']} | "
          f"G1={part10a_feas['session_20261205_222713']['sym_depth_G1']} | "
          f"3D={part10a_feas['session_20261205_222713']['gravity_3d_mag']}")

    part10a_w3 = run_part10a_world_3d_oneshot()
    for k, v in part10a_w3.items():
        print(f"  [10A 3D World {k:38s}] var_red={v['variance_reduction_factor']}x scalarMax={v['scalar_max_dev_ut']}uT 3DMax={v['world3d_max_dev_ut']}uT 1shot={v['oneshot_matching']}")

    _, clean_d1, _ = load_clean_pixel_door1()
    part10b = run_part10b_fp_reduction(clean_d1)
    compounding = compute_system_compounding(part10a_shadow, part10b)
    print("\n--- End-to-End System Compounding ---")
    for k, v in compounding.items():
        if isinstance(v, dict):
            print(f"  {v['config']:58s} | mic={v['daily_mic_min']:5.2f} m/d | FA/wk={v['false_alerts_per_week']}")

    results = {
        "experiment": "Exp 10: Apartment-Leaving Detection & False-Positive Reduction",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "part10a_shadow": part10a_shadow,
        "part10a_feasibility": part10a_feas,
        "part10a_world3d_oneshot": part10a_w3,
        "part10b_fp_reduction": part10b,
        "system_compounding": compounding,
    }
    (OUT_DIR / "departure_fp_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_fig9(results, OUT_DIR / "fig9_departure_and_fp_reduction.png")
    print(f"\nSaved departure_fp_results.json and fig9_departure_and_fp_reduction.png in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
