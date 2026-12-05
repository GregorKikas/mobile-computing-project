"""Offline plots for door-sensor traces exported from the app (Door sensor tab > Export trace CSV).

Produces reports/sensor/<trace>_overview.png (pressure, |rate|, std, |B|, markers, phases) and
<trace>_cycles.png (pressure aligned on each ENTRANCE_OPEN marker, -5..+15 s) plus a small JSON of
per-cycle peak values. The decision itself is computed by the same Kotlin code the app uses
(FeasibilityAnalyzer); this script is for visual inspection and the report figures.

Supports legacy manual-marker traces (K rows) and automatic-experiment timelines (CUE vibration cues,
AE acoustic reference events, AC accelerometer). For automatic traces, entrance cycles are aligned on the
acoustic DOOR_CLOSE references (acoustic proxy, not verified ground truth).

Usage: python -m src.sensors.analyze_trace path/to/trace.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    meta, rows = {}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if "=" in line: k, v = line[1:].strip().split("=", 1); meta[k] = v
            continue
        if line.startswith("t_ns") or not line.strip(): continue
        p = line.split(",", 6)
        rows.append((int(p[0]), p[1], float(p[2]), float(p[3]), float(p[4]), float(p[5]), p[6] if len(p) > 6 else ""))
    return meta, rows


def slope(t, p, span=0.5):
    out = np.zeros_like(p); j = 0
    for i in range(len(t)):
        while t[i] - t[j] > span: j += 1
        if i - j >= 2:
            out[i] = np.polyfit(t[j:i + 1] - t[i], p[j:i + 1], 1)[0]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--out", default="reports/sensor")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta, rows = load(a.trace)
    t0 = rows[0][0]
    P = np.array([(r[0], r[2]) for r in rows if r[1] == "P"])
    M = np.array([(r[0], r[5]) for r in rows if r[1] == "M"])
    K = [((r[0] - t0) / 1e9, r[6]) for r in rows if r[1] == "K"]
    # Automatic experiment: acoustic references become markers (strict = confidence >= 0.7)
    for r in rows:
        if r[1] == "AE" and r[2] >= 0.7 and r[6].split("|")[1:2] == ["ENTRANCE_CYCLES"]:
            typ = r[6].split("|")[0]
            if typ == "DOOR_OPEN": K.append(((r[0] - t0) / 1e9, "ENTRANCE_OPEN"))
            if typ == "DOOR_CLOSE": K.append(((r[0] - t0) / 1e9, "ENTRANCE_CLOSE"))
            if typ == "LOCK_SOUND": K.append(((r[0] - t0) / 1e9, "LOCK_SOUND"))
        if r[1] == "CUE": K.append(((r[0] - t0) / 1e9, "CUE"))
    K.sort()
    PH = [((r[0] - t0) / 1e9, r[6]) for r in rows if r[1] == "PH"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = Path(a.trace).stem
    n = 3 + (len(M) > 0)
    fig, ax = plt.subplots(n, 1, figsize=(14, 2.4 * n), sharex=True)
    summary = {"meta": meta}
    if len(P):
        tp = (P[:, 0] - t0) / 1e9; p = P[:, 1]
        r = slope(tp, p)
        std = np.array([p[(tp > x - 3) & (tp <= x)].std() for x in tp])
        ax[0].plot(tp, p, lw=0.8); ax[0].set_ylabel("hPa")
        ax[1].plot(tp, np.abs(r), lw=0.8); ax[1].set_ylabel("|rate| hPa/s")
        ax[2].plot(tp, std, lw=0.8); ax[2].set_ylabel("3 s std")
        summary["sample_rate_hz"] = float((len(tp) - 1) / (tp[-1] - tp[0]))
        cyc = [x for x, l in K if l == "ENTRANCE_OPEN"] or [x - 6 for x, l in K if l == "ENTRANCE_CLOSE"]
        summary["cycles"] = [{"t": x, "peak_abs_rate": float(np.abs(r[(tp >= x - 2) & (tp <= x + 6)]).max(initial=0)),
                              "peak_abs_dev": float(np.abs(p[(tp >= x - 2) & (tp <= x + 6)] - np.median(p[(tp >= x - 8) & (tp <= x - 3)])).max(initial=0))}
                             for x in cyc]
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        for x in cyc:
            m = (tp >= x - 5) & (tp <= x + 15)
            base = np.median(p[(tp >= x - 5) & (tp <= x - 2)]) if np.any((tp >= x - 5) & (tp <= x - 2)) else 0
            ax2.plot(tp[m] - x, p[m] - base, lw=1)
        for x, l in K:
            if l == "ENTRANCE_CLOSE": pass
        ax2.axvline(0, color="k", ls="--"); ax2.set_xlabel("s from ENTRANCE_OPEN marker"); ax2.set_ylabel("Δ hPa")
        ax2.set_title(f"{stem}: entrance cycles aligned"); fig2.tight_layout(); fig2.savefig(out / f"{stem}_cycles.png", dpi=120)
    if len(M):
        ax[3].plot((M[:, 0] - t0) / 1e9, M[:, 1], lw=0.8, color="purple"); ax[3].set_ylabel("|B| µT")
    colors = {"ENTRANCE_OPEN": "g", "ENTRANCE_CLOSE": "r", "INTERIOR_OPEN": "orange", "INTERIOR_CLOSE": "brown", "NORMAL_ACTIVITY": "gray",
              "LOCK_SOUND": "b", "CUE": "silver"}
    for axis in ax:
        for x, l in K: axis.axvline(x, color=colors.get(l, "k"), lw=0.8, alpha=0.7)
        for x, l in PH: axis.axvline(x, color="k", ls=":", lw=0.8)
    for x, l in PH: ax[0].text(x, ax[0].get_ylim()[1], l, fontsize=7, va="top")
    ax[-1].set_xlabel("time (s)"); fig.tight_layout(); fig.savefig(out / f"{stem}_overview.png", dpi=110)
    (out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
