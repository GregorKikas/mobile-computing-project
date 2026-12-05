"""Energy + spectral-flux onset gate -- mirror of android/.../audio/OnsetGate.kt.
Used to place 1 s training windows exactly where the phone places inference windows
([onset - 0.2 s, onset + 0.8 s))."""
from __future__ import annotations

import numpy as np

FRAME = 320
FFT = 512


class OnsetGate:
    def __init__(self, rise_db=9.0, strong_rise_db=18.0, flux_threshold=0.6, abs_min_db=-65.0,
                 refractory_frames=20, floor_alpha=0.05, initial_floor_db=-70.0):
        self.p = dict(rise_db=rise_db, strong_rise_db=strong_rise_db, flux_threshold=flux_threshold,
                      abs_min_db=abs_min_db, refractory_frames=refractory_frames, floor_alpha=floor_alpha)
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)
        self.floor_db = initial_floor_db
        self.prev = None
        self.refractory = 0
        self.frames = 0

    def process(self, frame: np.ndarray):
        p = self.p
        x = np.asarray(frame, dtype=np.float64)
        energy_db = 10 * np.log10(np.mean(x * x) + 1e-10)
        mag = np.abs(np.fft.rfft(x * self.window, n=FFT))
        flux = 0.0
        if self.prev is not None:
            flux = np.sum(np.maximum(0.0, mag - self.prev)) / (np.sum(self.prev) + 1e-9)
        self.prev = mag
        self.frames += 1
        rise = energy_db - self.floor_db
        onset = False
        if self.refractory > 0:
            self.refractory -= 1
        elif self.frames > 5 and energy_db > p["abs_min_db"] and (
                rise >= p["strong_rise_db"] or (rise >= p["rise_db"] and flux >= p["flux_threshold"])):
            onset = True
            self.refractory = p["refractory_frames"]
        if rise < p["rise_db"] / 2:
            self.floor_db += p["floor_alpha"] * (energy_db - self.floor_db)
        else:
            self.floor_db += 0.002 * (energy_db - self.floor_db)
        if self.frames <= 5:
            self.floor_db = energy_db if self.frames == 1 else self.floor_db + 0.5 * (energy_db - self.floor_db)
        return onset, energy_db, flux


def detect_onsets(samples: np.ndarray) -> list[int]:
    """Returns onset sample indices (frame starts) for a float signal."""
    gate = OnsetGate()
    out = []
    for i in range(0, len(samples) - FRAME + 1, FRAME):
        onset, _, _ = gate.process(samples[i:i + FRAME])
        if onset:
            out.append(i)
    return out
