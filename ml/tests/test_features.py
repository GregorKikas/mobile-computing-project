from pathlib import Path

import numpy as np

from src.preprocessing.audio_io import read_wav
from src.preprocessing.features import N_FRAMES, N_MELS, log_mel, mel_filterbank
from src.preprocessing.onset import detect_onsets

PARITY = Path(__file__).resolve().parents[2] / "android" / "app" / "src" / "test" / "resources" / "parity"


def test_shapes():
    x = np.zeros(16000, np.float32)
    assert log_mel(x).shape == (N_FRAMES, N_MELS) == (98, 64)


def test_silence_is_log_eps():
    assert np.allclose(log_mel(np.zeros(16000)), np.log(1e-6), atol=1e-4)


def test_filterbank_matches_librosa_htk():
    import librosa
    ref = librosa.filters.mel(sr=16000, n_fft=512, n_mels=64, fmin=0, fmax=8000, htk=True, norm=None)
    assert np.abs(mel_filterbank() - ref).max() < 1e-6


def test_tone_lands_in_right_band():
    t = np.arange(16000) / 16000
    lm = log_mel(0.5 * np.sin(2 * np.pi * 1000 * t))
    fb = mel_filterbank(); centre = fb.argmax(1) * 16000 / 512
    assert abs(centre[lm.mean(0).argmax()] - 1000) < 100


def test_parity_vectors_are_current():
    x, sr, ch, _ = read_wav(PARITY / "parity_input.wav")
    ref = np.loadtxt(PARITY / "parity_logmel.csv", delimiter=",")
    assert np.abs(log_mel(x[:16000]) - ref).max() < 1e-4
    onsets = [int(v) for v in (PARITY / "parity_onsets.txt").read_text().split()]
    assert detect_onsets(x) == onsets
