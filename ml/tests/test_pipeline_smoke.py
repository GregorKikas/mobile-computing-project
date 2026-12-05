"""End-to-end smoke test on synthetic data: validate -> windows -> model build. (Training is run
separately by `python -m src.training.train --root dataset/synthetic_smoke --run smoke`.)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_dataset_validates_and_builds_windows(tmp_path):
    subprocess.check_call([sys.executable, "-m", "src.dataset.make_synthetic_smoke", "--out", str(tmp_path), "--n", "3"], cwd=ROOT)
    from src.dataset.validate import validate, load_metadata
    rep = validate(tmp_path)
    assert rep["valid_clips"] == 18 and rep["synthetic"] and not rep["issues"]
    from src.training.prepare import build_windows, load_audio
    rows = load_metadata(tmp_path)
    X, y, g, ids = build_windows(rows, load_audio(rows), np.random.default_rng(0), train=True, n_aug=1)
    assert X.shape[1:] == (98, 64, 1) and len(X) == len(y)


def test_model_size():
    from src.training.model import build_model
    assert 80_000 <= build_model(0.0, 1.0).count_params() <= 120_000


def test_validator_flags_bad_files(tmp_path):
    import json, soundfile as sf
    (tmp_path / "clips" / "lock").mkdir(parents=True)
    sf.write(tmp_path / "clips/lock/a.wav", np.zeros(8000, np.int16) + 5, 16000, subtype="PCM_16")      # too short
    sf.write(tmp_path / "clips/lock/b.wav", np.zeros((48000, 2), np.int16) + 5, 16000, subtype="PCM_16")  # stereo
    (tmp_path / "clips/lock/c.wav").write_bytes(b"not a wav")
    meta = [{"id": k, "filename": f"clips/lock/{k}.wav", "label": "lock"} for k in "abcd"]
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    from src.dataset.validate import validate
    iss = validate(tmp_path)["issues"]
    assert "wrong_duration" in iss and "not_mono" in iss and "corrupted" in iss and "missing_file" in iss
