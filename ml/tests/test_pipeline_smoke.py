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
    assert rep["valid_clips"] == 15 and rep["synthetic"] and not rep["issues"]   # 3 x (lock, door_open, door_close) + 6 other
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


def test_four_classes_without_unlock():
    from src.preprocessing.features import CLASS_LABELS, LEGACY_LABELS
    from src.training.model import build_model
    assert CLASS_LABELS == ["lock", "door_open", "door_close", "other"]
    assert "unlock" in LEGACY_LABELS and "unlock" not in CLASS_LABELS
    assert build_model(0.0, 1.0).output_shape == (None, 4)


def test_legacy_unlock_clips_are_reported_excluded_and_not_relabelled(tmp_path):
    import json, soundfile as sf
    rng = np.random.default_rng(1)
    meta = []
    for i, lab in enumerate(["unlock", "other"]):
        (tmp_path / "clips" / lab).mkdir(parents=True)
        sf.write(tmp_path / f"clips/{lab}/{lab}{i}.wav", (rng.standard_normal(48000) * 1000).astype(np.int16), 16000, subtype="PCM_16")
        meta.append({"id": f"{lab}{i}", "filename": f"clips/{lab}/{lab}{i}.wav", "label": lab})
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    before = (tmp_path / "metadata.json").read_text()
    from src.dataset.validate import validate, to_markdown
    rep = validate(tmp_path)
    assert rep["valid_clips"] == 1 and rep["class_counts"]["other"] == 1
    assert rep["legacy_label_counts"] == {"unlock": 1}
    assert len(rep["issues"]["legacy_label_excluded"]) == 1 and "bad_label" not in rep["issues"]
    assert "Legacy labels" in to_markdown(rep)
    assert (tmp_path / "metadata.json").read_text() == before            # nothing relabelled or rewritten
    assert (tmp_path / "clips/unlock/unlock0.wav").exists()


def test_export_refuses_a_run_with_the_old_class_order(tmp_path, monkeypatch):
    import json, sys
    import pytest
    run = tmp_path / "models" / "old5"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"synthetic_data": False, "class_order": ["lock", "unlock", "door_open", "door_close", "other"]}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_android", "--run", "old5"])
    from src.export import export_android
    with pytest.raises(SystemExit, match="class order"):
        export_android.main()
