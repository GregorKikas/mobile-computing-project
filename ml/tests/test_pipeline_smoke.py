"""Binary lock / not_lock pipeline tests (synthetic fixtures only; no real recordings are needed)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT.parent / "android" / "app" / "src" / "test" / "resources" / "parity"


def _wav(path: Path, seconds: float, seed: int = 0):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = (np.random.default_rng(seed).standard_normal(int(seconds * 16000)) * 800).astype(np.int16)
    sf.write(path, x, 16000, subtype="PCM_16")
    return len(x)


def _dataset(tmp_path, rows):
    meta = []
    for i, (label, sec, extra) in enumerate(rows):
        fn = f"clips/{label}/{label}_{i}.wav"
        n = _wav(tmp_path / fn, sec, i)
        meta.append({"id": f"r{i}", "filename": fn, "label": label, "num_samples": n, "timestamp_ms": 1000 * i,
                     "phone_position": "pocket", "session_id": "s", **extra})
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    return meta


# ---------------------------------------------------------------- binary label mapping
def test_binary_classes_and_mapping():
    from src.dataset.labels import NEGATIVE_SUBTYPES, ORIGINAL_LABELS, binary_label
    from src.preprocessing.features import CLASS_LABELS
    assert CLASS_LABELS == ["lock", "not_lock"]
    assert binary_label("lock") == "lock"
    for orig in ("door_open", "door_close", "other", "unlock", "not_lock"):
        assert binary_label(orig) == "not_lock"
    assert binary_label("whatever") is None
    assert ORIGINAL_LABELS["unlock"][1] == "unlock_melody" and ORIGINAL_LABELS["door_close"][1] == "door_close"
    assert set(NEGATIVE_SUBTYPES) == {"keypad", "unlock_melody", "door_open", "door_close", "background"}
    assert not set(NEGATIVE_SUBTYPES) & set(CLASS_LABELS)          # subtypes are metadata, never classes


def test_loading_is_non_destructive_and_maps_labels(tmp_path):
    from src.dataset.labels import load_recordings
    _dataset(tmp_path, [("lock", 3, {"melody_start_s": 1.0, "melody_end_s": 1.5}), ("door_open", 3, {}), ("door_close", 3, {}),
                        ("other", 3, {}), ("unlock", 3, {}), ("not_lock", 3, {"negative_subtype": "keypad"})])
    before = (tmp_path / "metadata.json").read_text()
    recs = {r.id: r for r in load_recordings(tmp_path)}
    assert [recs[f"r{i}"].label for i in range(6)] == ["lock"] + ["not_lock"] * 5
    assert [recs[f"r{i}"].original_label for i in range(6)] == ["lock", "door_open", "door_close", "other", "unlock", "not_lock"]
    assert [recs[f"r{i}"].subtype for i in range(1, 6)] == ["door_open", "door_close", None, "unlock_melody", "keypad"]
    assert recs["r0"].melody == (1.0, 1.5)
    assert (tmp_path / "metadata.json").read_text() == before


def test_annotations_exclusions_and_unknown_labels(tmp_path):
    from src.dataset.labels import load_recordings
    _dataset(tmp_path, [("lock", 3, {}), ("other", 3, {}), ("door_close", 3, {})])
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"clips/lock/lock_0.wav": {"melody_start_s": 0.5, "melody_end_s": 1.0, "melody_source": "manual"},
                               "clips/other/other_1.wav": {"negative_subtype": "keypad"},
                               "clips/door_close/door_close_2.wav": {"melody_start_s": 2.7, "melody_end_s": 3.0}}))
    exc = tmp_path / "exc.json"; exc.write_text(json.dumps({"clips/other/other_1.wav": "ambiguous recording"}))
    recs = {r.id: r for r in load_recordings(tmp_path, [exc], [ann])}
    assert recs["r0"].melody == (0.5, 1.0) and recs["r0"].melody_source == "manual"
    assert recs["r1"].subtype == "keypad" and recs["r1"].excluded == "ambiguous recording"
    # a lock-melody interval inside a negative recording never becomes positive windows: it is an ambiguous region
    assert recs["r2"].melody is None and recs["r2"].ambiguous and recs["r2"].label == "not_lock"
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"clips/nope.wav": "x"}))
    with pytest.raises(ValueError):
        load_recordings(tmp_path, [bad])
    meta = json.loads((tmp_path / "metadata.json").read_text()); meta[0]["label"] = "mystery"
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_recordings(tmp_path)


# ---------------------------------------------------------------- windows
def test_window_grid_matches_android_and_never_pads():
    from src.training.windows import window_starts
    assert window_starts(15999) == []
    assert window_starts(16000) == [0]
    assert window_starts(48000) == [0, 8000, 16000, 24000, 32000]
    doc = json.loads((PARITY / "lock_event_vectors.json").read_text())
    for n, starts in doc["window_starts"].items():
        assert window_starts(int(n)) == starts


def test_window_labels_lock_boundary_and_background():
    from src.training.windows import AMBIGUOUS, LOCK, NOT_LOCK, window_label
    m = (1.8, 2.34)                                   # a real melody length (0.54 s)
    assert window_label(int(1.5 * 16000), m) == LOCK  # [1.5, 2.5) contains the whole melody
    assert window_label(int(2.0 * 16000), m) == AMBIGUOUS   # only 63 % of it
    assert window_label(0, m) == NOT_LOCK             # [0, 1) ends > 0.25 s before the melody
    assert window_label(int(0.5 * 16000), m) == NOT_LOCK    # [0.5, 1.5) ends 0.3 s before it (guard 0.25 s)
    assert window_label(int(1.0 * 16000), m) == AMBIGUOUS   # [1.0, 2.0) holds only 0.2 s of it
    assert window_label(0, None) == NOT_LOCK
    assert window_label(0, None, [(0.9, 1.0, "x")]) == AMBIGUOUS


def test_negative_windows_are_capped_per_recording():
    from src.dataset.labels import Recording
    from src.training.windows import labelled_windows
    r = Recording("a", "f", "p", "other", "not_lock", None, "pocket", "s", 0, 180 * 16000)
    assert len(labelled_windows(r)) == 359
    assert len(labelled_windows(r, cap_negatives=40)) == 40
    assert len(labelled_windows(r, cap_negatives=40, rng=np.random.default_rng(0))) == 40


def test_occasion_split_keeps_recordings_and_occasions_apart(tmp_path):
    from src.dataset.labels import load_recordings
    from src.training.train import split_dev_test, usable
    rows = [("lock", 3, {"melody_start_s": 1, "melody_end_s": 1.5}), ("other", 3, {}), ("lock", 3, {"melody_start_s": 1, "melody_end_s": 1.5}), ("other", 3, {})]
    meta = _dataset(tmp_path, rows)
    for i, m in enumerate(meta):
        m["timestamp_ms"] = 0 if i < 2 else 3 * 3600 * 1000     # two occasions 3 h apart
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    recs = usable(load_recordings(tmp_path))
    dev, test, kind = split_dev_test(recs)
    assert {r.occasion for r in dev}.isdisjoint({r.occasion for r in test})
    assert {r.id for r in dev}.isdisjoint({r.id for r in test}) and len(dev) + len(test) == 4
    assert "occ1" in kind


def test_lock_recording_without_melody_is_not_used(tmp_path):
    from src.dataset.labels import load_recordings
    from src.training.train import usable
    _dataset(tmp_path, [("lock", 3, {}), ("other", 0.5, {}), ("other", 3, {})])
    recs = load_recordings(tmp_path)
    assert [r.id for r in usable(recs)] == ["r2"]
    assert "needs annotation" in recs[0].excluded and "shorter" in recs[1].excluded


# ---------------------------------------------------------------- session replay / lock events
def test_lock_event_rule_dedup_stop_and_timeout():
    from src.evaluation.session import replay
    st = np.arange(8) * 0.5
    p = np.array([0.1, 0.9, 0.95, 0.9, 0.1, 0.9, 0.9, 0.1])
    ev = replay(st, p, 0.8, 1, stop_after_lock=False)
    assert len(ev) == 1 and ev[0].decision_s == 1.5 and ev[0].windows == 3    # one run = one event; second run in refractory
    assert len(replay(st, p, 0.8, 2, stop_after_lock=True)) == 1
    assert replay(st, p, 0.8, 2)[0].decision_s == 2.0
    assert replay(st, p, 0.99, 1) == []
    late = np.arange(400) * 0.5; pl = np.zeros(400); pl[370] = 1.0             # window at 185 s: after the 180 s timeout
    assert replay(late, pl, 0.5, 1) == []


def test_session_evaluation_outcomes():
    from src.evaluation.session import evaluate_sessions
    recs = [{"id": "p", "label": "lock", "melody": [2.0, 2.5], "duration_s": 3.0},
            {"id": "early", "label": "lock", "melody": [2.0, 2.5], "duration_s": 3.0},
            {"id": "n", "label": "not_lock", "melody": None, "duration_s": 180.0, "subtype": "keypad"}]
    st = np.arange(5) * 0.5
    probs = {"p": (st, np.array([0, 0, 0, 0.9, 0.1])), "early": (st, np.array([0.9, 0, 0, 0, 0])),
             "n": (np.arange(359) * 0.5, np.r_[np.zeros(100), 0.9, np.zeros(150), 0.9, np.zeros(107)])}
    ev = evaluate_sessions(recs, probs, 0.8, 1)
    assert ev["detected"] == 1 and ev["false_early_events"] == 1 and ev["negative_recordings_with_false_event"] == 1
    assert ev["false_events_continuing_mode"] == 2 and abs(ev["false_alarms_per_hour"] - 40.0) < 1e-6
    assert ev["recordings"][0]["delay_s"] == 0.5 and ev["by_subtype"]["keypad"]["false_lock_events"] == 1


def test_lock_event_parity_vectors_are_current():
    from src.evaluation.session import replay
    doc = json.loads((PARITY / "lock_event_vectors.json").read_text())
    for c in doc["cases"]:
        ev = replay(np.array(c["starts_s"]), np.array(c["p_lock"]), c["threshold"], c["consecutive"], c["stop_after_lock"])
        assert [{"decision_s": e.decision_s, "first_window_start_s": e.first_window_start_s} for e in ev] == c["events"], c["name"]


# ---------------------------------------------------------------- models, INT8, metrics, export
def test_model_candidates_output_two_classes():
    from src.training.model import CANDIDATES, build_model
    sizes = {k: build_model(0.0, 1.0, k).count_params() for k in CANDIDATES}
    assert all(build_model(0.0, 1.0, k).output_shape == (None, 2) for k in CANDIDATES)
    assert sizes["linear"] < 1000 < sizes["cnn_small"] < 20_000 < sizes["cnn"] < 120_000


def test_int8_conversion_and_inference(tmp_path):
    import tensorflow as tf
    from src.evaluation.evaluate import predict_tflite
    from src.quantization.quantize import convert
    from src.training.model import build_model
    rng = np.random.default_rng(0)
    X = rng.normal(-8, 2, (64, 98, 64, 1)).astype(np.float32); X[:32, :, 40:50] += 6        # "tone" vs no tone
    y = np.r_[np.zeros(32, int), np.ones(32, int)]
    m = build_model(float(X.mean()), float(X.var()), "linear")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss="sparse_categorical_crossentropy")
    m.fit(X, y, epochs=30, verbose=0)
    for mode in ("fp32", "int8"):
        p = tmp_path / f"{mode}.tflite"; p.write_bytes(convert(m, mode, X[:40]))
        probs = predict_tflite(str(p), X)
        assert probs.shape == (64, 2) and np.allclose(probs.sum(1), 1, atol=0.05)
        assert (probs.argmax(1) == m.predict(X, verbose=0).argmax(1)).mean() > 0.9
    it = tf.lite.Interpreter(model_path=str(tmp_path / "int8.tflite")); it.allocate_tensors()
    assert it.get_input_details()[0]["dtype"] == np.int8 and it.get_output_details()[0]["dtype"] == np.int8
    assert (tmp_path / "int8.tflite").stat().st_size < (tmp_path / "fp32.tflite").stat().st_size


def test_window_metrics_counts():
    from src.evaluation.evaluate import window_metrics
    y = np.array([0, 0, 1, 1, 1]); p = np.array([0.9, 0.2, 0.7, 0.1, 0.1])
    r = window_metrics(p, y, 0.5, subtype=np.array(["", "", "keypad", "keypad", "door_open"]))
    assert r["confusion_matrix"] == [[1, 1], [1, 2]] and r["false_positives"] == 1 and r["false_negatives"] == 1
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["by_subtype"]["keypad"]["false_positives"] == 1


@pytest.mark.parametrize("cfg,args,msg", [
    ({"synthetic_data": True, "class_order": ["lock", "not_lock"]}, ["--approve-production"], "synthetic"),
    ({"synthetic_data": False, "class_order": ["lock", "door_open", "door_close", "other"]}, ["--approve-production"], "class order"),
    ({"synthetic_data": False, "class_order": ["lock", "not_lock"]}, [], "approve-production"),
])
def test_monitoring_export_refusals(tmp_path, monkeypatch, cfg, args, msg):
    run = tmp_path / "models" / "x"; run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_android", "--run", "x", *args])
    from src.export import export_android
    with pytest.raises(SystemExit, match=msg):
        export_android.main()


def test_experiment_export_refuses_synthetic(tmp_path, monkeypatch):
    run = tmp_path / "models" / "x"; run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"synthetic_data": True}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_experiment", "--run", "x"])
    from src.export import export_experiment
    with pytest.raises(SystemExit, match="synthetic"):
        export_experiment.main()


# ---------------------------------------------------------------- dataset validation
def test_synthetic_dataset_validates_and_builds_windows(tmp_path):
    subprocess.check_call([sys.executable, "-m", "src.dataset.make_synthetic_smoke", "--out", str(tmp_path), "--n", "3"], cwd=ROOT)
    from src.dataset.labels import load_recordings
    from src.dataset.validate import validate
    from src.training.prepare import build_windows, load_audio
    rep = validate(tmp_path)
    assert rep["valid_clips"] == 9 and rep["synthetic"] and not rep["issues"]
    recs = load_recordings(tmp_path)
    w = build_windows(recs, load_audio(recs), np.random.default_rng(0), train=True, n_aug=1)
    assert w.X.shape[1:] == (98, 64, 1) and len(w.X) == len(w.y) and (w.y == 0).any() and (w.y == 1).any()
    assert set(np.unique(w.rec)) <= {r.id for r in recs}


def test_validator_flags_bad_files_and_durations(tmp_path):
    (tmp_path / "clips" / "lock").mkdir(parents=True)
    sf.write(tmp_path / "clips/lock/a.wav", np.zeros(8000, np.int16) + 5, 16000, subtype="PCM_16")       # 0.5 s: too short
    sf.write(tmp_path / "clips/lock/b.wav", np.zeros((48000, 2), np.int16) + 5, 16000, subtype="PCM_16")  # stereo
    (tmp_path / "clips/lock/c.wav").write_bytes(b"not a wav")
    _wav(tmp_path / "clips/lock/e.wav", 120)                                                                # 120 s: allowed
    meta = [{"id": k, "filename": f"clips/lock/{k}.wav", "label": "lock"} for k in "abcde"]
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    from src.dataset.validate import validate
    rep = validate(tmp_path)
    iss = rep["issues"]
    assert "wrong_duration" in iss and "not_mono" in iss and "corrupted" in iss and "missing_file" in iss
    assert rep["valid_clips"] == 1 and not any("e.wav" in s for s in iss["wrong_duration"])


# ---- Controlled-experiment options (2026-12-07): defaults must reproduce the bin1/bin2 recipe ----

def test_augment_defaults_are_unchanged_and_clipping_can_be_avoided():
    import numpy as np
    from src.training.prepare import augment
    x = (np.random.default_rng(0).normal(0, 0.02, 16000)).astype(np.float32)
    a = augment(x, np.random.default_rng(1), [])
    b = augment(x, np.random.default_rng(1), [], gain_db=6.0, avoid_clipping=False)
    assert np.array_equal(a, b)                                    # explicit defaults = old behaviour
    loud = (np.sin(np.arange(16000) / 3) * 0.9).astype(np.float32)
    y = augment(loud, np.random.default_rng(2), [], gain_db=20.0, avoid_clipping=True)
    assert np.max(np.abs(y)) <= 0.99 + 1e-6 and not np.any(np.abs(y) >= 1.0)


def test_background_mixing_hits_the_target_ratio():
    import numpy as np
    from src.training.prepare import melody_power, mix_background
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 16000); x[4000:12000] += 0.1 * np.sin(2 * np.pi * 2600 * np.arange(8000) / 16000)
    ref = melody_power(x, (0.25, 0.75)); n = rng.normal(0, 0.05, 16000)
    m = mix_background(x, ref, n, 10.0)
    added = m - x
    assert abs(10 * np.log10(ref / np.mean(added ** 2)) - 10.0) < 1e-6


def test_build_windows_snr_option_adds_copies_only_when_enabled():
    import numpy as np
    from src.dataset.labels import Recording
    from src.training.prepare import build_windows
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 48000).astype(np.float32)
    x[16000:24000] += (0.1 * np.sin(2 * np.pi * 3500 * np.arange(8000) / 16000)).astype(np.float32)
    r = Recording(id="a", filename="a.wav", path="a.wav", original_label="lock", label="lock", subtype=None, position="pocket",
                  session_id="s", timestamp_ms=0, num_samples=48000, melody=(1.0, 1.5))
    base = build_windows([r], {"a": x}, np.random.default_rng(1), train=True, n_aug=0)
    more = build_windows([r], {"a": x}, np.random.default_rng(1), train=True, n_aug=0,
                         aug={"snr_levels": [5, 10, 15, 20], "snr_pool": [rng.normal(0, 0.02, 32000)], "mel_powers": [1e-3]})
    n_lock, n_neg = int((base.y == 0).sum()), int((base.y == 1).sum())
    assert n_lock > 0 and n_neg > 0
    assert int((more.y == 0).sum()) == n_lock * (1 + 4)       # one copy per level for every lock window
    assert int((more.y == 1).sum()) == n_neg * 2              # one copy at a random level for every not_lock window
    assert np.max(np.abs(more.X)) < 1e9 and len(set(more.y)) == 2


def test_window_and_band_normalisation_cancel_gain():
    import numpy as np
    from src.training.model import build_model, pre_normalise
    rng = np.random.default_rng(0)
    X = rng.normal(-8, 2, (4, 98, 64, 1)).astype(np.float32)
    for norm in ("window", "band"):
        m = build_model(0.0, 1.0, "cnn_small", norm=norm)
        p1 = m.predict(X, verbose=0); p2 = m.predict(X + 4.6, verbose=0)   # +20 dB gain = +4.6 in ln-power log-mel
        assert np.allclose(p1, p2, atol=1e-5), norm
        assert np.allclose(pre_normalise(X, norm), pre_normalise(X + 4.6, norm), atol=1e-5)
    g = build_model(-8.0, 4.0, "cnn_small")
    assert not np.allclose(g.predict(X, verbose=0), g.predict(X + 4.6, verbose=0), atol=1e-3)   # global: level-dependent


def test_an_already_used_evaluation_occasion_is_refused_as_final_test(tmp_path):
    import json, pytest
    from types import SimpleNamespace
    from src.training.train import check_test_not_used
    h = tmp_path / "evaluation_history.json"
    h.write_text(json.dumps({"occ": {"status": "USED", "recordings": ["clips/lock/a.wav"]}}))
    check_test_not_used([SimpleNamespace(filename="clips/lock/b.wav")], h)              # new recordings: allowed
    check_test_not_used([], h)                                                         # no test set: allowed
    with pytest.raises(SystemExit):
        check_test_not_used([SimpleNamespace(filename="clips/lock/a.wav"), SimpleNamespace(filename="clips/lock/b.wav")], h)


def test_iphone_import_resamples_properly_splits_long_recordings_and_skips_unknown_folders(tmp_path, monkeypatch):
    import json, sys
    import numpy as np
    from scipy.io import wavfile
    from src.dataset import import_iphone
    src = tmp_path / "src"
    for folder in ("background noise", "in pocket"):
        (src / folder).mkdir(parents=True)
    sr = 22050; t = np.arange(int(sr * 200.0)) / sr                     # 200 s at 22.05 kHz, 3 kHz tone
    wavfile.write(src / "background noise" / "20261207-120000.wav", sr, (0.1 * np.sin(2 * np.pi * 3000 * t) * 32767).astype(np.int16))
    wavfile.write(src / "in pocket" / "20261207-120500.wav", sr, np.zeros(sr * 5, np.int16))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--out", str(out), "--door", "door_B"])
    import_iphone.main()
    rows = json.loads((out / "metadata.json").read_text())
    rep = json.loads((out / "import_report.json").read_text())
    assert [r["duration_s"] for r in rows] == [180.0, 20.0]                   # non-overlapping pieces <= 180 s
    assert [r["source_offset_s"] for r in rows] == [0.0, 180.0]
    assert all(r["label"] == "not_lock" and r["negative_subtype"] == "background" for r in rows)
    assert len(rep["skipped"]) == 1 and "in pocket" in rep["skipped"][0]["file"]  # unidentified content is never labelled
    fs, y = wavfile.read(out / rows[0]["filename"])
    assert fs == 16000 and y.dtype == np.int16
    spec = np.abs(np.fft.rfft(y[:16000].astype(float))); f = np.fft.rfftfreq(16000, 1 / 16000)
    assert abs(f[spec.argmax()] - 3000) <= 1.0                                 # pitch preserved by real resampling
    assert abs(np.sqrt(np.mean((y[:16000] / 32768.0) ** 2)) - 0.1 / np.sqrt(2)) < 0.005   # level kept as recorded


def test_confidence_gate_matches_the_phone_state_machine():
    import numpy as np
    from src.evaluation.session import replay
    st = np.arange(0, 20, 0.5)
    p = np.zeros(len(st))
    p[2], p[3] = 0.55, 0.99          # run 1: first window below the gate, then a strong window (merged into the rejected event)
    p[6] = 0.95                      # run 2 starts 2 s later: still inside the 5 s refractory of the rejected event
    p[20] = 0.90                     # run 3 at 10 s: a new event after the refractory period
    no_gate = replay(st, p, 0.5, 1, stop_after_lock=False)
    assert [round(e.decision_s, 1) for e in no_gate] == [2.0, 11.0]          # run 2 is blocked by the refractory period anyway
    gated = replay(st, p, 0.5, 1, stop_after_lock=False, min_confidence=0.6)
    assert [round(e.decision_s, 1) for e in gated] == [11.0]                  # run 1 rejected (0.55 at emission), not rescued by 0.99
    assert replay(st, p, 0.5, 1, stop_after_lock=True, min_confidence=0.6)[0].decision_s == 11.0
    assert replay(st, p, 0.5, 1, stop_after_lock=False, min_confidence=None) == no_gate   # default unchanged
