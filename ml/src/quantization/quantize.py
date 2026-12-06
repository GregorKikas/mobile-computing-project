"""FP32 baseline vs INT8 post-training quantisation (the project's optimisation step).

1. FP32: the trained Keras model converted to TFLite without optimisation.
2. INT8: full-integer post-training quantisation (int8 weights, activations, input and output) calibrated with a
   representative dataset of TRAINING windows (arrays.npz "Xrep"; never test data).
3. Validation: both models load in the TFLite interpreter; predictions are compared with Keras (agreement, max |dp|).
4. Both are evaluated by evaluate.py on exactly the same held-out test windows and test sessions.
5. Host latency (development PC, TFLite interpreter, 2 threads; NOT phone latency): model only, and log-mel
   preprocessing + model, on the same raw 1 s test windows; 20 warm-up runs, then --runs timed runs; median and p95.
On-device latency is measured on the Pixel 7a by the app (Experiments > benchmark) / ExperimentBenchmarkTest.

Writes models/<run>/model_{fp32,int8}.tflite, evaluation_{fp32,int8}.json, optimization_comparison.{json,md}.
Usage: python -m src.quantization.quantize --run bin1 [--runs 500]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import evaluate_run, plot_cm, predict_tflite, to_markdown
from src.preprocessing.features import SAMPLE_RATE, WINDOW_SAMPLES, log_mel


def convert(model, mode: str, rep: np.ndarray) -> bytes:
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        def gen():
            for x in rep:
                yield [x[None].astype(np.float32)]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def raw_test_windows(cfg: dict, arr) -> np.ndarray:
    """The raw int16 audio of the labelled test windows (same order as arrays.npz Xte)."""
    from src.preprocessing.audio_io import read_wav
    by_id = {r["id"]: r for r in cfg["recordings"]["test"]}
    cache, out = {}, []
    root = Path(cfg["dataset_root"])
    for rid, s in zip(arr["rte"].tolist(), arr["ste"].tolist()):
        if rid not in cache:
            fn = by_id[rid]["filename"]
            path = next(p for p in root.rglob(Path(fn).name))
            cache[rid] = read_wav(path)[0]
        x = cache[rid][int(s):int(s) + WINDOW_SAMPLES]
        out.append(np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16))
    return np.stack(out) if out else np.zeros((0, WINDOW_SAMPLES), np.int16)


def host_latency(path: str, raw: np.ndarray, runs: int) -> dict:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=path, num_threads=2); it.allocate_tensors()
    i = it.get_input_details()[0]
    def prep(x16):
        f = log_mel(x16.astype(np.float32) / 32768.0)[None, ..., None]
        if i["dtype"] == np.int8:
            s, z = i["quantization"]; f = np.clip(np.round(f / s + z), -128, 127).astype(np.int8)
        return f.astype(i["dtype"])
    feats = [prep(x) for x in raw]
    for k in range(20):                                     # warm-up
        it.set_tensor(i["index"], feats[k % len(feats)]); it.invoke()
    model_t, total_t = [], []
    for k in range(runs):
        x16 = raw[k % len(raw)]
        t0 = time.perf_counter(); f = prep(x16); t1 = time.perf_counter()
        it.set_tensor(i["index"], f); it.invoke(); t2 = time.perf_counter()
        model_t.append((t2 - t1) * 1e3); total_t.append((t2 - t0) * 1e3)
    q = lambda v: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}
    return {"device": "development PC (host), NOT the phone", "threads": 2, "warmup": 20, "runs": runs,
            "model_only": q(model_t), "preprocessing_plus_model": q(total_t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bin1")
    ap.add_argument("--runs", type=int, default=500)
    a = ap.parse_args()
    import tensorflow as tf
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    arr = np.load(d / "arrays.npz", allow_pickle=True)
    keras = tf.keras.models.load_model(d / "model.keras")
    kp = keras.predict(arr["Xte"], verbose=0)
    raw = raw_test_windows(cfg, arr)
    np.save(d / "test_windows_int16.npy", raw)
    res = {"run": a.run, "selected_model": cfg["selected_model"], "params": cfg["params"], "synthetic_data": cfg["synthetic_data"],
           "experimental": True, "test_windows": int(len(arr["yte"])), "calibration_windows": int(len(arr["Xrep"]))}
    for mode in ("fp32", "int8"):
        p = d / f"model_{mode}.tflite"
        p.write_bytes(convert(keras, mode, arr["Xrep"]))
        probs = predict_tflite(str(p), arr["Xte"])          # loads and runs the converted model
        ev = evaluate_run(d, lambda X, p=p: predict_tflite(str(p), X), mode)
        (d / f"evaluation_{mode}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        (d / f"evaluation_{mode}.md").write_text(to_markdown(ev), encoding="utf-8")
        plot_cm(ev["window"]["confusion_matrix"], d / f"confusion_{mode}.png", f"{a.run} ({mode})")
        res[mode] = {"size_bytes": p.stat().st_size,
                     "agreement_with_keras": float((probs.argmax(1) == kp.argmax(1)).mean()),
                     "max_abs_prob_diff_vs_keras": float(np.abs(probs - kp).max()),
                     "window": {k: ev["window"][k] for k in ("accuracy", "precision", "recall", "f1", "macro_f1", "confusion_matrix", "false_positives", "false_negatives")},
                     "session": {k: ev["session"][k] for k in ("detected", "positive_recordings", "missed", "false_early_events", "negative_recordings_with_false_event", "negative_recordings", "false_alarms_per_hour", "delay_s")},
                     "host_latency": host_latency(str(p), raw, a.runs)}
        print(mode, {k: v for k, v in res[mode].items() if k != "host_latency"}, res[mode]["host_latency"]["model_only"], flush=True)
    it = tf.lite.Interpreter(model_path=str(d / "model_int8.tflite")); it.allocate_tensors()
    qi, qo = it.get_input_details()[0], it.get_output_details()[0]
    res["int8_io"] = {"input": {"scale": float(qi["quantization"][0]), "zero_point": int(qi["quantization"][1])},
                      "output": {"scale": float(qo["quantization"][0]), "zero_point": int(qo["quantization"][1])}}
    f32, i8 = res["fp32"], res["int8"]
    res["size_reduction_percent"] = 100 * (1 - i8["size_bytes"] / f32["size_bytes"])
    res["host_model_latency_change_percent"] = 100 * (i8["host_latency"]["model_only"]["median_ms"] / f32["host_latency"]["model_only"]["median_ms"] - 1)
    res["device_latency"] = None   # filled from the Pixel 7a benchmark, never estimated
    (d / "optimization_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    fm = lambda v: "–" if v is None else f"{v:.3f}"
    L = [f"## FP32 vs INT8 — {a.run} ({cfg['selected_model']}, EXPERIMENTAL)\n", "Same held-out test windows and sessions for both models.\n",
         "| Metric | FP32 | INT8 |", "|---|---|---|",
         f"| Model size | {f32['size_bytes'] / 1024:.1f} KiB | {i8['size_bytes'] / 1024:.1f} KiB ({res['size_reduction_percent']:.1f} % smaller) |"]
    for k in ("accuracy", "precision", "recall", "f1", "macro_f1"):
        L.append(f"| {k} (window) | {fm(f32['window'][k])} | {fm(i8['window'][k])} |")
    L.append(f"| confusion [[TP FN] [FP TN]] | {f32['window']['confusion_matrix']} | {i8['window']['confusion_matrix']} |")
    L.append(f"| sessions: detected / lock recordings | {f32['session']['detected']}/{f32['session']['positive_recordings']} | {i8['session']['detected']}/{i8['session']['positive_recordings']} |")
    L.append(f"| sessions: negatives with false event | {f32['session']['negative_recordings_with_false_event']}/{f32['session']['negative_recordings']} | {i8['session']['negative_recordings_with_false_event']}/{i8['session']['negative_recordings']} |")
    L.append(f"| agreement with Keras | {f32['agreement_with_keras']:.3f} | {i8['agreement_with_keras']:.3f} |")
    for part in ("model_only", "preprocessing_plus_model"):
        L.append(f"| HOST {part.replace('_', ' ')} median / p95 (ms) | {f32['host_latency'][part]['median_ms']:.3f} / {f32['host_latency'][part]['p95_ms']:.3f} | "
                 f"{i8['host_latency'][part]['median_ms']:.3f} / {i8['host_latency'][part]['p95_ms']:.3f} |")
    L.append("| Pixel 7a latency | not yet measured | not yet measured |")
    L.append("\nHost latency is from the development PC, not the phone.")
    (d / "optimization_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
