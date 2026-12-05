"""Converts a trained run to TFLite: float32, dynamic-range and full-integer int8 (representative
log-mel windows from the training split), then compares size, macro-F1 and host CPU latency.
Writes models/<run>/model_{fp32,dynamic,int8}.tflite and quantization_report.{json,md}.

Usage: python -m src.quantization.quantize --run run1 [--runs 1000]
Host latency is NOT phone latency: on-device latency is measured in the app (Debug > benchmark).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import evaluate, predict_tflite


def convert(model, mode: str, rep: np.ndarray) -> bytes:
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "dynamic":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        def gen():
            for x in rep:
                yield [x[None].astype(np.float32)]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def latency(path: str, x: np.ndarray, runs: int) -> dict:
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=path, num_threads=2); it.allocate_tensors()
    i = it.get_input_details()[0]
    if i["dtype"] == np.int8:
        s, z = i["quantization"]; x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
    x = x[None].astype(i["dtype"])
    for _ in range(20):
        it.set_tensor(i["index"], x); it.invoke()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); it.set_tensor(i["index"], x); it.invoke(); t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--runs", type=int, default=1000)
    a = ap.parse_args()
    import tensorflow as tf
    d = Path("models") / a.run
    cfg = json.loads((d / "config.json").read_text())
    arr = np.load(d / "arrays.npz", allow_pickle=True)
    model = tf.keras.models.load_model(d / "model.keras")
    res = {}
    keras_probs = model.predict(arr["Xte"], verbose=0) if len(arr["yte"]) else None
    for mode in ("fp32", "dynamic", "int8"):
        p = d / f"model_{mode}.tflite"
        p.write_bytes(convert(model, mode, arr["Xrep"]))
        r = {"size_bytes": p.stat().st_size}
        if len(arr["yte"]):
            probs = predict_tflite(str(p), arr["Xte"])
            ev = evaluate(probs, arr["yte"], arr["idte"])
            r["macro_f1"] = ev["macro_f1"]; r["accuracy"] = ev["accuracy"]
            r["agreement_with_keras"] = float((probs.argmax(1) == keras_probs.argmax(1)).mean())
        r["host_latency"] = latency(str(p), arr["Xrep"][0], a.runs)
        res[mode] = r
        print(mode, r)
    it = tf.lite.Interpreter(model_path=str(d / "model_int8.tflite")); it.allocate_tensors()
    qi, qo = it.get_input_details()[0], it.get_output_details()[0]
    res["int8_io"] = {"input": {"shape": qi["shape"].tolist(), "dtype": str(qi["dtype"].__name__), "scale": float(qi["quantization"][0]), "zero_point": int(qi["quantization"][1])},
                      "output": {"shape": qo["shape"].tolist(), "dtype": str(qo["dtype"].__name__), "scale": float(qo["quantization"][0]), "zero_point": int(qo["quantization"][1])}}
    (d / "quantization_report.json").write_text(json.dumps(res, indent=2))
    L = [f"## Quantisation — {a.run}\n"]
    if cfg.get("synthetic_data"):
        L.append("> **SYNTHETIC SMOKE TEST — pipeline check only, NOT a result.**\n")
    L.append("| Model | Size (KiB) | Macro-F1 | Δ macro-F1 vs fp32 | Agreement w/ Keras | Host median (ms) | Host p95 (ms) |\n|---|---|---|---|---|---|---|")
    f0 = res["fp32"].get("macro_f1")
    for m in ("fp32", "dynamic", "int8"):
        r = res[m]; f = r.get("macro_f1")
        L.append(f"| {m} | {r['size_bytes'] / 1024:.1f} | {f if f is None else f'{f:.3f}'} | {'-' if f is None or f0 is None else f'{f - f0:+.3f}'} | "
                 f"{r.get('agreement_with_keras', '-') if not isinstance(r.get('agreement_with_keras'), float) else f'{r['agreement_with_keras']:.3f}'} | "
                 f"{r['host_latency']['median_ms']:.3f} | {r['host_latency']['p95_ms']:.3f} |")
    L.append(f"\nint8 size reduction vs fp32: {res['fp32']['size_bytes'] / res['int8']['size_bytes']:.2f}×")
    L.append(f"\nint8 I/O: `{json.dumps(res['int8_io'])}`")
    L.append("\nHost latency measured on the development PC (TFLite interpreter, 2 threads) — not phone latency.")
    (d / "quantization_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
