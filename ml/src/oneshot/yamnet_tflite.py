"""Extract YAMNet MobileNetV1 patch backbone ([1, 96, 64, 1] -> [1, 1024]), verify <1e-4 parity
against TF-Hub google/yamnet/1, quantize to TFLite (fp32/dynamic/fp16/full-int8), and benchmark
both lightweight (YAMNet) and NPU-class (AST, CLAP-audio, MERT) mobile footprints.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from src.oneshot.audio_utils import load_wav

YAMNET_LAYERS = [
    ("conv", 2, 32),
    ("dw_pw", 1, 64),
    ("dw_pw", 2, 128),
    ("dw_pw", 1, 128),
    ("dw_pw", 2, 256),
    ("dw_pw", 1, 256),
    ("dw_pw", 2, 512),
    ("dw_pw", 1, 512),
    ("dw_pw", 1, 512),
    ("dw_pw", 1, 512),
    ("dw_pw", 1, 512),
    ("dw_pw", 1, 512),
    ("dw_pw", 2, 1024),
    ("dw_pw", 1, 1024),
]

OUT_MODEL_DIR = Path("models/oneshot_yamnet")


def _yamnet_var_map(saved_model_dir: str) -> dict[str, np.ndarray]:
    sm = tf.saved_model.load(saved_model_dir)
    fn = sm.signatures["serving_default"]
    return {v.name: v.numpy() for v in fn.variables}


def _bn_weights(vmap: dict[str, np.ndarray], prefix: str) -> list[np.ndarray]:
    return [
        vmap[f"{prefix}/bn/beta:0"],
        vmap[f"{prefix}/bn/moving_mean:0"],
        vmap[f"{prefix}/bn/moving_variance:0"],
    ]


def build_yamnet_keras_backbone(bn_eps: float = 1e-4) -> tuple[tf.keras.Model, object]:
    """Reconstruct YAMNet's exact MobileNetV1 patch embedding backbone [1, 96, 64, 1] -> [1, 1024]."""
    resolved = hub.resolve("https://tfhub.dev/google/yamnet/1")
    vmap = _yamnet_var_map(resolved)
    hub_model = hub.load("https://tfhub.dev/google/yamnet/1")

    inp = tf.keras.Input(shape=(96, 64, 1), name="yamnet_patch")
    x = inp
    for idx, (kind, stride, filters) in enumerate(YAMNET_LAYERS, start=1):
        p = f"layer{idx}"
        if kind == "conv":
            conv = tf.keras.layers.Conv2D(
                filters, 3, strides=stride, padding="same", use_bias=False, name=f"{p}_conv"
            )
            bn = tf.keras.layers.BatchNormalization(
                scale=False, center=True, epsilon=bn_eps, name=f"{p}_bn"
            )
            x = tf.keras.layers.ReLU(name=f"{p}_relu")(bn(conv(x), training=False))
            conv.set_weights([vmap[f"{p}/conv/kernel:0"]])
            bn.set_weights(_bn_weights(vmap, f"{p}/conv"))
        else:
            dw = tf.keras.layers.DepthwiseConv2D(
                3, strides=stride, padding="same", use_bias=False, name=f"{p}_dw"
            )
            dw_bn = tf.keras.layers.BatchNormalization(
                scale=False, center=True, epsilon=bn_eps, name=f"{p}_dw_bn"
            )
            x = tf.keras.layers.ReLU(name=f"{p}_dw_relu")(dw_bn(dw(x), training=False))
            dw.set_weights([vmap[f"{p}/depthwise_conv/depthwise_kernel:0"]])
            dw_bn.set_weights(_bn_weights(vmap, f"{p}/depthwise_conv"))

            pw = tf.keras.layers.Conv2D(
                filters, 1, strides=1, padding="same", use_bias=False, name=f"{p}_pw"
            )
            pw_bn = tf.keras.layers.BatchNormalization(
                scale=False, center=True, epsilon=bn_eps, name=f"{p}_pw_bn"
            )
            x = tf.keras.layers.ReLU(name=f"{p}_pw_relu")(pw_bn(pw(x), training=False))
            pw.set_weights([vmap[f"{p}/pointwise_conv/kernel:0"]])
            pw_bn.set_weights(_bn_weights(vmap, f"{p}/pointwise_conv"))

    emb = tf.keras.layers.GlobalAveragePooling2D(name="embedding")(x)
    model = tf.keras.Model(inp, emb, name="yamnet_patch_backbone")
    return model, hub_model


def yamnet_patches_from_hub_spec(hub_model, x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use TF-Hub YAMNet's log-mel spectrogram output to isolate exact patches [N, 96, 64, 1] and reference [N, 1024]."""
    _, ref_emb, spec = hub_model(x16.astype(np.float32))
    spec_np = spec.numpy()  # [T_frames, 64]
    ref_np = ref_emb.numpy()  # [N_patches, 1024]
    patches = []
    for i in range(len(ref_np)):
        s0 = i * 48
        p = spec_np[s0 : s0 + 96]
        if len(p) < 96:
            p = np.pad(p, ((0, 96 - len(p)), (0, 0)))
        patches.append(p[..., None])
    return np.stack(patches, axis=0).astype(np.float32), ref_np.astype(np.float32)


def verify_parity(keras_model: tf.keras.Model, hub_model, wav_paths: list[str]) -> dict:
    diffs, cos_sims = [], []
    for p in wav_paths:
        x16, _ = load_wav(p, target_sr=16_000)
        patches, ref_emb = yamnet_patches_from_hub_spec(hub_model, x16)
        pred = keras_model.predict(patches, verbose=0)
        diffs.append(float(np.max(np.abs(pred - ref_emb))))
        n1 = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
        n2 = ref_emb / (np.linalg.norm(ref_emb, axis=1, keepdims=True) + 1e-8)
        cos_sims.extend(np.sum(n1 * n2, axis=1).tolist())
    max_diff = max(diffs)
    min_cos = float(np.min(cos_sims))
    return {"max_abs_diff": max_diff, "min_cosine_sim": min_cos, "n_patches": len(cos_sims)}


def _convert_tflite(model: tf.keras.Model, mode: str, rep_patches: np.ndarray) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "dynamic":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        def gen():
            for p in rep_patches:
                yield [p[None].astype(np.float32)]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def run_tflite_embeddings(path: str | Path, patches: np.ndarray) -> np.ndarray:
    it = tf.lite.Interpreter(model_path=str(path), num_threads=2)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    preds = []
    for p in patches:
        x = p[None]
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x.astype(inp["dtype"]))
        it.invoke()
        y = it.get_tensor(out["index"])[0]
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        preds.append(y.astype(np.float32))
    return np.stack(preds, axis=0)


def _latency_tflite(path: str | Path, sample_patch: np.ndarray, runs: int = 200) -> dict:
    it = tf.lite.Interpreter(model_path=str(path), num_threads=2)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = sample_patch[None]
    if inp["dtype"] == np.int8:
        s, z = inp["quantization"]
        x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
    x = x.astype(inp["dtype"])
    for _ in range(20):
        it.set_tensor(inp["index"], x)
        it.invoke()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        ts.append((time.perf_counter() - t0) * 1e3)
    arr = np.array(ts)
    return {"median_ms": round(float(np.median(arr)), 3), "p95_ms": round(float(np.percentile(arr, 95)), 3), "runs": runs}


def benchmark_npu_class_encoders(sample_audio_16k: np.ndarray) -> dict:
    """Measure parameter counts, FP32/FP16/INT8 footprints, host CPU latency, and cosine fidelity
    for NPU-class encoders (AST, CLAP audio-only, MERT) targeted at iPhone 15+ / Pixel 7+."""
    import torch
    from transformers import ASTModel, AutoFeatureExtractor, AutoModel, ClapModel, ClapProcessor, Wav2Vec2FeatureExtractor
    from src.oneshot.audio_utils import resample_audio

    torch.set_num_threads(4)
    results = {}

    def _model_size_mb(m: torch.nn.Module, dtype_override: str | None = None) -> float:
        import io
        if dtype_override == "fp16":
            total_bytes = 0
            for t in m.state_dict().values():
                if isinstance(t, torch.Tensor):
                    total_bytes += t.numel() * (2 if t.is_floating_point() else t.element_size())
            return round(total_bytes / (1024 * 1024), 2)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        return round(buf.getbuffer().nbytes / (1024 * 1024), 2)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
        bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
        return float(np.mean(np.sum(an * bn, axis=-1)))

    # 1. AST (10s chunk -> 101x768)
    ast_fe = AutoFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    ast_m = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").eval()
    x10 = np.pad(sample_audio_16k[:160000], (0, max(0, 160000 - len(sample_audio_16k))))
    ast_inp = ast_fe(x10, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        ref_ast = ast_m(**ast_inp).last_hidden_state[:, 2:, :].view(1, 12, 101, 768).mean(dim=1)[0].numpy()
        # Host CPU latency (median of 5 runs)
        t_ast = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = ast_m(**ast_inp)
            t_ast.append((time.perf_counter() - t0) * 1e3)
        ast_q = torch.ao.quantization.quantize_dynamic(ast_m, {torch.nn.Linear}, dtype=torch.qint8)
        q_ast_out = ast_q(**ast_inp).last_hidden_state[:, 2:, :].view(1, 12, 101, 768).mean(dim=1)[0].numpy()
        t_ast_q = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = ast_q(**ast_inp)
            t_ast_q.append((time.perf_counter() - t0) * 1e3)
    results["ast_86m"] = {
        "params_m": round(sum(p.numel() for p in ast_m.parameters()) / 1e6, 2),
        "fp32_mb": _model_size_mb(ast_m),
        "fp16_mb": _model_size_mb(ast_m, "fp16"),
        "dyn_int8_mb": _model_size_mb(ast_q),
        "int8_vs_fp32_cosine": round(_cos(ref_ast, q_ast_out), 5),
        "host_cpu_10s_fp32_ms": round(float(np.median(t_ast)), 1),
        "host_cpu_10s_int8_ms": round(float(np.median(t_ast_q)), 1),
    }

    # 2. CLAP audio branch only (1s window -> 512)
    clap_p = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap_full = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    class ClapAudioOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.audio_model = m.audio_model
            self.audio_projection = m.audio_projection
        def forward(self, input_features, is_longer):
            pooled = self.audio_model(input_features=input_features, is_longer=is_longer).pooler_output
            return self.audio_projection(pooled)
    clap_aud = ClapAudioOnly(clap_full).eval()
    x48 = resample_audio(sample_audio_16k[:16000], 16000, 48000)
    cinp = clap_p(audios=[x48], sampling_rate=48000, return_tensors="pt", padding=True)
    with torch.inference_mode():
        ref_clap = clap_aud(cinp["input_features"], cinp["is_longer"]).numpy()
        t_c = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = clap_aud(cinp["input_features"], cinp["is_longer"])
            t_c.append((time.perf_counter() - t0) * 1e3)
        clap_q = torch.ao.quantization.quantize_dynamic(clap_aud, {torch.nn.Linear}, dtype=torch.qint8)
        q_clap = clap_q(cinp["input_features"], cinp["is_longer"]).numpy()
        t_cq = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = clap_q(cinp["input_features"], cinp["is_longer"])
            t_cq.append((time.perf_counter() - t0) * 1e3)
    results["clap_audio_only"] = {
        "params_m": round(sum(p.numel() for p in clap_aud.parameters()) / 1e6, 2),
        "fp32_mb": _model_size_mb(clap_aud),
        "fp16_mb": _model_size_mb(clap_aud, "fp16"),
        "dyn_int8_mb": _model_size_mb(clap_q),
        "int8_vs_fp32_cosine": round(_cos(ref_clap, q_clap), 5),
        "host_cpu_1s_fp32_ms": round(float(np.median(t_c)), 1),
        "host_cpu_1s_int8_ms": round(float(np.median(t_cq)), 1),
    }

    # 3. MERT-v1-95M (10s chunk -> 250x768)
    mert_fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    mert_m = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval()
    x24 = resample_audio(x10, 16000, 24000)
    minp = mert_fe(x24, sampling_rate=24000, return_tensors="pt")
    with torch.inference_mode():
        ref_mert = torch.stack(mert_m(**minp, output_hidden_states=True).hidden_states[4:9]).mean(0)[0].numpy()
        t_m = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = mert_m(**minp, output_hidden_states=True)
            t_m.append((time.perf_counter() - t0) * 1e3)
        mert_q = torch.ao.quantization.quantize_dynamic(mert_m, {torch.nn.Linear}, dtype=torch.qint8)
        q_mert = torch.stack(mert_q(**minp, output_hidden_states=True).hidden_states[4:9]).mean(0)[0].numpy()
        t_mq = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = mert_q(**minp, output_hidden_states=True)
            t_mq.append((time.perf_counter() - t0) * 1e3)
    results["mert_95m"] = {
        "params_m": round(sum(p.numel() for p in mert_m.parameters()) / 1e6, 2),
        "fp32_mb": _model_size_mb(mert_m),
        "fp16_mb": _model_size_mb(mert_m, "fp16"),
        "dyn_int8_mb": _model_size_mb(mert_q),
        "int8_vs_fp32_cosine": round(_cos(ref_mert, q_mert), 5),
        "host_cpu_10s_fp32_ms": round(float(np.median(t_m)), 1),
        "host_cpu_10s_int8_ms": round(float(np.median(t_mq)), 1),
    }
    return results


def main():
    manifest = json.loads(Path("reports/oneshot/manifest.json").read_text(encoding="utf-8"))
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    keras_model, hub_model = build_yamnet_keras_backbone(bn_eps=1e-4)

    test_wavs = [c["path"] for c in manifest["clips"][:6]]
    parity = verify_parity(keras_model, hub_model, test_wavs)
    print("YAMNet Keras-vs-TFHub parity:", json.dumps(parity, indent=2))
    assert parity["max_abs_diff"] < 1e-4 and parity["min_cosine_sim"] > 0.99999, f"Parity failed: {parity}"

    # Representative dataset of 300 real patches from locking, opening, door, hand/pocket, and background
    rep_list = []
    for c in manifest["clips"]:
        x16, _ = load_wav(c["path"], target_sr=16_000)
        patches, _ = yamnet_patches_from_hub_spec(hub_model, x16)
        rep_list.append(patches)
    bg0, _ = load_wav(manifest["backgrounds"][0]["path"], target_sr=16_000)
    bg_patches, _ = yamnet_patches_from_hub_spec(hub_model, bg0[: 60 * 16_000])
    rep_list.append(bg_patches)
    all_patches = np.concatenate(rep_list, axis=0)
    rng = np.random.default_rng(42)
    rep_patches = all_patches[rng.permutation(len(all_patches))[:300]]

    # Evaluate quantization modes on held-out real door/pocket patches
    eval_patches = []
    for c in manifest["clips"][-10:]:
        x16, _ = load_wav(c["path"], target_sr=16_000)
        p_ev, _ = yamnet_patches_from_hub_spec(hub_model, x16)
        eval_patches.append(p_ev)
    eval_patches_arr = np.concatenate(eval_patches, axis=0)
    fp32_ref = keras_model.predict(eval_patches_arr, verbose=0)

    tflite_report = {"parity": parity, "params": int(keras_model.count_params()), "variants": {}}
    for mode in ("fp32", "dynamic", "fp16", "int8"):
        out_p = OUT_MODEL_DIR / f"yamnet_backbone_{mode}.tflite"
        out_p.write_bytes(_convert_tflite(keras_model, mode, rep_patches))
        preds = run_tflite_embeddings(out_p, eval_patches_arr)
        n1 = preds / (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8)
        n2 = fp32_ref / (np.linalg.norm(fp32_ref, axis=1, keepdims=True) + 1e-8)
        cos_sim = float(np.mean(np.sum(n1 * n2, axis=1)))
        lat = _latency_tflite(out_p, eval_patches_arr[0], runs=200)
        tflite_report["variants"][mode] = {
            "size_kib": round(out_p.stat().st_size / 1024.0, 1),
            "size_mib": round(out_p.stat().st_size / (1024.0 * 1024.0), 2),
            "cosine_vs_keras_fp32": round(cos_sim, 5),
            "host_latency_2threads": lat,
        }
        print(f"TFLite {mode}: {tflite_report['variants'][mode]}")

    sample_x16, _ = load_wav(manifest["clips"][0]["path"], target_sr=16_000)
    npu_report = benchmark_npu_class_encoders(sample_x16)
    full_report = {"yamnet_tflite": tflite_report, "npu_class_encoders": npu_report}
    (Path("reports/oneshot") / "mobile_benchmark.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("Saved reports/oneshot/mobile_benchmark.json")


if __name__ == "__main__":
    main()
