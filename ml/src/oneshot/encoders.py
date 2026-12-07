"""Frozen feature & neural embedding extractors with disk caching under reports/oneshot/cache/.

Encoders (100% sound-agnostic):
  - dsp: HearDeLock log-mel (16 kHz, 64 HTK mels), STFT chromagram (16 kHz, 12-bin), constellation peaks
  - yamnet: TF-Hub google/yamnet/1 (16 kHz, 1024-dim @ 0.16 s hop via 3 shifted passes)
  - ast: MIT/ast-finetuned-audioset-10-10-0.4593 (16 kHz, 768-dim @ 10 Hz via 10 s overlapping chunks)
  - mert: m-a-p/MERT-v1-95M (24 kHz, 768-dim layers 4-8 @ 25 Hz via 10 s overlapping chunks)
  - clap: laion/clap-htsat-unfused (48 kHz, 512-dim sliding 1.0 s windows + text embeddings)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch

from src.oneshot.audio_utils import load_wav, resample_audio, trim_clip
from src.oneshot.matchers import extract_chroma_stream, extract_constellation_peaks
from src.preprocessing.features import log_mel

torch.set_num_threads(8)

CACHE_ROOT = Path("reports/oneshot/cache")

_MODELS: dict[str, object] = {}


def _get_yamnet():
    if "yamnet" not in _MODELS:
        import tensorflow_hub as hub
        _MODELS["yamnet"] = hub.load("https://tfhub.dev/google/yamnet/1")
    return _MODELS["yamnet"]


def _get_ast():
    if "ast" not in _MODELS:
        from transformers import ASTModel, AutoFeatureExtractor
        fe = AutoFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
        model = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").eval()
        _MODELS["ast"] = (fe, model)
    return _MODELS["ast"]


def _get_mert():
    if "mert" not in _MODELS:
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval()
        _MODELS["mert"] = (fe, model)
    return _MODELS["mert"]


def _get_clap():
    if "clap" not in _MODELS:
        from transformers import ClapModel, ClapProcessor
        proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        model = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
        _MODELS["clap"] = (proc, model)
    return _MODELS["clap"]


# ---------------------------------------------------------------------------
# Per-waveform extraction functions (no hardcoded frequencies or clip priors)
# ---------------------------------------------------------------------------

def extract_dsp_features(x16: np.ndarray, sr: int = 16_000) -> dict[str, np.ndarray]:
    """Extract log-mel (50 Hz), STFT chroma (50 Hz), and constellation peaks (62.5 Hz)."""
    lm = log_mel(x16)  # [T_10ms, 64]
    if len(lm) >= 2:
        n2 = (len(lm) // 2) * 2
        lm_20 = lm[:n2].reshape(-1, 2, lm.shape[1]).mean(axis=1).astype(np.float32)
    else:
        lm_20 = lm.astype(np.float32)
    t_lm = ((np.arange(len(lm_20)) * 2 + 1) * 160 + 200) / float(sr)

    chroma = extract_chroma_stream(x16, sr=sr, hop_length=320)  # 50 Hz
    t_chroma = (np.arange(len(chroma)) * 320) / float(sr)

    peaks, t_const = extract_constellation_peaks(x16, sr=sr, n_fft=1024, hop_length=256)
    peaks_arr = np.array(peaks, dtype=np.int32) if peaks else np.zeros((0, 2), dtype=np.int32)
    return {
        "logmel": lm_20,
        "logmel_t": t_lm.astype(np.float32),
        "chroma": chroma,
        "chroma_t": t_chroma.astype(np.float32),
        "const_peaks": peaks_arr,
        "const_t": t_const.astype(np.float32),
    }


def extract_yamnet_stream(x16: np.ndarray, sr: int = 16_000) -> dict[str, np.ndarray]:
    """Extract 0.16 s hop (6.25 Hz) YAMNet [T, 1024] stream via 3 shifted passes."""
    yamnet = _get_yamnet()
    offsets_s = [0.0, 0.16, 0.32]
    all_t, all_e = [], []
    min_samples = int(0.96 * sr)
    for off_s in offsets_s:
        i0 = int(round(off_s * sr))
        seg = x16[i0:]
        if len(seg) < min_samples:
            seg = np.pad(seg, (0, min_samples - len(seg)))
        _, emb, _ = yamnet(seg.astype(np.float32))
        emb_np = emb.numpy().astype(np.float32)
        ts = off_s + np.arange(len(emb_np), dtype=np.float32) * 0.48 + 0.48
        all_t.append(ts)
        all_e.append(emb_np)
    t_cat = np.concatenate(all_t, axis=0)
    e_cat = np.concatenate(all_e, axis=0)
    order = np.argsort(t_cat)
    dur_s = len(x16) / float(sr)
    keep = t_cat[order] <= dur_s + 0.24
    order = order[keep]
    return {"emb": e_cat[order].astype(np.float32), "t": t_cat[order].astype(np.float32)}


def extract_ast_stream(x16: np.ndarray, sr: int = 16_000) -> dict[str, np.ndarray]:
    """Extract 10 Hz [T, 768] AST temporal patch embeddings via overlapping 10.0 s chunks (stride 8.0 s)."""
    fe, model = _get_ast()
    chunk_len = int(10.0 * sr)
    stride_len = int(8.0 * sr)
    total_len = len(x16)

    if total_len <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, total_len - chunk_len + 1, stride_len))
        if starts[-1] + chunk_len < total_len:
            starts.append(total_len - chunk_len)

    # Collect chunks, batch in 4s for memory/speed
    chunk_waves = []
    for st in starts:
        seg = x16[st : st + chunk_len]
        if len(seg) < chunk_len:
            seg = np.pad(seg, (0, chunk_len - len(seg)))
        chunk_waves.append(seg.astype(np.float32))

    all_patches = []
    with torch.inference_mode():
        for b0 in range(0, len(chunk_waves), 4):
            batch = chunk_waves[b0 : b0 + 4]
            inp = fe(batch, sampling_rate=sr, return_tensors="pt")
            out = model(**inp)
            # Verified via ASTPatchEmbeddings: [B, 1212, 768] -> [B, 12_freq, 101_time, 768]
            patches = out.last_hidden_state[:, 2:, :].view(len(batch), 12, 101, 768).mean(dim=1)
            all_patches.append(patches.cpu().numpy().astype(np.float32))
    patch_chunks = np.concatenate(all_patches, axis=0)  # [N_chunks, 101, 768]

    # Stitch chunks cleanly: patch p covers center p*0.10 + 0.08 s
    dur_s = total_len / float(sr)
    if len(starts) == 1:
        emb = patch_chunks[0]
        ts = np.arange(101, dtype=np.float32) * 0.10 + 0.08
        valid = ts <= dur_s + 0.08
        return {"emb": emb[valid].astype(np.float32), "t": ts[valid].astype(np.float32)}

    # Multiple overlapping chunks: assign each patch to the chunk where it sits nearest the center
    out_embs, out_ts = [], []
    last_t = -1.0
    for idx, st in enumerate(starts):
        st_s = st / float(sr)
        ts = st_s + np.arange(101, dtype=np.float32) * 0.10 + 0.08
        lo = 0.0 if idx == 0 else (starts[idx] / float(sr) + 1.0)
        hi = dur_s + 0.08 if idx == len(starts) - 1 else (starts[idx + 1] / float(sr) + 1.0)
        m = (ts >= max(lo, last_t + 0.05)) & (ts < hi)
        if np.any(m):
            out_embs.append(patch_chunks[idx][m])
            out_ts.append(ts[m])
            last_t = float(ts[m][-1])
    return {
        "emb": np.concatenate(out_embs, axis=0).astype(np.float32),
        "t": np.concatenate(out_ts, axis=0).astype(np.float32),
    }


def extract_mert_stream(x24: np.ndarray, sr: int = 24_000) -> dict[str, np.ndarray]:
    """Extract 25 Hz [T, 768] MERT-v1-95M embeddings (avg layers 4-8, 3x downsampled from 75 Hz)."""
    fe, model = _get_mert()
    chunk_len = int(10.0 * sr)
    stride_len = int(8.0 * sr)
    total_len = len(x24)

    if total_len <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, total_len - chunk_len + 1, stride_len))
        if starts[-1] + chunk_len < total_len:
            starts.append(total_len - chunk_len)

    chunk_waves = []
    for st in starts:
        seg = x24[st : st + chunk_len]
        if len(seg) < max(sr, chunk_len if len(starts) > 1 else len(seg)):
            seg = np.pad(seg, (0, max(sr, chunk_len if len(starts) > 1 else len(seg)) - len(seg)))
        chunk_waves.append(seg.astype(np.float32))

    # Process chunk-by-chunk (length may differ if single short clip)
    dur_s = total_len / float(sr)
    out_embs, out_ts = [], []
    last_t = -1.0
    with torch.inference_mode():
        for idx, (st, seg) in enumerate(zip(starts, chunk_waves)):
            inp = fe(seg, sampling_rate=sr, return_tensors="pt")
            out = model(**inp, output_hidden_states=True)
            # Average transformer layers 4..8 (inclusive) -> [1, T_75hz, 768]
            hs = torch.stack(out.hidden_states[4:9], dim=0).mean(dim=0)[0]  # [T_75hz, 768]
            n3 = (hs.shape[0] // 3) * 3
            ds = hs[:n3].view(-1, 3, 768).mean(dim=1).cpu().numpy().astype(np.float32)
            st_s = st / float(sr)
            ts = st_s + np.arange(len(ds), dtype=np.float32) * 0.04 + 0.02
            if len(starts) == 1:
                valid = ts <= dur_s + 0.02
                return {"emb": ds[valid].astype(np.float32), "t": ts[valid].astype(np.float32)}
            lo = 0.0 if idx == 0 else (st_s + 1.0)
            hi = dur_s + 0.02 if idx == len(starts) - 1 else (starts[idx + 1] / float(sr) + 1.0)
            m = (ts >= max(lo, last_t + 0.02)) & (ts < hi)
            if np.any(m):
                out_embs.append(ds[m])
                out_ts.append(ts[m])
                last_t = float(ts[m][-1])
    return {
        "emb": np.concatenate(out_embs, axis=0).astype(np.float32),
        "t": np.concatenate(out_ts, axis=0).astype(np.float32),
    }


def extract_clap_stream(x48: np.ndarray, sr: int = 48_000, hop_s: float = 0.33, win_s: float = 1.0) -> dict[str, np.ndarray]:
    """Extract CLAP-HTSAT [T, 512] embeddings over sliding win_s windows."""
    proc, model = _get_clap()
    win = int(round(win_s * sr))
    hop = max(1, int(round(hop_s * sr)))
    if len(x48) < win:
        x48 = np.pad(x48, (0, win - len(x48)))
    starts = list(range(0, len(x48) - win + 1, hop))
    if starts[-1] + win < len(x48):
        starts.append(len(x48) - win)
    windows = [x48[s : s + win].astype(np.float32) for s in starts]
    ts = np.array([(s + win // 2) / float(sr) for s in starts], dtype=np.float32)

    feats = []
    with torch.inference_mode():
        for b0 in range(0, len(windows), 32):
            batch = windows[b0 : b0 + 32]
            inp = proc(audios=batch, sampling_rate=sr, return_tensors="pt", padding=True)
            f = model.get_audio_features(**inp).cpu().numpy().astype(np.float32)
            feats.append(f)
    return {"emb": np.concatenate(feats, axis=0).astype(np.float32), "t": ts}


def extract_clap_text_embeddings(prompts: list[str]) -> np.ndarray:
    proc, model = _get_clap()
    with torch.inference_mode():
        inp = proc(text=prompts, return_tensors="pt", padding=True)
        feats = model.get_text_features(**inp).cpu().numpy().astype(np.float32)
    return feats


# ---------------------------------------------------------------------------
# Unified disk caching for all manifest items
# ---------------------------------------------------------------------------

def _load_audio_for_item(item: dict, target_sr: int, trimmed: bool = False) -> np.ndarray:
    x, sr = load_wav(item["path"], target_sr=target_sr)
    if trimmed and item.get("trim_s"):
        s0, s1 = item["trim_s"]
        x = trim_clip(x, sr, start_s=s0, end_s=s1)
    return x


def get_cached(encoder: str, key: str, loader_fn) -> dict[str, np.ndarray]:
    d = CACHE_ROOT / encoder
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    data = loader_fn()
    np.savez_compressed(p, **data)
    return data


def build_all_caches(manifest: dict, include_encoders: tuple[str, ...] = ("dsp", "yamnet", "ast", "mert", "clap")) -> None:
    items = []
    for c in manifest["clips"]:
        items.append((c["id"], c, False, False))
        if c.get("trim_s"):
            items.append((f"{c['id']}_trimmed", c, True, False))
    for b in manifest["backgrounds"]:
        items.append((b["id"], b, False, True))

    for enc in include_encoders:
        t_start = time.perf_counter()
        n_computed = 0
        for idx, (key, item, trimmed, is_bg) in enumerate(items, 1):
            p = CACHE_ROOT / enc / f"{key}.npz"
            if p.exists():
                continue
            n_computed += 1
            if enc == "dsp":
                get_cached(enc, key, lambda it=item, tr=trimmed: extract_dsp_features(_load_audio_for_item(it, 16_000, tr)))
            elif enc == "yamnet":
                get_cached(enc, key, lambda it=item, tr=trimmed: extract_yamnet_stream(_load_audio_for_item(it, 16_000, tr)))
            elif enc == "ast":
                get_cached(enc, key, lambda it=item, tr=trimmed: extract_ast_stream(_load_audio_for_item(it, 16_000, tr)))
            elif enc == "mert":
                get_cached(enc, key, lambda it=item, tr=trimmed: extract_mert_stream(_load_audio_for_item(it, 24_000, tr)))
            elif enc == "clap":
                hop = 1.0 if is_bg else 0.50
                get_cached(enc, key, lambda it=item, tr=trimmed, h=hop: extract_clap_stream(_load_audio_for_item(it, 48_000, tr), hop_s=h))
            else:
                raise ValueError(f"Unknown encoder: {enc}")
            if n_computed % 5 == 0 or idx == len(items):
                print(f"[{enc}] {idx}/{len(items)} cached ({time.perf_counter() - t_start:.1f}s elapsed)")
        print(f"[{enc}] ready ({n_computed} newly computed in {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["dsp", "yamnet", "ast", "mert", "clap"])
    args = ap.parse_args()
    manifest = json.loads(Path("reports/oneshot/manifest.json").read_text(encoding="utf-8"))
    build_all_caches(manifest, include_encoders=tuple(args.encoders))
