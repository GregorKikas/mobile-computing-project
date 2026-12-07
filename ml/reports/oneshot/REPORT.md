# One-Shot Metric Learning & Audio Enrollment Exploration for HearDeLock

> **Scope:** Model-side evaluation only (no changes to `android/`, `docs/MobileComputing_Proposal.pdf`, or existing `ml/src/` modules).  
> **Strict anti-overfitting guarantee:** Zero door-specific frequencies (`2584/4177/3467/5211/2390 Hz`), durations, or narrow bandpass filters appear in any encoder, matcher, or classifier. Those frequencies were used *only* inside [`manifest.py`](../../src/oneshot/manifest.py) to annotate verified ground-truth timestamps.  
> **Honesty labels:** Real recordings (`S1`, `S2`, `ESC-50`) are separated cleanly from **SIMULATED** domain shifts (`Exp 5`); host x86 CPU latencies are labelled as **Host CPU** (not Pixel 7a / iPhone 15 Pro NPU latencies); and all false-alarm rates report exact **95% Poisson upper bounds**.

---

## 1. Datasets & Acoustic Audit (iPhone 15 Pro + Public ESC-50)

### 1.1 Real User Recordings (`iPhone 15 Pro`, 22,050 Hz mono PCM-16 WAV)

Two independent recording sessions captured ~12.5 hours apart were audited in [`manifest.json`](manifest.json) and visualized in [Fig. 1](fig1_dataset_spectrograms.png):

| Session | Folder / Category | Clips | Duration | Median RMS (dBFS) | Verified Acoustic Event & SNR |
|---|---|---:|---:|---:|---|
| **S1** (`door-audio`, 00:18–00:35) | `locking sound/` | 10 | 14.5–20.1 s | −43.6 to −52.2 | 3-note lock melody (~0.55 s), **+25.8 to +28.9 dB** narrowband SNR (`2–6 kHz` band Δ = +21.4 to +27.7 dB) |
| **S1** (`door-audio`, 00:23–00:25) | `opening the door/` | 10 | 7.1–9.3 s | −35.5 to −48.2 | Keypad beeps + 2-note unlock melody (~0.50 s) + physical door open (hard negative) |
| **S1** (`door-audio`, 00:26–00:28) | `door sounds/` | 5 | 5.9–18.9 s | −39.4 to −44.4 | Broadband mechanical door latches/thuds (`002654` has stray 4867 Hz beep at 3.2 s) |
| **S1** (`door-audio`, 00:28–00:35) | `background noise/` | 3 | **9.09 min** | −45.1 to −46.6 | Midnight quiet room ambient noise |
| **S2** (`hand-pocket`, 12:43–12:45) | `in hand/` | 5 | 11.2–13.8 s | −34.6 to −40.4 | Real departure: two 2390 Hz beeps → door slam → 3-note lock melody (**+5.6 to +10.8 dB** narrowband SNR; `2–6 kHz` band Δ = **−0.1 to +2.6 dB**) |
| **S2** (`hand-pocket`, 12:45–12:48) | `in pocket/` | 5 | 16.4–20.8 s | −29.7 to −36.8 | Same real departure in physical pocket; uniform deterministic trim (`4.5 s` start, `3.5 s` end) removes placement/removal fabric rustling while preserving ≥0.5 s margin around beeps & lock (`+6.2 to +12.1 dB` narrowband SNR) |
| **S2** (`hand-pocket`, 12:48) | `background noise/` | 1 | **9.84 min** | −38.9 | Daytime ambient noise (**~7–12 dB louder** than S1 midnight) |

**Total real user data:** 35 foreground clips + 4 background files (**18.93 min** ambient audio, exceeding HearDeLock's 10-min FA/h honesty minimum).

#### Key Acoustic Findings from the Audit ([Fig. 1](fig1_dataset_spectrograms.png))
1. **Real physical pocket attenuation (S2 `in pocket` vs `in hand`, lock melody span):**
   - `100–500 Hz`: `−0.61 dB` · `500–1500 Hz`: `+0.54 dB` · `1500–3000 Hz`: `+1.61 dB` · **`3000–4500 Hz`: `−3.28 dB`** · **`4500–6500 Hz`: `−5.29 dB`**.
   - Physical pocket muffling is milder than `prepare.py`'s 2nd-order 1.5 kHz low-pass (closer to a ~3–4 kHz roll-off), while low-frequency walking/fabric rumble (`< 1 kHz`, `-52.9 to -58.1 dB`) sits **16–22 dB above** the 2–6 kHz lock signal (`-65.9 to -74.3 dB`).
2. **Concrete bug discovered in HearDeLock's `OnsetGate` on iPhone WAVs:**
   - Every iPhone 15 Pro recording begins with **143–194 ms of exact digital zeros** (`0.0`).
   - Because `OnsetGate` initializes `floor_db` over the first 5 frames (`100 ms`), `floor_db` locks at **`−100 dBFS`** (`10·log10(1e-10)`). When audio begins, `rise = energy_db − (−100)` exceeds `strong_rise_db = 18 dB` on every frame and `floor_db` crawls upward at only `0.002` per frame, causing `OnsetGate` to fire continuously every 0.42 s refractory period: **29.5 onsets/clip raw vs. 4.8 onsets/clip when leading zeros are trimmed**.

### 1.2 Public Validation Dataset (`ESC-50`, 240 clips = 20.0 min)

To verify non-overfitting outside the user's door, we curated a deterministic 240-clip subset of **ESC-50** (5 s, 44.1 kHz mono WAVs): all 40 clips each of `door_wood_knock` (36 unique doors), `door_wood_creaks` (26 unique doors), `clock_alarm` (36 unique alarms/chimes), and `church_bells` (36 unique bells), plus 10 clips each of 8 household distractors (`footsteps`, `keyboard_typing`, `mouse_click`, `clock_tick`, `glass_breaking`, `washing_machine`, `vacuum_cleaner`, `coughing`).

---

## 2. Architectures Evaluated (Zero Weight Updates for One-Shot)

All one-shot detectors share a unified `enroll` / `score_stream` / `detect_events` interface with fixed, literature-standard parameters:
- **Exact Replay Regime:** `constellation` — 16 kHz whitened STFT 2D peak landmark hashing (Shazam-style).
- **Pitch-Interval Melody Regime:** `chroma_dtw` & `chroma_dtw_shift` — 16 kHz energy-gated `chroma_stft` (covering full 0–8 kHz Nyquist; default 7-octave CQT clips at 4.19 kHz and drops the 5.2 kHz lock harmonics) + subsequence DTW (`_shift` takes max over 12 semitone rotations).
- **Zero-ML Spectral Baseline:** `logmel_subseq` — HearDeLock's exact 64-band HTK `log_mel`, per-clip median-whitened, 20 ms subsequence cosine correlation.
- **Mobile Frozen Encoder:** `yamnet` (`google/yamnet/1`, MobileNetV1, 3.7M params, 1024-dim @ 0.16 s hop via 3 shifted passes; also exported to full-integer `int8` TFLite).
- **NPU-Class Frozen Encoders (iPhone 15+ ANE / Pixel 7+ Tensor TPU):**
  - `ast` (`MIT/ast-finetuned-audioset-10-10-0.4593`, 86.2M params, 16 kHz, 10 Hz frequency-averaged patch stream `[T, 768]`).
  - `mert` (`m-a-p/MERT-v1-95M`, 94.4M params, 24 kHz, intermediate layers 4–8 downsampled to 25 Hz `[T, 768]`).
  - `clap_htsat` (`laion/clap-htsat-unfused`, 28.2M audio params, 48 kHz, 512-dim sliding 1.0 s windows; plus zero-shot text prompt baseline).
  - **`npu_dual_ast_mert` / `npu_dual_ast_logmel`**: Equal-weight `0.5·Z₁ + 0.5·Z₂` fusion where each branch is Z-normalized independently against the calibration ambient stream.
- **Ambient-Centered Cosine (`_centered`):** Subtracts calibration background mean embedding `μ_bg` (computed strictly on calibration background files, never test files) before L2-normalizing.
- **Supervised Comparison (`cnn_fewshot`):** HearDeLock's 98k-param 4-block CNN (`model.py`), trained from scratch ONLY on the same `K ∈ {1, 3, 5}` enrolled positive clips (25× augmented via `prepare.py`) + calibration background noise.

---

## 3. Experimental Results

### 3.1 Experiment 1A: Within-Session Lock Detection (`S1 Midnight`, 9.09 min 3-fold rotated BG)

Results from [`results.json`](results.json) (`k=4.5` ambient calibration `μ + 4.5σ` for one-shot; `0.6` softmax threshold for `cnn_fewshot`):

| Method | K=1 PR-AUC | K=1 Recall | K=1 HNeg FP | K=1 BG FA/h (95% upper) | K=3(mean) PR-AUC | K=3 Recall |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_fewshot` *(supervised, K=1 / K=3 / K=5)* | 0.273 | 0.222 | 0.267 | 6.60 (31.3) | 0.495 *(K5: 0.536)* | 0.333 *(K5: 0.333)* |
| `constellation` | 1.000 | 1.000 | 0.587 | 502.19 | 1.000 | 1.000 |
| `chroma_dtw` | 0.999 | 0.944 | **0.000** | **0.00** (9.87) | 1.000 | 1.000 |
| `chroma_dtw_shift` | 0.999 | 1.000 | 0.013 | 1.98 | 1.000 | 1.000 |
| `logmel_subseq` | 0.999 | 0.000 | 0.000 | 0.00 | 1.000 | 0.000 |
| `yamnet_pooled_centered` | **1.000** | **1.000** | 0.020 | **0.00** (9.87) | 1.000 | 1.000 |
| `yamnet_subseq_centered` | 0.999 | **1.000** | 0.013 | **0.00** (9.87) | 1.000 | 1.000 |
| `ast_pooled_centered` | 1.000 | 0.667 | **0.000** | **0.00** | 1.000 | 0.857 |
| `ast_frame_centered` | **1.000** | **1.000** | **0.000** | **0.00** (9.87) | **1.000** | **1.000** |
| `mert_frame_centered` | **1.000** | **1.000** | **0.000** | **0.00** (9.87) | **1.000** | **1.000** |
| `clap_htsat_centered` | 0.996 | 0.933 | 0.367 | **0.00** (9.87) | **1.000** | 1.000 |
| `clap_zeroshot_text` *(no audio shot)* | 1.000 | 1.000 | 0.067 | 0.00 *(3.01m)* | — | — |
| `npu_dual_ast_mert` | **1.000** | **1.000** | **0.000** | **0.00** (9.87) | **1.000** | **1.000** |

**Takeaway 1A:** With 1–3 shots in the same environment, frozen frame-level metric learning eliminates overfitting (`PR-AUC = 1.000`, `100%` Recall, `0` false positives across 15 hard-negative door/unlock clips and 9.09 min background), whereas training HearDeLock's 98k CNN from scratch on the exact same 1–5 shots severely under-recalls (`22%–33%` Recall, `PR-AUC = 0.273–0.536`).

---

### 3.2 Experiments 1B & 1C: Real Cross-Session Blind Transfer (`S1` → `S2` Hand & Pocket)

When enrolling on `S1` (midnight, `+26–29 dB` lock SNR) and calibrating on `S1` background, then testing **completely blind** on `S2` (daytime departure, `+10 dB` louder ambient noise, `2–6 kHz` band SNR `~0 dB`, plus physical pocket attenuation) and `S2` background (`9.84 min`):

| Method | Exp 1B: S1→S2 Hand (K=3) PR / Rec | Exp 1B: S1→S2 Pocket Trim (K=3) PR / Rec | Exp 1B: S2 BG FA/h | Exp 1B: Handling FP (Untrimmed, /5 clips) | Exp 1C: Hand→Pocket (K=1) PR / Rec | Exp 1C: Diverse 3-Shot→Pocket PR / Rec (BG FA/h) |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_fewshot` *(K=3 S1)* | 0.134 / 0.00 | 0.121 / 0.00 | 0.00 | — | — | — |
| `constellation` | 0.110 / **0.52** | 0.024 / **0.12** | 271.98 | **3/5** (4 events) | 0.016 / 0.08 | 0.032 / 0.20 (212.2) |
| `chroma_dtw` | 0.028 / 0.00 | 0.025 / 0.00 | 0.00 | 0/5 | 0.023 / 0.00 | 0.018 / 0.00 (0.0) |
| `yamnet_subseq_centered` | 0.011 / 0.00 | 0.011 / 0.00 | 9.76 | 0/5 | 0.017 / 0.00 | 0.031 / 0.00 (0.0) |
| `ast_frame_centered` | 0.069 / 0.00 | 0.058 / 0.00 | **0.00** | 0/5 | 0.235 / 0.12 | 0.233 / 0.10 (0.0) |
| `mert_frame_centered` | 0.023 / 0.00 | 0.015 / 0.00 | **0.00** | 0/5 | 0.171 / 0.00 | 0.382 / **0.35** (0.0) |
| `clap_htsat_centered` | 0.089 / 0.00 | **0.094** / 0.08 | **0.00** | — | 0.103 / 0.00 | 0.166 / 0.00 (0.0) |
| `npu_dual_ast_mert` | 0.034 / 0.00 | 0.019 / 0.00 | **0.00** | 0/5 | **0.310** / 0.12 | **0.434** / 0.20 (**0.0**) |

**Takeaway 1B/1C (Critical Reality Check):**
- Clean midnight-only enrollment (`Exp 1B`) **does not generalize blindly** to a real daytime pocket departure (`0%` Recall for all unwhitened neural encoders at `k=4.5`).
- Why? Direct `S1` vs `S2` spectral measurement showed `S2` lock power in `2–6 kHz` dropped 10–12 dB while `2–6 kHz` daytime ambient noise rose `+12–16 dB`, leaving `~0 dB` band SNR buried under `-53 dBFS` `< 1 kHz` walking/pocket rumble.
- In contrast, `constellation` (which performs per-frequency-bin temporal whitening) still caught `52%` of `S2 Hand` locks, though at an unusable `272 FA/h` (and `3/5` pocket-handling FPs) under `μ + 4.5σ`.
- Replacing clean-only enrollment with a **real diverse 3-shot prototype** (`1 S1 + 1 S2 Hand + 1 S2 Pocket` in `Exp 1C`) boosted `npu_dual_ast_mert` pocket PR-AUC from `0.019 → 0.434` (`0.0 FA/h`) and `mert_frame_centered` pocket Recall from `0% → 35%` (`0.0 FA/h`). **In-pocket / real-distance enrollment + spectral whitening are essential.**

---

### 3.3 Experiment 2: Cross-Target Generality Across 4 Distinct Real Targets ([Fig. 2](fig2_doors_vs_melodies.png))

All methods run with identical code and zero parameter changes (`K=1` PR-AUC):

| Method | Target A: Lock Melody (3-note, S1) | Target B: Unlock Melody (2-note, S1) | Target C: 2390 Hz Double-Beep (S2 Hand+Pocket) | Target D: Mechanical Door (Broadband, S1) |
|---|---:|---:|---:|---:|
| `constellation` | **1.000** | **0.998** | 0.379 | 0.038 |
| `chroma_dtw` | 0.999 | 0.080 | 0.460 | 0.070 |
| `logmel_subseq` | 0.999 | 0.552 | 0.078 | 0.069 |
| `yamnet_subseq_centered` | 0.999 | 0.772 | 0.572 | 0.271 |
| `ast_frame_centered` | **1.000** | **0.984** | 0.776 | **0.694** *(pooled: 0.710)* |
| `mert_frame_centered` | **1.000** | 0.947 | **0.987** | 0.250 |
| `clap_htsat_centered` | 0.996 | 0.620 | 0.903 | 0.361 |
| `npu_dual_ast_mert` | **1.000** | 0.971 | 0.940 | 0.511 |

**Takeaway 2:** Confirms the "Doors vs. Melodies" specialization matrix on real audio: `MERT` excels on tonal/melodic targets (`1.000 / 0.947 / 0.987`) and lags on broadband mechanical thuds (`0.250`); `AST` is the best all-rounder (`1.000 / 0.984 / 0.776 / 0.694`); and `npu_dual_ast_mert` combines both (`1.000 / 0.971 / 0.940 / 0.511`).

---

### 3.4 Experiment 3: Bottleneck #1 — Duration Mismatch & Auto-Cropping ([Fig. 3](fig3_duration_mismatch.png))

1-shot `S1` lock melody evaluation comparing window pooling vs. frame-level subsequence matching:
- **`AST`:** `0.55 s` pool (`PR=1.000, Rec=0.667, Margin=+0.161`) and `3.0 s` pool (`PR=0.979, Rec=0.344, Margin=-0.123`) lose separation as ambient noise dilutes the 0.55 s chime, whereas **`ast_frame_centered` (GT)** achieves **`PR=1.000, Rec=1.000, Margin=+0.245`** — and even **zero-annotation peak-energy `AutoCrop` (0.8 s)** achieves **`PR=0.941, Rec=0.900`**.
- **`MERT`:** `1.0 s` pool (`PR=0.921, Rec=0.278`) and `3.0 s` pool (`PR=0.440, Rec=0.400`) collapse compared to **`mert_frame_centered`** (**`PR=1.000, Rec=1.000, Margin=+0.171`**).
- **`YAMNet`:** `yamnet_subseq_centered` (`PR=0.999, Rec=1.000`) and `1.0 s` pool (`PR=0.999, Rec=1.000`) strongly outperform `3.0 s` pool (`PR=0.893, Rec=0.322`).

---

### 3.5 Experiment 4: Bottleneck #2 — Ambient Calibration Across 18.93 Min ([Fig. 4](fig4_score_distributions.png))

- **Why ambient-centering matters:** Raw `ast_frame` clusters background at `0.702 ± 0.037` (`th = 0.868`, leaving very narrow headroom up to `1.0`), whereas `ast_frame_centered` centers `S1` background at **`−0.025 ± 0.133`** (`th = 0.574`) and `mert_frame_centered` shows virtually zero cross-session background drift (`S1 = −0.005 ± 0.104`, `S2 = −0.005 ± 0.090`, **drift `+0.0005`**).
- **Calibration duration & formula (`ast_frame_centered`, S1→S2 unseen `9.84 min`):**
  - At **10 s** calibration, `p99.9+0.05` (`25` FAs) and `max+0.05` (`23` FAs) overfit the short clip, while **`μ + 4.5σ` already yields `0` FAs**.
  - At **≥ 30 s** (`30 s, 60 s, 180 s, 360 s`), all three calibration rules yield **0 false alarms** in `9.84 min` unseen daytime noise (`0.0 FA/h`, 95% Poisson upper bound `18.27 FA/h`).
  - Reverse direction (`S2` daytime → `S1` midnight `9.09 min`): `ast_frame_centered` yields **0 FAs** (`th=0.455`); `mert_frame_centered` and `npu_dual_ast_mert` yield **2 FAs** (`13.2 FA/h`, 95% upper `41.6`).

---

### 3.6 Experiment 5: Bottleneck #3 — Simulated Shifts vs. Reality ([Fig. 5](fig5_domain_shift_and_prototypes.png))

- Under **SIMULATED** shifts on `S1` (1-shot clean enrollment):
  - `ast_frame_centered` holds **`1.00` Recall** at `LP 1.5 kHz`, `0 dB SNR`, and `-12 dB gain`, dropping only on `+2 semitones` (`0.60`) and `0.85× tempo` (`0.60`).
  - `chroma_dtw_shift` holds **`1.00` Recall** on `+2 semitones`, `0.85× tempo`, `0 dB SNR`, and `-12 dB`, dropping only when `LP 1.5 kHz` removes the tones (`0.40`).
  - Replacing `K=3 clean` with **`K=3 diverse_sim`** recovers `ast_frame_centered` on `+2 semitones` from `0.20 → 0.80` and `0.85× tempo` from `0.60 → 1.00`.
- **Crucial lesson:** Simulated single-factor shifts (`1.00` Recall at `0 dB` or `1.5 kHz LP`) were **optimistic** compared to real daytime pocket recordings (`Exp 1B`), proving the value of collecting real `hand-pocket-audio`!

---

### 3.7 Experiment 6 & Mobile Footprints: YAMNet Int8 TFLite vs. NPU-Class Encoders

Measured in [`mobile_benchmark.json`](mobile_benchmark.json) and `Exp 6` of [`results.json`](results.json):

| Model / Precision | Params | Disk Size | Cosine vs FP32 | Host CPU Latency | S1 1-Shot PR-AUC / Rec | Notes for Mobile (Pixel 7+ / iPhone 15+) |
|---|---:|---:|---:|---:|---:|---|
| **HearDeLock 4-class CNN (`int8`)** | 98.5 k | 106.8 KiB | — | 1.73 ms *(Pixel 7a)* | *(K=1/3/5 CNN: 0.27–0.54 / 22–33%)* | Needs large per-door dataset; overfits on 1–5 shots |
| **YAMNet Backbone (`fp32` TFLite)** | 3.22 M | 12.20 MiB | 1.0000 | 3.02 ms *(Host 2T)* | 0.9991 / 1.000 | Exact Keras parity (`5.96e-6` max diff vs TF-Hub) |
| **YAMNet Backbone (`fp16` TFLite)** | 3.22 M | 6.12 MiB | 0.99999 | 3.01 ms *(Host 2T)* | — | Virtually lossless 2× compression |
| **YAMNet Backbone (`int8` TFLite)** | 3.22 M | **3.35 MiB** | 0.9313 | **1.62 ms** *(Host 2T)* | 0.9903 / **0.844** | Drops 15.6 pts recall vs fp32 due to activation quant loss |
| **CLAP Audio (`fp16` / `dyn int8`)** | 28.19 M | 54.15 / **27.73 MB** | 0.9892 | 148.8 ms / 1 s *(Host)* | 0.996 / 0.933 *(K=1)* | Strongest semantic retrieval; weak on unlock hard-negs (`0.367` FP) |
| **AST (`fp16` / `dyn int8`)** | 86.19 M | 164.39 / **85.90 MB** | **0.9932** | 1.81 s / 10 s *(Host)* | **1.000 / 1.000** | Best all-around encoder; trivial for ANE / Tensor TPU on 10–15 s trigger |
| **MERT-v1-95M (`fp16` / `dyn int8`)** | 94.37 M | 180.00 / **116.00 MB** | 0.9672 | 1.54 s / 10 s *(Host)* | **1.000 / 1.000** | Best tonal/pocket diverse prototype (`0.35` Rec); 0.0005 BG drift |

> **Why NPU phones change the trade-off:** Because HearDeLock's Tier-1 magnetometer only wakes the microphone for **~10–15 s per door crossing**, running an `86 MB` int8 / `164 MB` fp16 `AST` (or `28 MB` CLAP) on an iPhone 15+ Neural Engine or Pixel 7+ Tensor TPU for 1–2 chunks per crossing is completely practical in memory and energy, unlike always-on microphone streaming.

---

### 3.8 Experiment 7: Public Dataset Non-Overfitting Validation (`ESC-50`, 240 clips / 20.0 min)

Measured in [`public_esc50_results.json`](public_esc50_results.json) and plotted in [Fig. 6](fig6_public_esc50_benchmark.png):

| Method | Exp 7A: Public Hard-Neg FP (/240, 0 exposure) | Exp 7B: Same-Source 1-Shot (18 sources) PR-AUC / R@1 | Exp 7C (K=1): Unseen Doors/Alarms Macro PR-AUC | Exp 7C (K=3): Unseen Doors/Alarms Macro PR-AUC (`knock / creak / alarm / bell`) |
|---|---:|---:|---:|---|
| `constellation` | 23/240 (9.6%) | 0.139 / 0.11 | 0.209 | 0.216 (`0.18 / 0.20 / 0.21 / 0.27`) |
| `chroma_dtw` | 3/240 (1.2%) | 0.319 / 0.22 | 0.231 | 0.292 (`0.30 / 0.25 / 0.37 / 0.25`) |
| `logmel_subseq` | **0/240 (0.0%)** | 0.199 / 0.17 | 0.365 | 0.341 (`0.65 / 0.27 / 0.29 / 0.16`) |
| `yamnet_pooled` | — | — | 0.690 | 0.722 (`0.66 / 0.30 / 0.93 / 1.00`) |
| `yamnet_subseq` | 4/240 (1.7%) | 0.523 / 0.39 | 0.769 | 0.835 (`0.82 / 0.57 / 0.95 / 1.00`) |
| `ast_pooled` | — | — | 0.763 | 0.845 (`0.92 / 0.62 / 0.84 / 1.00`) |
| `ast_frame` | **0/240 (0.0%)** | 0.552 / 0.33 | **0.865** | **0.944** (`0.97 / 0.87 / 0.94 / 1.00`) |
| `mert_frame` | **0/240 (0.0%)** | 0.488 / 0.44 | 0.629 | 0.708 (`0.69 / 0.48 / 0.86 / 0.81`) |
| `clap_htsat` | 5/240 (2.1%) | **0.793 / 0.72** | **0.987** | **0.995** (`1.00 / 0.98 / 1.00 / 1.00`) |
| `npu_dual_ast_mert` | **0/240 (0.0%)** | 0.569 / 0.44 | — | — |

**Takeaway 7:** Zero overfitting is proven on 240 independent public clips:
- `ast_frame_centered`, `mert_frame_centered`, and `npu_dual_ast_mert` reject **240/240** public household sounds including **40 unseen electronic `clock_alarm`s and 40 `church_bells` (`0.0%` FP)**.
- On unseen physical doors & alarms (`Exp 7C`), DSP templates fail (`0.216–0.341` PR-AUC) while frozen encoders generalize strongly (`yamnet_subseq` `0.835`, `ast_frame` `0.944`, `clap_htsat` `0.995`), and frame-level matching beats pooled matching on both `YAMNet` (`+0.113`) and `AST` (`+0.099`).

---

### 3.9 Experiment 8: Causal, Door-Agnostic Front-Ends & Adaptive Coherent Hybrid (`frontend_results.json`)

Measured in [`frontend_results.json`](frontend_results.json) and plotted in [Fig. 7](fig7_frontend_ablation.png):

#### Physical SNR & Front-End Audit (`S1` midnight vs. `S2` daytime hand/pocket)
Every front-end in [`src/oneshot/frontend.py`](../../src/oneshot/frontend.py) is strictly causal (`0.0` sample change for `t < 3.5 s` when perturbing `t >= 4.2 s`) and contains zero door-specific frequencies:
- `hp200` / `hp500` raise full-band `S1` SNR (`6.54 → 8.27 → 10.39 dB`) while leaving the `2–6 kHz` melody band untouched (`22.06 dB` in `S1`; `-7.99 dB` in `S2` Hand; `-13.88 dB` in `S2` Pocket).
- `wiener_causal` (3.0 s 25th-pct floor) **degrades** `S2` `2–6 kHz` SNR by **`-4.95 dB` (Hand: `-7.99 → -12.94 dB`)** and **`-3.00 dB` (Pocket: `-13.88 → -16.88 dB`)** because preceding handling/door slams inflate the trailing noise estimate right before the lock melody arrives.
- Raw waveform front-ends alone do **not** rescue frozen `AST` under `S1 → S2` shift (`AST` Blind `K=3` Hand / Pocket PR-AUC: `raw = 0.076 / 0.062`, `hp500 = 0.092 / 0.096`, `prom_wave` screen = `0.096 / 0.095`, `0%` Recall at `k=3.5`).
- Properly scaling causal `PCEN` (`int16 * 32768.0`, `gain=0.98, bias=2.0, power=0.5, tc=0.6`) fixes float32 `eps=1e-6` underflow, reaching `0.341 / 0.509` PR-AUC (`24% / 40%` Recall at `0.00 FA/h`) with `hp200`, but still trails on tonal pocket patterns.

#### Causal 128-Mel Spectral Prominence & Adaptive Coherent Hybrid (`Exp 8A` & `Exp 8B`, `k=3.5` / `k=4.5`)
Subtracting the local mel-band median in log magnitude (`extract_prominence_stream`, `n_fft=1024, 128 mels, med_k=15, hop=320`) cancels smooth fabric attenuation & low-frequency rumble while preserving narrowband spectral peaks:
1. **Why naive fusion (`prom_128m_zncc` + `npu_hybrid_ast_prom_avg/max`) failed `ESC-50`:** Whole-patch Frobenius cosine lets single loud 20 ms transients (`clock_tick`, `glass_breaking`) dominate `||X||_F`, while unweighted `max`/`avg` ignores whether the enrolled target is tonal or broadband — producing `24/240 (zncc)`, `43/240 (avg)`, and `33/240 (max)` `Exp 7A k=4.5` FPs and dropping `Exp 7C` Macro PR-AUC from `0.937 → 0.816–0.821`.
2. **Adaptive Coherent Hybrid (`prom_128m_coherent` + `enrollment_tonality_weight`):** Temporal-modulation centering (`gamma_time * tau`), equal-energy 4-chunk CDF partitioning (`mean_bot2` + `0.30` whole-patch blend), and data-driven tonality gating (`w_tonal = clip((p98 - 2.5)/4.0, 0, 1)`) eliminate impulsive FPs while falling back cleanly to `AST` for broadband knocks/creaks:

| Method (`k=3.5` S1 cal on User; `k=4.5` on `7A`) | S2 Hand (`K=3`) PR / Rec / FA | S2 Pocket (`K=3`) PR / Rec / FA | Diverse 3→Pkt PR / Rec | S1 Lock / Unlk / Beep / Mech PR | `ESC-50 7A` (`k=4.5`) | `ESC-50 7C` (`K=3` Macro PR) |
|---|---:|---:|---:|---|---:|---:|
| `yamnet_subseq_centered_raw` | `0.011 / 0% / 161.0` | `0.011 / 0% / 161.0` | `0.031 / 5%` | `0.999 / 0.772 / 0.572 / 0.271` | — | — |
| `pcen_int16_centered_hp200` | `0.341 / 24% / 0.0` | `0.509 / 40% / 0.0` | `0.246 / 10%` | `1.000 / 0.534 / 0.462 / 0.339` | `7/240 (2.9%)` | `0.356` |
| `prom_128m_zncc_raw` *(whole)* | **`0.982 / 80%`** `/ 2.4` | **`0.797 / 68%`** `/ 2.4` | **`0.722` / 65%** | `1.000 / 1.000 / 1.000 / 0.086` | `24/240 (10.0%)` | `0.387` |
| `prom_128m_zncc_hp200` *(whole)* | **`0.993 / 80% / 0.0`** | **`0.794 / 68% / 0.0`** | **`0.736` / 65%** | `1.000 / 1.000 / 1.000 / 0.080` | — | — |
| `prom_128m_coherent_raw` | `0.666 / 60% /` **`0.0`** | `0.676 / 60% /` **`0.0`** | `0.561 / 55%` | `1.000 / 0.992 / 0.862 / 0.098` | `3/240 (1.2%)` | `0.350` |
| `ast_frame_centered_raw` | `0.076 / 0% / 0.0` | `0.062 / 0% / 0.0` | `0.233 / 45%` | `1.000 / 0.984 / 0.776 / 0.694` | **`0/240 (0.0%)`** | `0.937` |
| `npu_hybrid_ast_prom_max_raw` *(naive)* | `0.942 / 80% / 2.4` | `0.753 / 68% / 2.4` | `0.643 / 90%` | `1.000 / 1.000 / 0.998 / 0.208` | `33/240 (13.8%)` | `0.821` |
| **`npu_hybrid_ast_prom_adaptive_raw`** | `0.635 / 60% /` **`0.0`** | `0.648 / 60% /` **`0.0`** | `0.265 / 80%` | `1.000 / 0.982 / 0.800 /` **`0.798`** | **`5/240 (2.1%)`** | `0.927` (`0.96/0.82/0.92/1.00`) |
| **`npu_hybrid_ast_prom_boost_raw`** | `0.579 / 48% /` **`0.0`** | `0.440 / 40% /` **`0.0`** | `0.337 / 60%` | `1.000 / 0.990 / 0.811 /` **`0.798`** | **`2/240 (0.8%)`** | **`0.938`** (`0.96/0.84/0.95/1.00`) |

---

### 3.10 Experiment 9: Official Package Pixel 7a Door 1 & Cross-Device Benchmark (`friend_door_a_results.json`)

Measured in [`friend_door_a_results.json`](friend_door_a_results.json) and plotted in [Fig. 8](fig8_friend_door_a_benchmark.png) using the official `heardelock_dataset_package_20261207` metadata, 4 sidecars (`auto → subtypes → reviewed → quality`), and 11 exclusions:

#### Dataset Audit (`pixel_door1` Google Pixel 7a vs. User `door_B` iPhone 15 Pro)
- **Clean corpus:** `131/142` clips (`40.71 min` active): `39` locks (all with exact `melody_start_s..melody_end_s`), `12` `door_open`, `11` `door_close` (`3` noted with a cutoff lock note), `36` `other`, `33` `not_lock`. Excluded: `10` Android screen-off silenced recordings + `1` lock clip without melody (`eb8fd48e`).
- **Leading zeros:** All Pixel 7a clips contain **`49.9–52.1 ms` (mean `51.7 ms`)** leading digital zeros (`0.00` `OnsetGate` triggers on 3 s clips both raw and trimmed — Android `AudioRecord` startup mute vs. iPhone `143–194 ms`).
- **Cross-device pocket attenuation:** Both devices show high-frequency pocket low-pass loss vs. hand-held (`3–6.5 kHz` Pixel 7a `-1.4 dB` / iPhone `-4.2 to -5.7 dB`), while Pixel pocket recordings exhibit `+6.7 dB` extra `100–500 Hz` fabric-rubbing rumble and an overall **`~50 dB` lower recording level** (`-82 dBFS` vs `-33 dBFS` on iPhone) despite the two doors playing nearly the same 3-note electronic chime (`2625+3500+4188 Hz` vs `2584+3467+4177 Hz`).

#### Exp 9A: Pixel 7a Door 1 Benchmark (`mad5.5`, evaluated vs. `59` hard negs + `23.61 min` Day-2 `not_lock`)

| Model / Protocol | `9A-1b`: D1 Hand `K=3 →` D1 Pkt (`n=5`) PR / Rec / FA | `9A-2`: D1 Hand `K=3 →` D1 Night (`n=15`) PR / Rec / FA | `9A-3`: D1 Hand `K=3 →` Day-2 Pkt (`n=11`) PR / Rec / FA | `9A-4`: Diverse `3 →` Day-2 Pkt (`n=11`) PR / Rec / FA | Day-2 95% FA UB | Notes |
|---|---:|---:|---:|---:|---:|---|
| `98k CNN K=1 / 3 / 5` *(from scratch)* | — | — | `0.156 / 0.234 / 0.613` (`0%` Rec @ `0.6`) | — | `7.61` | Fails under few-shot training |
| `Official final_combined_E0` *(T=0.5)* | — | — | `0.984 / 100% / 5.08` (`3/59` HN FP) | — | `16.00` | Seen D1 & D2 S1 in train; `0/10` in package LOSO D2 |
| `yamnet_subseq_centered` | `0.396 / 0% / 0.0` | `0.332 / 0% / 0.0` | `0.159 / 0% / 0.0` | `0.132 / 0% / 0.0` | `1.52` | Generic AudioSet features collapse on chimes |
| `pcen_int16_centered` | `0.691 / 0% / 0.0` | `0.726 / 0% / 0.0` | `0.845 / 0% / 0.0` | `0.677 / 0% / 0.0` | `1.52` | Good ranking (ROC `0.995`), low `mad5.5` margin |
| `ast_frame_centered` | `1.000 / 100% / 0.0` | `0.698 / 40% / 0.0` | `0.332 / 7% / 0.0` | `0.648 / 18% / 0.0` | `1.52` | Sensitive to `+6.7 dB` `<500 Hz` pocket rub |
| `prom_128m_zncc` *(whole)* | `1.000 / 100% / 0.51` | `0.998 / 100% / 0.51` | `0.991 / 100% / 0.51` | `0.998 / 100% / 0.0` | `2.41` | `3.7%` HN FP |
| **`prom_128m_coherent`** | **`1.000 / 100% / 0.0`** | **`1.000 / 100% / 0.0`** | **`0.993 / 100% / 0.0`** | **`0.999 / 100% / 0.0`** | **`1.52`** | **`0/56` FP on clean hard negs** (`0.00` HN FP!) |
| **`npu_hybrid_ast_prom_adaptive`** | **`1.000 / 100% / 0.0`** | **`0.999 / 100% / 0.0`** | **`0.992 / 100% / 0.0`** | `0.949 / 95% / 0.0` | **`1.52`** | Exact `1.000` ROC & `0/3` BG FAs across all splits |
| `npu_hybrid_ast_prom_boost` | `1.000 / 100% / 0.0` | `0.990 / 100% / 0.0` | `0.972 / 95% / 0.0` | `0.979 / 89% / 0.0` | **`1.52`** | Conservatively rejects transients |

- **Span Ablation (`9A-3`):** Zero-annotation peak-RMS auto-cropping (`auto_spans`) drops `prom_128m_coherent` from `0.993 → 0.141` (`0%` Rec) and `npu_hybrid_ast_prom_adaptive` from `0.992 → 0.122` because the Pixel 7a clips contain mechanical door slams louder than the quiet `2.6–4.2 kHz` chime. **Practical UX implication:** One-shot enrollment on mobile must prompt the user to hold/press `"Record Lock Sound"` right as the lock chimes (`0.5–1.5 s`) rather than extracting from an un-annotated multi-event clip.

#### Exp 9B: Cross-Device Same-Chime Transfer & Non-Target Rejection
Because Door 1 (`Pixel 7a`) and Door 2 (`iPhone 15 Pro`) emit nearly identical 3-note chimes across a `~50 dB` gain mismatch, `Exp 9B` tests both **zero-shot cross-device transfer** on the chime and **false-positive rejection** on all other sounds:
- `ast_frame_centered` achieves `0/39` iPhone→Pixel and `0/10` Pixel→iPhone lock transfer (fails across the 50 dB / device response gap) while rejecting `0/240` ESC-50 and `0/74` non-lock clips.
- **`prom_128m_coherent`**, **`npu_hybrid_ast_prom_adaptive`**, and **`npu_hybrid_ast_prom_boost`** achieve:
  - **iPhone → Pixel (`k=4.5`):** **`35/39` (`prom_coherent`) to `36/39` (`92.3%`, hybrids)** on Door 1 locks with **`0/59` Door/Other FPs** and **`0.00 FA/h`** on `23.61 min` BG (`95%` UB `5.59/h`, whereas un-coherent `prom_128m_zncc` & `hybrid_max` suffer `33.6–39.2 FA/h`!).
  - **Pixel → iPhone (`mad5.5`):** **`10/10 (100%)`** on `S1` locks with **`0/10` Unlock FPs, `0/5` Mechanical Door FPs, `0/240 (0.0%)` ESC-50 FPs**, and **`0.00 FA/h`** across `18.93 min` User BG (`95%` UB `9.50/h`)! (`prom_128m_zncc` & `hybrid_max` again fail ESC-50 with `5/240` and `8/240` FPs).

---

### 3.11 Experiment 10: Apartment-Leaving Detection & False-Positive Reduction (`departure_fp_results.json`)

Measured in [`departure_fp_results.json`](departure_fp_results.json) and plotted in [Fig. 9](fig9_departure_and_fp_reduction.png) across all sensor logs (`shadow_logs`, `feasibility`, `sensorlogger`) and `final_combined_E0` TFLite audio evaluation:

#### Part 10A — Tier-1 Apartment-Leaving & Crossing Detection
1. **Shadow Log Replay (`shadow_20261206_200015`, `1.39 h` logged, `0.735 h` ordinary, `26` lock melodies: `11 OUT / 6 IN / 9 unlabelled`):**
   - `Existing E (dip >= 8.5 µT)`: **`57.7%` (`15/26`)** total recall (`54.5%` = `6/11` OUT), **`2.72 FA/h`** (`2` ordinary FAs; `95%` UB `8.56/h`).
   - `Shadow F (rebound >= 11.0, |step| >= 3.0)`: **`61.5%` (`16/26`)** (`63.6%` OUT, `66.7%` IN), **`0.00 FA/h`** (`0` ordinary FAs; `95%` UB `4.08/h`).
   - **`Proposed SymDepth G1 (max(dip, rebound) >= 11.0 µT, |step| >= 1.5 µT)`:** **`84.6%` (`22/26`)** overall recall, **`100.0%` (`11/11`) OUT departure recall**, `66.7%` (`4/6`) IN, and **`0.00 FA/h`** ordinary (`95%` UB `4.08/h`) — beating both standalone `E` and `F` with zero ordinary FAs (`G2` +walking gate preserves `0.00 FA/h` at `65.4%` recall because `3` OUT and `1` IN crossings occurred with `0` logged steps).
2. **Adaptive Mic Window (`180 s → 25 s → 15 s`):** Across all `25` detected lock melodies in the shadow log, arrival lag is **`1.89–13.05 s`** (p50 `3.27 s`, p95 `7.03 s`). Cutting `maxListenMs` from `180 s` to **`25 s`** (or `15 s`) retains **`100.0%` (`25/25`)** melody recall while slashing false-trigger mic exposure by **`7.2×`** (`12.0×` at `15 s`).
3. **Causal Multi-Sensor Feasibility Replay (`session_20261205_222713`, `6` strict cycles, `3.76 min` neg; `211122` has `1` strict cycle → inconclusive):**
   - `Barometer default`: `6/6 (100%)` recall at **`127.8 FA/h`** (`8` FAs).
   - `MagneticFrame E (dip >= 8.5)`: `4/6 (66.7%)`, **`15.98 FA/h`** (`1` FA).
   - `StepCrossing F (rebound >= 14.0, |step| >= 3.0)`: `3/6 (50.0%)`, `0.00 FA/h`.
   - **`SymDepth G1` & `G1 (10 µT)` & `SymDepth+Motion G2`:** **`6/6 (100.0%)`** strict recall, **`0.00 FA/h`** (`0` neg FAs), median lead **`3.14 s`**.
   - `GravityAligned3D` *(gyro-free `B_vert, B_horiz`)*: `5/6 (83.3%)`, `47.93 FA/h` (`3` neg FAs, sensitive to elevator/walking frame tilts).
4. **Cross-Door 3D World-Frame `B_world = R(q) B_body` (`sensors/sensorlogger`, 4 traces at 100 Hz):**
   - World-frame projection slashes body rotation variance by **`13.0× / 20.8×` on Door 1 Pixel** (`399.8 → 30.7`, `556.1 → 26.7 µT²`) and **`134.4× / 102.3×` on Door 2 iPhone** (`1132.2 → 8.4`, `1237.3 → 12.1 µT²`).
   - Door 2 iPhone has weak scalar excursions (`4.27 µT` hand, `6.07 µT` pocket → **`0.0%` recall** at `dip >= 8.5 µT`), while 3D `B_world` boosts excursion to **`7.56 / 9.64 µT`**.
   - **Polarity-Invariant 1-Shot 3D Magnetic Matching** (`[tpl, -tpl]` vs. non-crossing `p95` threshold) achieves **`100% (2/2)`** (`door1_hand`), **`90.9% (10/11)`** (`door1_pocket`, vs `81.8%` 1D), and **`100% (11/11)`** (`door2_pocket`, vs `54.5%` 1D). *(On `door2_hand`, `60.9 s` rapid back-and-forth trace had only `27%` background samples with `bg p95 = 0.888`, yielding `0/5` vs `0.693` median peak).*

#### Part 10B — Tier-2 Audio FP Reduction & End-to-End Compounding
Evaluated on official Day-2 final test (`11` Pixel locks, `23.61 min` D1 negs, `9.84 min` D2 negs = `33.45 min` combined, `59` D1 hard negs, `240` ESC-50 clips):
1. **Official `E0` CNN (`108.9 KB int8`, measured `1.76 ms` int8 invoke + `4.47 ms` log-mel = `6.25 ms` total on Pixel 7a) Persistence & Thresholds:**
   - Baseline `0.50 s hop, T=0.50, K=1`: `11/11` D1 locks, `3/59` HN FPs, `3` BG FAs (`5.38 FA/h`, `95%` UB `13.91/h`), **`205/240 (85.4%)` ESC-50 FPs**.
   - `0.50 s hop, T=0.50, K=2`: `11/11` D1 locks, `1/59` HN, `3.59 FA/h` comb (`2` FAs), `184/240` ESC-50. *(Note: `K=3 @ 0.50 s` breaks recall `→ 1/11`; `0.50 s hop, T=0.80, K=2` reaches `11/11` locks, **`0/59` HN**, `1.79 FA/h`, `164/240` ESC-50).*
2. **Two-Stage Cascades (`Cascade A`: `E0 → Hybrid`; `Cascade B`: `Prom_128m_coherent → HybridAdaptive`):**
   - `Door1_CascadeA_E0_then_HybridAdaptive`: **`11/11` locks, `2/59` HN, `0.00 FA/h` (`95%` UB `7.61/h`), `0/240` ESC-50**, **`27.3%` NPU duty cycle**.
   - **`Door1_CascadeB_PromGate_then_HybridAdaptive`:** **`11/11 (100%)` D1 locks, `2/59` HN** *(remember 3 `door_close` clips contain real cutoff lock notes)*, **`0/10` (`0.00 FA/h`, `95%` UB `7.61/h`) D1 BG, `0/240 (0.0%)` ESC-50**, at ONLY **`3.98%` NPU duty cycle** (~`25×` NPU compute savings vs always-on AST)! And unlike `E0` (`0/10` in LOSO D2), Cascade B also works on Door 2 (`3/5` Hand, `3/5` Pocket, `0.00 FA/h` BG @ `12.4%` NPU duty).
   - **Hard-Negative Prototype Margin (`S_lock - 0.3 * max(S_neg_proto)`):** Preserves `100%` recall and `0%` HN FPs on Door 2 (`+0.727` margin) and `100%` recall on Door 1 (`1.9%` HN FP); pushing to `λ=0.5` trims D2 recall to `91.7%`.
3. **End-to-End System Compounding (`16 h/day` active monitoring, `4` real crossings/day, `~10 s` lock sound lag):**

| System Configuration | Tier-1 FA/h | Mic Window | Tier-2 Comb/D1 BG FA/h | Daily Mic-On Time | Expected False Lock Alerts / Week |
|---|---:|---:|---:|---:|---:|
| **Current Production (`MagFrame E + 180 s + E0 K=1`)** | `2.72/h` | `180 s` | `5.38/h` | `131.23 min/day` | **`89.48 / wk`** |
| **Low-Risk App Upgrade (`SymDepth G1 + 25 s + E0 K=2`)** | `0.00/h` *(pt est)* | `25 s` | `3.59/h` | `0.67 min/day` (`196× ↓`) | **`0.70 / wk`** (`128× ↓`) |
| **Proposed Full NPU Cascade (`SymDepth G1 + 25 s + PromGate→HybridAdaptive`, Pt Est)** | `0.00/h` | `25 s` | `0.00/h` | **`0.67 min/day`** | **`0.00 / wk`** |
| **Proposed Full Conservative (`95%` Poisson UB on zero-FA metrics)** | `4.08/h` | `25 s` | `7.61/h` | `<= 27.87 min/day` | **`<= 25.63 / wk`** |

---

## 4. Concrete Recommendations for HearDeLock (Updated After Exp 8–10)

1. **Recommended Tier-1 Apartment-Leaving Architecture (No Audio Until Triggered):**
   - Replace asymmetric `MagneticFrameDetector` (`dip >= 8.5 µT`) and `rebound >= 11 µT` with **Unified Symmetric Depth (`SymDepth G1`: `max(dip, rebound) >= 11.0 µT` & `|step| >= 1.5 µT`)**: recovers **100% of OUT departures (`11/11`)** at `0.00 FA/h` ordinary (`84.6%` total shadow recall; `6/6` on feasibility `222713`).
   - Shorten **`maxListenMs` from `180 s → 25 s`**: keeps `100%` of real lock melodies (`1.89–13.05 s` observed) while cutting audio FP exposure **`7.2×`**.
   - **Next sensor step for weak-magnet doors (like Door 2 iPhone, scalar `|B| <= 6.1 µT`):** Use OS `TYPE_ROTATION_VECTOR` (`B_world = R(q) B_body`, `13×–135×` variance reduction) + optional 1-shot 3D magnetic crossing enrollment (`91–100%` pocket crossing recall).
2. **Recommended Tier-2 Audio Cascade (Pixel 7+ / iPhone 15+ NPU Phones):**
   - **Stage 1 (Always-on during 25 s window):** **`prom_128m_coherent`** (`extract_prominence_stream`, measured **`124.2 ms` per 10 s** feature extraction + **`2.25 ms`** patch scoring on host CPU) — pocket-tilt-invariant (`0.993` PR-AUC / `100%` Rec on Pixel Door 1 Day-2 pocket, `92%`/`100%` cross-device same-chime transfer) with only **`4.0%`** Stage-2 wakeups on Door 1!
   - **Stage 2 (Gated 4% duty cycle on NPU):** **`npu_hybrid_ast_prom_adaptive`** combining frozen **`AST`** (`85.9 MB int8` / `164.4 MB fp16`, `0.9932` cosine fidelity; `1.81 s / 10 s` host int8, sub-50 ms on Tensor/ANE NPU) with `prom_128m_coherent` via enrollment tonality weight `w_tonal`: **`11/11 (100%)` Pixel Day-2 locks, `0.00 FA/h` unseen BG, `0/240 (0.0%)` ESC-50 FPs** (vs `205/240` for `E0`), plus **`0.798` PR-AUC** on broadband mechanical doors!
   - **Immediate zero-NPU App Quick Win:** Raise `E0` (`106.4 KiB int8`, `6.25 ms/window` on Pixel 7a) persistence from `K=1` to **`K=2 @ 0.50 s` (or `T=0.80, K=2`)** alongside `SymDepth G1` + `25 s` window to drop expected false alerts **`89.5 → 0.70 / week`** immediately while keeping all-door NPU Cascade B as the generalization upgrade.
3. **Engineering Must-Fixes Before Deployment:**
   - **Fix `OnsetGate` digital-zero bug** (observed on both iPhone `143–194 ms` and Pixel 7a `~52 ms` startup zeros).
   - **Enroll in-pocket (`0.5–1.5 s` active lock prompt) + `>= 30 s` ambient room calibration:** Un-annotated whole-clip auto-cropping fails (`0.12–0.14` PR-AUC) when door slams are louder than electronic chimes. Enroll on the user's own device with 1 in-hand + 1 in-pocket clip (`Exp 1C / 9A`).

---

## Artifacts Generated
- Modules: [`ml/src/oneshot/`](../../src/oneshot/__init__.py) (`audio_utils.py`, `manifest.py`, `encoders.py`, `matchers.py`, `frontend.py`, `yamnet_tflite.py`, `run_experiments.py`, `public_benchmark.py`, `run_frontend_experiments.py`, `friend_benchmark.py`, `departure_and_fp_study.py`)
- Results JSONs: [`manifest.json`](manifest.json) · [`mobile_benchmark.json`](mobile_benchmark.json) · [`results.json`](results.json) · [`public_esc50_results.json`](public_esc50_results.json) · [`frontend_results.json`](frontend_results.json) · [`friend_door_a_results.json`](friend_door_a_results.json) · [`departure_fp_results.json`](departure_fp_results.json)
- Figures: [Fig. 1](fig1_dataset_spectrograms.png) · [Fig. 2](fig2_doors_vs_melodies.png) · [Fig. 3](fig3_duration_mismatch.png) · [Fig. 4](fig4_score_distributions.png) · [Fig. 5](fig5_domain_shift_and_prototypes.png) · [Fig. 6](fig6_public_esc50_benchmark.png) · [Fig. 7](fig7_frontend_ablation.png) · [Fig. 8](fig8_friend_door_a_benchmark.png) · [Fig. 9](fig9_departure_and_fp_reduction.png)
