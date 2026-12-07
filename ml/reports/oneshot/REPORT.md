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

## 4. Concrete Recommendations for HearDeLock

1. **Recommended One-Shot Architecture (NPU Phone: iPhone 15+ / Pixel 7+):**
   - **Primary detector:** Frozen **`AST` 10 Hz frame-level subsequence cosine (`ast_frame_centered`)** (86M params, `85.9 MB` int8 / `164.4 MB` fp16, `0.9932` int8 cosine fidelity). It topped the general cross-target matrix (`1.000 / 0.984 / 0.776 / 0.694`), rejected `240/240` ESC-50 hard negatives (`0.0%` FP), generalized to unseen public doors/alarms (`0.944` PR-AUC), and works without human cropping (`0.941` PR-AUC via `AutoCrop`).
   - **Optional dual-branch add-on:** Equal-weight Z-normalized `AST + MERT` (or `AST + shift-invariant Chroma DTW` for zero-ML pitch/transposition invariance), and `CLAP` (`27.7 MB` audio int8) if semantic class retrieval ("any door knock/alarm") is desired alongside instance specificity.
   - **Ultra-light fallback (no NPU / strict size budget):** `YAMNet` MobileNetV1 backbone in `fp16` (`6.12 MiB`, `0.99999` cosine) rather than `int8` (`3.35 MiB`, `0.931` cosine, `−15.6` pts recall).
2. **Must-Fix Before On-Device Deployment (Cross-Device & Pocket Realities):**
   - **Fix `OnsetGate` leading-zero bug:** Clamp initial `floor_db` or ignore exact digital zeros (`energy_db <= -90`) during startup so `floor_db` never locks at `−100 dBFS` (reduced false onsets from `29.5 → 4.8`/clip).
   - **Enroll in-pocket + ambient-calibrate in-situ:** Require 2–3 enrollment shots *including at least one recorded in the user's pocket/carrying position* (`Exp 1C`) plus ≥ 30 s of ambient room calibration (`Exp 4`), and consider **per-band spectral whitening / high-pass (> 1 kHz)** before the encoder to suppress `< 1 kHz` pocket walking rumble (`−16 to −22 dB` SNR observed in `S2`).
   - **Cross-device note:** `S1` & `S2` were recorded on an **iPhone 15 Pro** (`22,050 Hz`), whereas the app runs on a **Pixel 7a** (`16,000 Hz`). Microphone frequency response and AGC differ between devices, so enrollment shots should always be captured on the target phone itself (which one-shot enrollment naturally supports!).

---

## Artifacts Generated
- [`manifest.json`](manifest.json) · [`mobile_benchmark.json`](mobile_benchmark.json) · [`results.json`](results.json) · [`public_esc50_results.json`](public_esc50_results.json)
- [Fig. 1: Dataset Spectrograms & Pocket Attenuation](fig1_dataset_spectrograms.png)
- [Fig. 2: Cross-Target Matrix & S1→S2 Transfer](fig2_doors_vs_melodies.png)
- [Fig. 3: Duration Mismatch & Auto-Cropping](fig3_duration_mismatch.png)
- [Fig. 4: Score Distributions & Ambient Calibration](fig4_score_distributions.png)
- [Fig. 5: Simulated Shift & Prototype Recovery](fig5_domain_shift_and_prototypes.png)
- [Fig. 6: Public ESC-50 Benchmark](fig6_public_esc50_benchmark.png)
