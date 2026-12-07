# One-Shot Audio Enrollment Exploration (Model Side)

> **Status:** Exploratory model-side study (no changes to `android/`, `docs/MobileComputing_Proposal.pdf`, or the existing 4-class CNN pipeline).  
> **Full data, plots, and tables:** [ml/reports/oneshot/REPORT.md](ml/reports/oneshot/REPORT.md).

## Question Explored

Can HearDeLock learn a user's specific lock melody or door sound from **1–3 examples with zero weight updates** (frozen metric learning), avoiding overfitting on a single lock and enabling few-shot enrollment on modern NPU-capable phones (**iPhone 15+ / Pixel 7+**)?

## Bottom-Line Findings (Measured Data Only)

1. **One-shot frozen encoders eliminate single-lock overfitting (`Exp 1A`, `S1` midnight, 9.09 min BG):**
   - Training HearDeLock's 98k CNN from scratch on `K = 1 / 3 / 5` positive clips + calibration background yields **`0.273 / 0.495 / 0.536` PR-AUC** (`22%–33%` Recall).
   - With **1 shot and zero training**, frame-level frozen encoders with ambient-centered cosine (`ast_frame_centered`, `mert_frame_centered`, `npu_dual_ast_mert`) achieve **`1.000` PR-AUC, `100%` Recall, `0%` Hard-Negative FP** (across 10 unlock/keypad + 5 mechanical door clips), and **`0.00 FA/h`** (`95%` Poisson upper bound `9.87 FA/h`).
2. **Real-world reality check — midnight enrollment vs. daytime hand/pocket departure (`Exp 1B` & `1C`):**
   - Recorded `S2` daytime audio (`hand-pocket-audio-2026-12-07.zip`, iPhone 15 Pro) has `+12–16 dB` louder `2–6 kHz` ambient noise and a quieter lock melody during departure (`~0 dB` `2–6 kHz` band SNR buried under `−53 dBFS` `< 1 kHz` pocket/walking rumble, plus `-3.28 dB` at `3–4.5 kHz` and `-5.29 dB` at `4.5–6.5 kHz` physical pocket attenuation).
   - Blind `S1 → S2` transfer with clean-only enrollment fails (`0%` Recall at `k=4.5` for unwhitened encoders; `constellation` hits `52%` in-hand / `12%` in-pocket at an unusable `272 FA/h` and `3/5` pocket-handling FPs).
   - Enrolling a **real diverse 3-shot prototype** (`1 S1 + 1 S2 Hand + 1 S2 Pocket`) boosts `npu_dual_ast_mert` pocket PR-AUC from `0.019 → 0.434` and `mert_frame_centered` pocket Recall from `0% → 35%` at **`0.00 FA/h`**, confirming that real in-pocket enrollment + spectral pre-whitening are needed.
3. **Zero overfitting verified on 240 public `ESC-50` clips (`20.0 min`, `Exp 7`) & 4 distinct user targets (`Exp 2`):**
   - **Public hard-negative rejection (`Exp 7A`, zero exposure to ESC-50):** `ast_frame_centered`, `mert_frame_centered`, and `npu_dual_ast_mert` produce **`0/240 (0.0%)` false alarms**, including across 40 electronic `clock_alarm`s and 40 `church_bells`.
   - **Same-source 1-shot retrieval (`Exp 7B`, 18 multi-take public doors/alarms/bells):** DSP baselines fail (`0.139–0.319` PR-AUC), while neural encoders reach `0.552` (`AST`), `0.569` (`AST+MERT`), and **`0.793` PR-AUC / `72%` R@1 (`CLAP`)**.
   - **Unseen doors & alarms (`Exp 7C`, `src_file`-grouped, `K=3`):** DSP templates fail (`0.216–0.341`), `AST frame` reaches **`0.944` macro PR-AUC** (`0.97` knock, `0.87` creak, `0.94` alarm, `1.00` bell), and `CLAP` reaches **`0.995` macro PR-AUC**.
4. **Engineering bottlenecks verified (`Exp 3–6`):**
   - **Duration mismatch (`Exp 3`):** Frame-level matching beats 3.0 s window pooling (`AST`: `1.000` vs `0.344` Recall; `MERT`: `1.000` vs `0.440` PR-AUC) and tolerates un-annotated `0.8 s` peak-energy auto-cropping (`AST PR-AUC = 0.941, Rec = 0.900`).
   - **Ambient calibration (`Exp 4`):** `≥ 30 s` of ambient noise yields `0` false alarms in unseen `9.84 min` daytime noise for `ast_frame_centered` (`μ + 4.5σ` works even at `10 s`, whereas `p99.9` and `max+margin` give `23–25` FAs at `10 s`).
   - **`OnsetGate` bug (`manifest.py`):** Digital-zero WAV headers (`143–194 ms`) lock `OnsetGate.floor_db` at `−100 dBFS`, causing `29.5` onsets/clip raw vs. `4.8`/clip trimmed.
5. **Mobile NPU Deployment Trade-Offs (iPhone 15+ / Pixel 7+):**
   - **`AST` (`86.2M`, `85.9 MB` dynamic int8 / `164.4 MB` fp16, `0.9932` cosine fidelity)** is the recommended NPU-phone backbone because Tier-1 magnetometer triggering only invokes it for ~10–15 s per door crossing.
   - **`YAMNet` (`3.22M`)** is the ultra-light fallback (`fp16` `6.12 MiB`, `0.99999` cosine preferred over `int8` `3.35 MiB`, `0.931` cosine, which loses `15.6 pts` recall).
6. **Causal Door-Agnostic Front-Ends & Adaptive Coherent Hybrid (`Exp 8`, `frontend_results.json`, `fig7`):**
   - Standard causal waveform front-ends (`hp200/500`, `wiener_causal`, `whiten_causal`, `prom_wave`) do **not** rescue blind `S1→S2` transfer on frozen `AST` (`0.076 → 0.096` PR-AUC, `0%` Rec; Wiener degrades `2–6 kHz` `S2` SNR by `-5.0 dB` Hand / `-3.0 dB` Pocket).
   - **Causal 128-mel Spectral Prominence (`prom_128m_coherent`, `frontend.py`) + Adaptive Tonality Weight (`npu_hybrid_ast_prom_adaptive`)** raises blind `S1→S2` Hand / Pocket Recall from `0% / 0%` → **`60% / 60%` at `0.00 FA/h`** (`0.635 / 0.648` PR-AUC), Diverse 3-Shot → `80%`, `S1 Mech Door` → **`0.798`** (beating `AST` `0.694`), while holding `ESC-50 7A` (`0` exposure) to **`5/240 (2.1%)`** (`Boost`: **`2/240, 0.8%`**) and `ESC-50 7C` Macro PR-AUC at **`0.927`** (`Boost`: **`0.938`** vs. naive `max` `33/240` & `0.821`).
7. **Official Package Pixel 7a Door 1 & Cross-Device Benchmark (`Exp 9`, `friend_door_a_results.json`, `fig8`):**
   - Across `131` clean Pixel 7a clips (`11` official exclusions), `98k CNN K=1/3/5` achieves `0.156/0.234/0.613` PR-AUC (`0%` Rec @ `0.6`) and official `final_combined_E0` gets `0.984` PR-AUC (`11/11` locks, `5.08 FA/h` on `23.6 min` Day-2 BG, `0/10` in package LOSO Door-2).
   - **`prom_128m_coherent` & `npu_hybrid_ast_prom_adaptive`** reach **`0.993 / 0.992` PR-AUC, `100%` Recall, `0.00 FA/h`** (`95%` UB `1.52/h`; `0/56` FP on clean hard negs for `prom_128m_coherent`) on Day-2 Pocket, and achieve **`92.3%` (`36/39`, `0.00 FA/h`)** iPhone→Pixel and **`100%` (`10/10`, `0/240` ESC-50)** Pixel→iPhone zero-shot transfer on the shared 3-note chime across a `~50 dB` phone gain gap.
8. **Apartment-Leaving Detection & Audio FP Reduction (`Exp 10`, `departure_fp_results.json`, `fig9`):**
   - **Tier-1 `SymDepth G1` (`max(dip, rebound) >= 11.0 µT, |step| >= 1.5 µT`):** `84.6%` (`22/26`) overall & **`100%` (`11/11`) OUT departure recall** at **`0.00 FA/h`** ordinary on `1.39 h` shadow logs (vs. `E` `57.7%` / `2.72 FA/h`, `F` `61.5%` / `0.00 FA/h`), **`6/6 (100%)` @ `0.00 FA/h`** on `feasibility 222713` (`E`: `4/6 @ 16.0/h`), plus `13×–134×` rotation-variance reduction via `B_world = R(q) B_body` (`91–100%` 1-shot 3D pocket crossing recall across both doors).
   - **Tier-2 Cascade B (`PromGate → HybridAdaptive`) + `25 s` Mic Window (`180 s → 25 s` retains `25/25 = 100%` melodies):** Achieves **`11/11` Pixel Day-2 locks, `0.00 FA/h` (`95%` UB `7.61/h`), `0/240` ESC-50 FPs** at **`4.0%` NPU duty cycle**, compounding expected false lock alerts from **`89.48/week` (`131.2 min/day` mic-on) → `0.70/week` (`0.67 min/day`, `SymDepth G1 + 25s + E0 K=2`) → `0.00/week` point estimate (`<= 25.63/week` 95% UB, `PromGate→HybridAdaptive`)**.

## Code & Artifacts Added (Model Side Only)
- Code: [ml/src/oneshot/](ml/src/oneshot/__init__.py) (`audio_utils.py`, `manifest.py`, `encoders.py`, `matchers.py`, `frontend.py`, `yamnet_tflite.py`, `run_experiments.py`, `public_benchmark.py`, `run_frontend_experiments.py`, `friend_benchmark.py`, `departure_and_fp_study.py`)
- Tests: [ml/tests/test_oneshot.py](ml/tests/test_oneshot.py) (`26 passed` total across `ml/tests/`)
- Reports & Plots: [ml/reports/oneshot/REPORT.md](ml/reports/oneshot/REPORT.md) (`fig1`–`fig9`, `manifest.json`, `mobile_benchmark.json`, `results.json`, `public_esc50_results.json`, `frontend_results.json`, `friend_door_a_results.json`, `departure_fp_results.json`)
