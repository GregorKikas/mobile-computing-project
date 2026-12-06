package com.heardelock.audio

/**
 * Single source of truth for the acoustic front-end on Android.
 * Mirrored exactly by ml/src/preprocessing/features.py (see MODEL_DEVELOPMENT.md, "Feature specification").
 * Changing any value here requires retraining and regenerating the parity vectors.
 */
object AudioConfig {
    const val SAMPLE_RATE = 16_000
    const val WIN_LENGTH = 400          // 25 ms analysis window
    const val HOP_LENGTH = 160          // 10 ms hop
    const val N_FFT = 512               // window zero-padded to 512 (right side)
    const val N_BINS = N_FFT / 2 + 1    // 257
    const val N_MELS = 64
    const val F_MIN = 0.0
    const val F_MAX = 8_000.0
    const val LOG_EPS = 1e-6

    /** Classifier input: 1 s of audio, no centre padding. */
    const val WINDOW_SAMPLES = SAMPLE_RATE
    const val N_FRAMES = 1 + (WINDOW_SAMPLES - WIN_LENGTH) / HOP_LENGTH   // 98

    /** On an onset at sample s, the classified window is [s - PRE_ONSET, s - PRE_ONSET + 1 s). */
    const val PRE_ONSET_SAMPLES = 3_200 // 0.2 s

    /** Data-collection clips. */
    const val CLIP_SECONDS = 3
    const val CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

    /** Onset-gate frame (non-overlapping), 20 ms. */
    const val ONSET_FRAME = 320

    /**
     * Sound classes = model output order (must equal ml/src/preprocessing/features.py CLASS_LABELS).
     * 2026-12-06: `unlock` was removed as a class. Unlock melodies and keypad tones are recorded as `other` (hard
     * negatives); the event logic only needs the lock sound (door_open / door_close are still used).
     */
    val CLASS_LABELS = listOf("lock", "door_open", "door_close", "other")

    /** Labels of earlier class sets. Clips with these labels are kept and exported unchanged, never relabelled, and excluded from training. */
    val LEGACY_LABELS = setOf("unlock")

    /** Preliminary demo targets per class (not a research dataset); `other` includes ≥ 10 unlock-melody / keypad clips. */
    val DEMO_TARGETS = mapOf("lock" to 10, "door_open" to 10, "door_close" to 10, "other" to 30)
}
