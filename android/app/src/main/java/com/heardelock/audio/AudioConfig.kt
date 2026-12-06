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

    /** Streaming inference: every 1 s window [k * 0.5 s, k * 0.5 s + 1 s) of the microphone stream is classified
     *  (= features.py STREAM_HOP_SAMPLES; the Python training/evaluation windows use the same grid). */
    const val STREAM_HOP_SAMPLES = SAMPLE_RATE / 2

    /** One monitoring episode and the longest collection recording: 180 s. */
    const val MAX_RECORDING_SECONDS = 180
    const val MAX_RECORDING_SAMPLES = SAMPLE_RATE * MAX_RECORDING_SECONDS

    /** Legacy fixed-length collection clips (2026-12-05/06 recordings are exactly 3 s). */
    const val CLIP_SECONDS = 3
    const val CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

    /** Onset-gate frame (non-overlapping), 20 ms; only used for the live level / onset statistics. */
    const val ONSET_FRAME = 320
    const val PRE_ONSET_SAMPLES = 3_200

    /**
     * Binary model output order (must equal ml/src/preprocessing/features.py CLASS_LABELS). The model answers one
     * question: does this audio window contain the electronic LOCKING melody? Everything else (door opening/closing,
     * keypad tones, unlock melodies, footsteps, speech, background) is `not_lock`.
     */
    val CLASS_LABELS = listOf("lock", "not_lock")
    const val LOCK = "lock"
    const val NOT_LOCK = "not_lock"

    /** Optional negative-source metadata for `not_lock` recordings (never model classes). */
    val NEGATIVE_SUBTYPES = listOf("keypad", "unlock_melody", "door_open", "door_close", "background")

    /**
     * Every label the app has ever written -> (binary label, default negative subtype). Original labels are never
     * rewritten; mirrors ml/src/dataset/labels.py ORIGINAL_LABELS.
     */
    val ORIGINAL_LABELS: Map<String, Pair<String, String?>> = mapOf(
        "lock" to (LOCK to null),
        "not_lock" to (NOT_LOCK to null),
        "door_open" to (NOT_LOCK to "door_open"),
        "door_close" to (NOT_LOCK to "door_close"),
        "other" to (NOT_LOCK to null),
        "unlock" to (NOT_LOCK to "unlock_melody"),
    )

    fun binaryLabel(original: String): String? = ORIGINAL_LABELS[original]?.first

    /** Preliminary collection targets (recordings): see MODEL_EVALUATION.md "Further recordings". */
    val COLLECTION_TARGETS = mapOf(LOCK to 30, NOT_LOCK to 60)
    val SUBTYPE_TARGETS = mapOf("keypad" to 10, "unlock_melody" to 10)
}
