package com.heardelock.shadow

import com.heardelock.sensors.AudioClock
import com.heardelock.sensors.AutoFeasibilityAnalyzer
import com.heardelock.sensors.ToneDetector
import com.heardelock.sensors.TraceKinds
import com.heardelock.sensors.TraceRow

/**
 * Lock-melody references for the shadow test, taken ONLY from audio that the production microphone actually captured
 * during a normal monitoring episode. The audio stays in memory, is analysed when the episode ends and is then
 * discarded (never written to storage). Narrowband tone detector (same as the feasibility experiment):
 * MELODY groups with confidence ≥ 0.7 that contain the lock-melody signature of this door. Timestamps come from
 * AudioRecord boottime timestamps (least-squares fit).
 *
 * Rule (all must hold), from the lock melodies measured on the test door:
 *  - signature: the group contains ≈ 2.6 kHz and ≈ 3.5 kHz (every lock melody in both feasibility sessions of
 *    2026-12-05 and the shadow test of 2026-12-06 did; keypad/unlock groups such as 1563 + 2656 Hz never did — without
 *    this check a keypad sequence was mistaken for a lock melody in the replay of session 20261205_222713);
 *  - note set: at most [MAX_OFF_SET_FREQS] distinct frequency outside [LOCK_NOTES_HZ] (observed lock melodies:
 *    2625/3500 with 2094 and/or 4188, sometimes one extra 1750–1875 Hz tone);
 *  - length: at most [MAX_LOCK_NOTES] notes (observed 2–5).
 * The note-set and length checks were added after the 2026-12-06 shadow test, where an 18-note tune
 * (1625…3813 Hz, 7 frequencies) heard during the ordinary-activity period passed the signature check alone.
 */
object ShadowAudioReference {
    data class Melody(val tNanos: Long, val confidence: Double, val detail: String)
    data class Result(val startNanos: Long, val endNanos: Long, val clockQuality: String, val melodies: List<Melody>, val otherToneGroups: Int = 0,
                      /** Tone groups NOT accepted as lock melodies (diagnostic: e.g. a weak lock melody below the confidence threshold). */
                      val others: List<Melody> = emptyList())

    /** Lock-melody signature measured on the test door (Hz); a group must contain a tone within ±[SIGNATURE_TOL_HZ] of each. */
    val LOCK_SIGNATURE_HZ = listOf(2625.0, 3500.0)
    const val SIGNATURE_TOL_HZ = 150.0
    /** Notes of this lock's melody (Hz) measured in the 2026-12-05/06 recordings. */
    val LOCK_NOTES_HZ = listOf(2094.0, 2625.0, 3500.0, 4188.0)
    const val MAX_OFF_SET_FREQS = 1
    const val MAX_LOCK_NOTES = 6

    /** Note-set and length part of the rule (also used to re-check LOCK_MELODY rows of older logs from their detail text). */
    fun isLockNoteSet(notes: Int, distinctFreqs: List<Double>, signatureHz: List<Double> = LOCK_SIGNATURE_HZ): Boolean =
        notes <= MAX_LOCK_NOTES &&
            signatureHz.all { sig -> distinctFreqs.any { kotlin.math.abs(it - sig) <= SIGNATURE_TOL_HZ } } &&
            distinctFreqs.count { f -> LOCK_NOTES_HZ.none { kotlin.math.abs(f - it) <= SIGNATURE_TOL_HZ } } <= MAX_OFF_SET_FREQS

    /** Parses "MELODY 3 notes, 2625+3500+4188 Hz, …" (ToneDetector.Group.describe) into (notes, frequencies). */
    fun parseDescribe(detail: String): Pair<Int, List<Double>>? {
        val m = Regex("""(\d+) notes, ([0-9+]+) Hz""").find(detail) ?: return null
        return m.groupValues[1].toInt() to m.groupValues[2].split('+').mapNotNull { it.toDoubleOrNull() }
    }

    /** Lock-reference rule for one tone group (see the object comment). */
    fun isLockMelody(g: ToneDetector.Group, signatureHz: List<Double> = LOCK_SIGNATURE_HZ): Boolean =
        g.kind == ToneDetector.Kind.MELODY && g.confidence >= AutoFeasibilityAnalyzer.STRICT_CONF &&
            signatureHz.all { sig -> g.notes.any { kotlin.math.abs(it.freqHz - sig) <= SIGNATURE_TOL_HZ } } &&
            isLockNoteSet(g.notes.size, g.distinctFreqs, signatureHz)

    /** [clock]: (framePosition, bootNanos, fromTimestamp) pairs from AudioRecorder.onClock. Returns null if no clock pairs. */
    fun analyse(samples: ShortArray, n: Int, clock: List<Triple<Long, Long, Boolean>>, signatureHz: List<Double> = LOCK_SIGNATURE_HZ): Result? {
        val fit = AudioClock.fit(clock.map { (f, ns, ok) -> TraceRow(ns, TraceKinds.AUDIO_CLOCK, f.toDouble(), ns.toDouble(), if (ok) 1.0 else 0.0) }) ?: return null
        val x = FloatArray(n) { samples[it] / 32768f }
        val groups = ToneDetector.detect(x)
        fun isLock(g: ToneDetector.Group) = isLockMelody(g, signatureHz)
        val mel = groups.filter(::isLock).map { Melody(fit.toBootNanos(it.startSample), it.confidence, "lock-melody candidate: " + it.describe()) }
        val others = groups.filterNot(::isLock).map { Melody(fit.toBootNanos(it.startSample), it.confidence, "not a lock reference: " + it.describe()) }
        return Result(fit.toBootNanos(0), fit.toBootNanos(n.toLong()), fit.quality, mel, others.size, others)
    }

    /** Bounded in-memory buffer for one microphone episode (default cap 200 s). */
    class Buffer(capSeconds: Int = 200, rate: Int = 16_000) {
        private val data = ShortArray(capSeconds * rate)
        var size = 0
            private set
        val clock = ArrayList<Triple<Long, Long, Boolean>>()
        private var lastClockNs = 0L
        @Synchronized fun append(chunk: ShortArray, n: Int) {
            val k = minOf(n, data.size - size); if (k > 0) { System.arraycopy(chunk, 0, data, size, k); size += k }
        }
        @Synchronized fun onClock(frame: Long, ns: Long, ok: Boolean) {
            if (lastClockNs == 0L || ns - lastClockNs > 250_000_000L) { lastClockNs = ns; clock += Triple(frame, ns, ok) }
        }
        @Synchronized fun snapshot(): Triple<ShortArray, Int, List<Triple<Long, Long, Boolean>>> = Triple(data.copyOf(size), size, ArrayList(clock))
    }
}
