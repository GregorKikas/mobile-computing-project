package com.heardelock.audio

import java.util.Locale

/**
 * Microphone-silencing evidence for one capture (pure Kotlin, unit-tested).
 *
 * Android does not stop an AudioRecord whose app loses microphone access (for example, an app without a microphone
 * foreground service whose screen turns off). It keeps the recording "running" and delivers buffers of exact zeros
 * ("client silenced"). read() still returns full counts, so the gap is only visible:
 *  - through AudioRecordingConfiguration.isClientSilenced() callbacks ([SilenceTracker]); and
 *  - as runs of exact-zero samples in the audio ([DigitalSilence]).
 *
 * Diagnosed on 2026-12-06: 10 of 14 Collect recordings had 2.8–177 s of exact zeros. They lined up with
 * Android's "silenced" events to about 50 ms. Real room noise on this phone's UNPROCESSED microphone is −60 to −90 dBFS
 * and never contains 100 ms of exact zeros. The only exact zeros in normal recordings are the first ~52 ms after the
 * microphone starts.
 */
class SilenceTracker {
    private val lock = Any()
    private var since: Long? = null
    private val closed = ArrayList<Pair<Long, Long>>()

    /** Records a silenced / unsilenced report at captured-frame position [frame]. Returns true if the state changed. */
    fun onChange(silenced: Boolean, frame: Long): Boolean = synchronized(lock) {
        val s = since
        when {
            silenced && s == null -> { since = frame; true }
            !silenced && s != null -> { closed += s to maxOf(s, frame); since = null; true }
            else -> false
        }
    }

    val isSilenced: Boolean get() = synchronized(lock) { since != null }
    val everSilenced: Boolean get() = synchronized(lock) { since != null || closed.isNotEmpty() }

    /** Silenced [start, end) frame intervals; an interval still open is closed at [endFrame]. */
    fun intervals(endFrame: Long): List<Pair<Long, Long>> = synchronized(lock) {
        closed.map { it.first to minOf(it.second, endFrame) } + (since?.let { listOf(it to maxOf(it, endFrame)) } ?: emptyList())
    }
}

object DigitalSilence {
    /** 100 ms: real room noise never contains this many consecutive exact-zero samples. */
    const val MIN_RUN_SAMPLES = AudioConfig.SAMPLE_RATE / 10
    /** The microphone start-up delivers ~52 ms (≈830 samples) of zeros; a leading run counts only from 0.25 s. */
    const val LEADING_ALLOWANCE_SAMPLES = AudioConfig.SAMPLE_RATE / 4

    /** Runs of exact-zero samples as [start, end) sample indices. */
    fun zeroRuns(x: ShortArray, minRun: Int = MIN_RUN_SAMPLES, leadingAllowance: Int = LEADING_ALLOWANCE_SAMPLES): List<Pair<Int, Int>> {
        val out = ArrayList<Pair<Int, Int>>()
        var i = 0
        while (i < x.size) {
            if (x[i].toInt() != 0) { i++; continue }
            var j = i
            while (j < x.size && x[j].toInt() == 0) j++
            val len = j - i
            if (len >= (if (i == 0) maxOf(minRun, leadingAllowance) else minRun)) out += i to j
            i = j
        }
        return out
    }
}

/** What one capture contains, in seconds: Android-reported silencing and exact-zero runs. */
data class CaptureIntegrity(
    val durationS: Double,
    val silencedS: List<Pair<Double, Double>>,
    val zeroRunsS: List<Pair<Double, Double>>,
) {
    val androidSilenced get() = silencedS.isNotEmpty()
    /** True only if the capture is one continuous stream: never silenced and no artificial digital silence. */
    val ok get() = silencedS.isEmpty() && zeroRunsS.isEmpty()
    val silencedTotalS get() = silencedS.sumOf { it.second - it.first }
    val zeroTotalS get() = zeroRunsS.sumOf { it.second - it.first }

    fun summary(): String {
        if (ok) return "Continuous capture: Android never silenced the microphone and there are no digital-silence gaps."
        fun fmt(l: List<Pair<Double, Double>>) = l.take(4).joinToString(", ") { "%.1f–%.1f s".format(Locale.US, it.first, it.second) } +
            if (l.size > 4) ", …" else ""
        val parts = ArrayList<String>()
        if (androidSilenced) parts += "Android SILENCED the microphone for %.1f s (%s)".format(Locale.US, silencedTotalS, fmt(silencedS))
        if (zeroRunsS.isNotEmpty()) parts += "%.1f s of exact digital silence (%s)".format(Locale.US, zeroTotalS, fmt(zeroRunsS))
        return parts.joinToString("; ") + ". The audio has artificial gaps, so it cannot be saved: discard it and record again."
    }

    companion object {
        fun of(samples: ShortArray, silencedFrames: List<Pair<Long, Long>>, sampleRate: Int = AudioConfig.SAMPLE_RATE): CaptureIntegrity {
            val sr = sampleRate.toDouble()
            val n = samples.size.toLong()
            return CaptureIntegrity(
                durationS = samples.size / sr,
                silencedS = silencedFrames.map { (a, b) -> a.coerceIn(0, n) / sr to b.coerceIn(0, n) / sr }.filter { it.second > it.first },
                zeroRunsS = DigitalSilence.zeroRuns(samples).map { (a, b) -> a / sr to b / sr },
            )
        }
    }
}

/** One finished microphone capture: the samples and Android's silencing reports for it (frame positions). */
class AudioCapture(val samples: ShortArray, val silencedFrames: List<Pair<Long, Long>>, val source: String) {
    val integrity: CaptureIntegrity by lazy { CaptureIntegrity.of(samples, silencedFrames) }
}
