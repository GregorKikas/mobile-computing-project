package com.heardelock.sensors

import com.heardelock.audio.AudioConfig
import com.heardelock.audio.Fft
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10

/**
 * Narrowband TONE detector for in-pocket calibration audio (feasibility experiment only; not the CNN).
 *
 * Pocket audio is dominated by < 400 Hz rumble, so broadband tonality measures fail (experiment 2026-12-05).
 * Electronic lock / keypad tones are narrowband and survive: the test lock's melody was ~2.6 + 3.5 kHz at
 * 23–33 dB above the whitened background. Algorithm (offline, whole recording):
 *  1. STFT: 512-sample periodic Hann, hop 160 (10 ms); power in 1.5–4.6 kHz.
 *  2. Whitening: subtract each bin's median dB over the whole recording (removes stationary hums).
 *  3. A frame is tonal if its peak bin exceeds the frame's band median by >= [snrDb]; consecutive tonal
 *     frames with the peak within ±80 Hz form a NOTE (>= 40 ms).
 *  4. Notes separated by <= 0.6 s form a GROUP:
 *     KEYPAD = >= 3 notes, >= 80 % at one frequency (code entry beeps);
 *     MELODY = >= 2 distinct frequencies (>= 250 Hz apart)  (lock/unlock melody candidates);
 *     BEEP   = anything else.
 * Mirrors the Python prototype used to analyse the real session.
 */
object ToneDetector {
    data class Note(val startSample: Long, val durSec: Double, val freqHz: Double, val snrDb: Double)
    enum class Kind { MELODY, KEYPAD, BEEP }
    data class Group(val notes: List<Note>, val kind: Kind, val distinctFreqs: List<Double>, val confidence: Double) {
        val startSample get() = notes.first().startSample
        val endSample get() = notes.last().let { it.startSample + (it.durSec * AudioConfig.SAMPLE_RATE).toLong() }
        val maxSnr get() = notes.maxOf { it.snrDb }
        fun describe() = "$kind ${notes.size} notes, ${distinctFreqs.joinToString("+") { "%.0f".format(it) }} Hz, max SNR %.0f dB".format(maxSnr)
    }

    private const val N = 512
    private const val H = 160

    fun detect(x: FloatArray, sr: Int = AudioConfig.SAMPLE_RATE, snrDb: Double = 14.0, minFrames: Int = 4, gapSec: Double = 0.6): List<Group> {
        if (x.size < N * 4) return emptyList()
        val frames = 1 + (x.size - N) / H
        val binHz = sr.toDouble() / N
        val lo = Math.ceil(1500 / binHz).toInt(); val hi = (4600 / binHz).toInt()
        val nb = hi - lo + 1
        val fft = Fft(N)
        val win = DoubleArray(N) { 0.5 - 0.5 * cos(2 * PI * it / N) }
        val re = DoubleArray(N); val im = DoubleArray(N); val pw = DoubleArray(N / 2 + 1)
        val s = FloatArray(frames * nb)
        for (f in 0 until frames) {
            for (i in 0 until N) re[i] = x[f * H + i] * win[i]
            fft.powerSpectrum(re, im, pw)
            for (k in 0 until nb) s[f * nb + k] = (10 * log10(pw[lo + k] + 1e-12)).toFloat()
        }
        // per-bin median over the recording
        val col = FloatArray(frames)
        for (k in 0 until nb) {
            for (f in 0 until frames) col[f] = s[f * nb + k]
            val sorted = col.copyOf().also { it.sort() }
            val med = sorted[frames / 2]
            for (f in 0 until frames) s[f * nb + k] -= med
        }
        val snr = DoubleArray(frames); val pf = DoubleArray(frames)
        val row = FloatArray(nb)
        for (f in 0 until frames) {
            var best = 0
            for (k in 0 until nb) { row[k] = s[f * nb + k]; if (row[k] > row[best]) best = k }
            val peak = row[best]
            row.sort()
            snr[f] = (peak - row[nb / 2]).toDouble(); pf[f] = (lo + best) * binHz
        }
        val notes = ArrayList<Note>()
        var i = 0
        while (i < frames) {
            if (snr[i] >= snrDb) {
                var j = i
                while (j + 1 < frames && snr[j + 1] >= snrDb && abs(pf[j + 1] - pf[i]) <= 80) j++
                if (j - i + 1 >= minFrames) {
                    val fs = (i..j).map { pf[it] }.sorted()
                    notes += Note(i.toLong() * H + N / 2, (j - i + 1) * H / sr.toDouble(), fs[fs.size / 2], (i..j).maxOf { snr[it] })
                }
                i = j + 1
            } else i++
        }
        val groups = ArrayList<MutableList<Note>>()
        for (n in notes) {
            val g = groups.lastOrNull()
            val prevEnd = g?.last()?.let { it.startSample / sr.toDouble() + it.durSec }
            if (g != null && n.startSample / sr.toDouble() - prevEnd!! <= gapSec) g += n else groups += mutableListOf(n)
        }
        return groups.map { classify(it) }
    }

    private fun classify(g: List<Note>): Group {
        val distinct = ArrayList<Double>()
        for (v in g.map { it.freqHz }.sorted()) if (distinct.isEmpty() || v - distinct.last() >= 250) distinct += v
        val same = g.maxOf { u -> g.count { abs(it.freqHz - u.freqHz) <= 80 } }
        val maxSnr = g.maxOf { it.snrDb }
        return when {
            g.size >= 3 && same >= 0.8 * g.size -> Group(g, Kind.KEYPAD, distinct, (0.5 + 0.05 * g.size).coerceAtMost(0.9))
            distinct.size >= 2 -> Group(g, Kind.MELODY, distinct,
                (0.55 + 0.1 * (distinct.size - 1) + (if (maxSnr >= 24) 0.1 else 0.0)).coerceAtMost(0.95))
            else -> Group(g, Kind.BEEP, distinct, 0.4)
        }
    }
}
