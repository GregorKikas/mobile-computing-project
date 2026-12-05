package com.heardelock.sensors

import com.heardelock.audio.AudioConfig
import com.heardelock.audio.Fft
import com.heardelock.audio.OnsetGate
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Lightweight, model-free acoustic event detector for the feasibility experiment ONLY (not the CNN).
 *
 * Energy + spectral-flux onsets (the same OnsetGate as the phone pipeline) start a segment; the segment
 * lasts while energy stays >= 6 dB above the pre-onset noise floor (max 6 s). Per segment:
 *  rise (dB above floor), attack time, duration, tonal fraction (frames with spectral flatness < 0.1),
 *  distinct pitches (semitones held >= 40 ms in tonal frames), low-band (< 400 Hz) energy ratio.
 * Acoustic kinds (shape only — NOT semantics):
 *  MELODY    tonal >= 40 %, >= 2 distinct pitches, 0.25–6 s      (keypad melody candidate)
 *  IMPACT    attack <= 60 ms, rise >= 15 dB, <= 1 s, tonal < 30 % (door-close / latch candidate)
 *  TRANSIENT rise >= 8 dB, <= 2.5 s, tonal < 30 %                 (handle / opening / footstep / anything)
 *  OTHER     sustained (> 2.5 s) non-tonal sound (speech, appliances, walking noise)
 *  UNKNOWN   everything else (e.g. single beeps)
 * Door semantics are assigned later from the experiment structure (AutoFeasibilityAnalyzer). Energy and flux
 * detect acoustic change, not meaning — hence confidences and the UNKNOWN class.
 */
object AcousticReferenceDetector {
    enum class Kind { MELODY, IMPACT, TRANSIENT, OTHER, UNKNOWN }

    data class Segment(
        val startSample: Long, val endSample: Long, val kind: Kind, val confidence: Double,
        val durationSec: Double, val riseDb: Double, val attackMs: Double, val tonalFraction: Double,
        val distinctPitches: Int, val lowRatio: Double, val subOnsets: Int,
    ) {
        fun describe() = "%s dur=%.2fs rise=%.0fdB attack=%.0fms tonal=%.2f pitches=%d low=%.2f".format(
            kind, durationSec, riseDb, attackMs, tonalFraction, distinctPitches, lowRatio)
    }

    private const val N = AudioConfig.ONSET_FRAME   // 20 ms
    private const val FFT = 512

    fun detect(x: FloatArray, sr: Int = AudioConfig.SAMPLE_RATE): List<Segment> {
        val frames = x.size / N
        if (frames < 10) return emptyList()
        val energy = DoubleArray(frames); val floor = DoubleArray(frames); val flat = DoubleArray(frames)
        val peakHz = DoubleArray(frames); val low = DoubleArray(frames)
        val onset = BooleanArray(frames)
        val gate = OnsetGate()
        val fft = Fft(FFT)
        val win = DoubleArray(N) { 0.5 - 0.5 * cos(2 * PI * it / N) }
        val re = DoubleArray(FFT); val im = DoubleArray(FFT); val pw = DoubleArray(FFT / 2 + 1)
        val binHz = sr.toDouble() / FFT
        val loBin = (100 / binHz).toInt(); val lowCut = (400 / binHz).toInt()
        var prevFloor = gate.floorDb
        for (f in 0 until frames) {
            val r = gate.process(x, f * N)
            energy[f] = r.energyDb; onset[f] = r.onset; floor[f] = prevFloor; prevFloor = r.floorDb
            for (i in 0 until FFT) re[i] = if (i < N) x[f * N + i] * win[i] else 0.0
            fft.powerSpectrum(re, im, pw)
            var lnSum = 0.0; var sum = 0.0; var best = loBin; var tot = 1e-12; var lowE = 0.0
            for (k in loBin until pw.size) {
                val p = pw[k] + 1e-12
                lnSum += ln(p); sum += p
                if (pw[k] > pw[best]) best = k
            }
            for (k in 1 until pw.size) { tot += pw[k]; if (k < lowCut) lowE += pw[k] }
            val cnt = pw.size - loBin
            flat[f] = exp(lnSum / cnt) / (sum / cnt)
            peakHz[f] = best * binHz
            low[f] = lowE / tot
        }
        val segs = ArrayList<Segment>()
        var f = 0
        while (f < frames) {
            if (!onset[f]) { f++; continue }
            val start = f
            val fl = floor[f]
            var end = f + 1; var quiet = 0; var sub = 0; var split = false
            while (end < frames && end - start < 300) {
                if (energy[end] < fl + 6) { if (++quiet >= 3) break } else quiet = 0
                if (onset[end] && end - start >= 8 && end + 4 < frames) {
                    // split when the sound changes character (noise-like impact -> tonal melody, or back)
                    val before = (start until end).map { flat[it] }.average()
                    val after = (end until end + 4).map { flat[it] }.average()
                    if ((before >= 0.2 && after < 0.1) || (before < 0.1 && after >= 0.2)) { quiet = 0; split = true; break }
                }
                if (onset[end]) sub++
                end++
            }
            end = (end - quiet).coerceAtLeast(start + 1)
            segs += describe(start, end, energy, fl, flat, peakHz, low, sub)
            f = if (split) end else end + 1
        }
        return mergeMelodies(segs)
    }

    private fun describe(s: Int, e: Int, energy: DoubleArray, fl: Double, flat: DoubleArray, peakHz: DoubleArray, low: DoubleArray, sub: Int): Segment {
        var pk = s
        for (i in s until e) if (energy[i] > energy[pk]) pk = i
        val dur = (e - s) * N / AudioConfig.SAMPLE_RATE.toDouble()
        val rise = energy[pk] - fl
        val attack = (pk - s) * 20.0
        val tonalIdx = (s until e).filter { flat[it] < 0.1 && energy[it] > fl + 6 }
        val tonal = tonalIdx.size.toDouble() / (e - s)
        // distinct semitones held for >= 2 consecutive tonal frames
        val semis = tonalIdx.map { (12 * log2(max(peakHz[it], 1.0) / 440.0)).roundToInt() }
        val held = HashSet<Int>()
        for (i in 1 until semis.size) if (semis[i] == semis[i - 1] && tonalIdx[i] == tonalIdx[i - 1] + 1) held += semis[i]
        val lowRatio = (s until e).map { low[it] }.average()
        val kind: Kind; val conf: Double
        when {
            tonal >= 0.4 && held.size >= 2 && dur in 0.25..6.0 -> { kind = Kind.MELODY; conf = (0.55 + 0.1 * (held.size - 1) + 0.25 * (tonal - 0.4) / 0.6).coerceAtMost(0.95) }
            attack <= 60 && rise >= 15 && dur <= 1.0 && tonal < 0.3 -> { kind = Kind.IMPACT; conf = (0.55 + (rise - 15) / 40 + (if (lowRatio > 0.3) 0.1 else 0.0)).coerceAtMost(0.95) }
            rise >= 8 && dur <= 2.5 && tonal < 0.3 -> { kind = Kind.TRANSIENT; conf = 0.45 + (if (lowRatio > 0.3) 0.1 else 0.0) }
            dur > 2.5 && tonal < 0.4 -> { kind = Kind.OTHER; conf = 0.6 }
            else -> { kind = Kind.UNKNOWN; conf = 0.3 }
        }
        return Segment(s.toLong() * N, e.toLong() * N, kind, conf, dur, rise, attack, tonal, held.size, lowRatio, sub)
    }

    /** Keypad melodies can contain short gaps; merge MELODY segments separated by < 0.3 s. */
    private fun mergeMelodies(segs: List<Segment>): List<Segment> {
        val out = ArrayList<Segment>()
        for (s in segs) {
            val last = out.lastOrNull()
            if (last != null && last.kind == Kind.MELODY && s.kind in setOf(Kind.MELODY, Kind.UNKNOWN) &&
                (s.startSample - last.endSample) < 0.3 * AudioConfig.SAMPLE_RATE && s.tonalFraction >= 0.4) {
                out[out.size - 1] = last.copy(endSample = s.endSample, durationSec = (s.endSample - last.startSample) / AudioConfig.SAMPLE_RATE.toDouble(),
                    distinctPitches = last.distinctPitches + s.distinctPitches, confidence = max(last.confidence, s.confidence), subOnsets = last.subOnsets + s.subOnsets + 1)
            } else out += s
        }
        return out
    }
}
