package com.heardelock.audio

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Log-mel spectrogram, specification identical to ml/src/preprocessing/features.py:
 *  - input: float samples in [-1, 1] (int16 / 32768)
 *  - frames: WIN_LENGTH=400 samples, HOP=160, no centre padding -> 98 frames for 1 s
 *  - periodic Hann window of length 400, frame zero-padded on the right to N_FFT=512
 *  - power spectrum |X|^2, 257 bins
 *  - 64 triangular mel filters, HTK mel scale, 0..8000 Hz, no area normalisation
 *  - natural log: ln(mel + 1e-6)
 * Output layout: row-major [frame][mel], size N_FRAMES * N_MELS.
 */
class LogMelProcessor {
    private val window = DoubleArray(AudioConfig.WIN_LENGTH) {
        0.5 - 0.5 * cos(2.0 * PI * it / AudioConfig.WIN_LENGTH)
    }
    private val fft = Fft(AudioConfig.N_FFT)
    private val re = DoubleArray(AudioConfig.N_FFT)
    private val im = DoubleArray(AudioConfig.N_FFT)
    private val power = DoubleArray(AudioConfig.N_BINS)
    val filterbank: Array<DoubleArray> = melFilterbank()

    fun process(samples: FloatArray, offset: Int = 0, length: Int = AudioConfig.WINDOW_SAMPLES): FloatArray {
        val frames = 1 + (length - AudioConfig.WIN_LENGTH) / AudioConfig.HOP_LENGTH
        val out = FloatArray(frames * AudioConfig.N_MELS)
        for (f in 0 until frames) {
            val start = offset + f * AudioConfig.HOP_LENGTH
            for (i in 0 until AudioConfig.N_FFT) {
                re[i] = if (i < AudioConfig.WIN_LENGTH) samples[start + i] * window[i] else 0.0
            }
            fft.powerSpectrum(re, im, power)
            for (m in 0 until AudioConfig.N_MELS) {
                val w = filterbank[m]
                var acc = 0.0
                for (k in 0 until AudioConfig.N_BINS) acc += w[k] * power[k]
                out[f * AudioConfig.N_MELS + m] = ln(acc + AudioConfig.LOG_EPS).toFloat()
            }
        }
        return out
    }

    companion object {
        fun hzToMel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun melToHz(mel: Double) = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

        fun melFilterbank(): Array<DoubleArray> {
            val nM = AudioConfig.N_MELS
            val mMin = hzToMel(AudioConfig.F_MIN)
            val mMax = hzToMel(AudioConfig.F_MAX)
            val hzPts = DoubleArray(nM + 2) { melToHz(mMin + (mMax - mMin) * it / (nM + 1)) }
            val binHz = DoubleArray(AudioConfig.N_BINS) { it * AudioConfig.SAMPLE_RATE.toDouble() / AudioConfig.N_FFT }
            return Array(nM) { m ->
                val lo = hzPts[m]; val c = hzPts[m + 1]; val hi = hzPts[m + 2]
                DoubleArray(AudioConfig.N_BINS) { k ->
                    val f = binHz[k]
                    val up = (f - lo) / (c - lo)
                    val down = (hi - f) / (hi - c)
                    max(0.0, min(up, down))
                }
            }
        }
    }
}
