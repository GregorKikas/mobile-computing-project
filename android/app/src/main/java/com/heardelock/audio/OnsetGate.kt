package com.heardelock.audio

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Energy + spectral-flux onset gate, run on non-overlapping 20 ms frames (320 samples).
 * Only sudden sounds pass to the CNN. Mirrored by ml/src/preprocessing/onset.py (used to
 * place 1 s training windows in the same way the phone places inference windows).
 *
 * Rules (per frame):
 *  energyDb = 10*log10(mean(x^2) + 1e-10)
 *  flux     = sum(max(0, |X_t| - |X_{t-1}|)) / (sum |X_{t-1}| + 1e-9)   (Hann, 512-point)
 *  onset if energyDb > absMinDb and not in refractory period and
 *      (energyDb - floorDb >= strongRiseDb) or
 *      (energyDb - floorDb >= riseDb and flux >= fluxThreshold)
 *  The noise floor follows quiet frames with an EMA (and rises slowly otherwise).
 */
class OnsetGate(private val params: Params = Params()) {
    data class Params(
        val riseDb: Double = 9.0,
        val strongRiseDb: Double = 18.0,
        val fluxThreshold: Double = 0.6,
        val absMinDb: Double = -65.0,
        val refractoryFrames: Int = 20,   // 0.4 s
        val floorAlpha: Double = 0.05,
        val initialFloorDb: Double = -70.0,
    )

    data class FrameResult(val onset: Boolean, val energyDb: Double, val floorDb: Double, val flux: Double)

    private val n = AudioConfig.ONSET_FRAME
    private val fftSize = 512
    private val fft = Fft(fftSize)
    private val window = DoubleArray(n) { 0.5 - 0.5 * cos(2.0 * PI * it / n) }
    private val re = DoubleArray(fftSize)
    private val im = DoubleArray(fftSize)
    private val pow = DoubleArray(fftSize / 2 + 1)
    private var prevMag: DoubleArray? = null
    var floorDb = params.initialFloorDb
        private set
    private var refractory = 0
    private var frames = 0

    fun reset() { prevMag = null; floorDb = params.initialFloorDb; refractory = 0; frames = 0 }

    fun process(frame: FloatArray, offset: Int = 0): FrameResult {
        var e = 0.0
        for (i in 0 until n) { val s = frame[offset + i].toDouble(); e += s * s }
        val energyDb = 10.0 * log10(e / n + 1e-10)
        for (i in 0 until fftSize) re[i] = if (i < n) frame[offset + i] * window[i] else 0.0
        fft.powerSpectrum(re, im, pow)
        val mag = DoubleArray(pow.size) { sqrt(pow[it]) }
        var flux = 0.0
        val prev = prevMag
        if (prev != null) {
            var num = 0.0; var den = 1e-9
            for (k in mag.indices) { num += max(0.0, mag[k] - prev[k]); den += prev[k] }
            flux = num / den
        }
        prevMag = mag
        frames++

        val rise = energyDb - floorDb
        var onset = false
        if (refractory > 0) refractory--
        else if (frames > 5 && energyDb > params.absMinDb &&
            (rise >= params.strongRiseDb || (rise >= params.riseDb && flux >= params.fluxThreshold))) {
            onset = true
            refractory = params.refractoryFrames
        }
        // Noise floor: track quiet frames quickly, loud frames very slowly (so sustained noise is absorbed).
        floorDb = if (rise < params.riseDb / 2) floorDb + params.floorAlpha * (energyDb - floorDb)
        else floorDb + 0.002 * (energyDb - floorDb)
        if (frames <= 5) floorDb = if (frames == 1) energyDb else floorDb + 0.5 * (energyDb - floorDb)
        return FrameResult(onset, energyDb, floorDb, flux)
    }
}
