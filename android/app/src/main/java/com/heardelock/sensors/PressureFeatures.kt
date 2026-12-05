package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.sqrt

/** Barometer features following Wu, Pathak & Mohapatra (UbiComp 2015), adapted for onset detection. */
data class PressureFeatureSnapshot(
    val tNanos: Long,
    val pressure: Double,         // latest raw sample, hPa
    val smoothed: Double,         // 0.25 s moving average, hPa
    val baseline: Double,         // slow EMA baseline (frozen while an event is active), hPa
    val delta: Double,            // smoothed - baseline, hPa
    val rate: Double,             // least-squares slope over the last 0.5 s, hPa/s
    val windowStd: Double,        // std over the 3 s window, hPa
    val meanCrossings: Int,       // crossings of the 3 s window mean (of the smoothed signal)
    val sampleRateHz: Double,     // measured from event timestamps over the window
)

/**
 * Sliding-window feature extractor. Fed every pressure sample; [snapshot] is always current, and
 * [windowUpdateDue] tells callers when the 0.5 s window-feature update interval has elapsed.
 */
class PressureFeatureExtractor(
    private val windowSec: Double = 3.0,
    private val rateSec: Double = 0.5,
    private val smoothSec: Double = 0.25,
    private val baselineTauSec: Double = 10.0,
    private val updateIntervalSec: Double = 0.5,
) {
    private val t = ArrayDeque<Long>()
    private val p = ArrayDeque<Double>()
    private val s = ArrayDeque<Double>()   // smoothed values aligned with t
    private var baseline = Double.NaN
    private var lastT = 0L
    private var lastWindowUpdate = 0L
    var freezeBaseline = false
    var snapshot: PressureFeatureSnapshot? = null
        private set

    fun reset() { t.clear(); p.clear(); s.clear(); baseline = Double.NaN; lastT = 0; lastWindowUpdate = 0; snapshot = null }

    /** Returns true when a window-level update (every 0.5 s) happened on this sample. */
    fun add(tNanos: Long, pressure: Double): Boolean {
        t.addLast(tNanos); p.addLast(pressure)
        val winNs = (windowSec * 1e9).toLong()
        while (t.size > 1 && tNanos - t.first() > winNs) { t.removeFirst(); p.removeFirst(); if (s.isNotEmpty()) s.removeFirst() }
        // smoothed value
        val smoothNs = (smoothSec * 1e9).toLong()
        var sum = 0.0; var n = 0
        for (i in t.indices.reversed()) { if (tNanos - t[i] > smoothNs) break; sum += p[i]; n++ }
        val sm = sum / n
        s.addLast(sm)
        while (s.size > t.size) s.removeFirst()

        val dt = if (lastT == 0L) 0.0 else (tNanos - lastT) / 1e9
        lastT = tNanos
        if (baseline.isNaN()) baseline = sm
        else if (!freezeBaseline) baseline += (dt / baselineTauSec).coerceAtMost(1.0) * (sm - baseline)

        val rate = slope(tNanos, (rateSec * 1e9).toLong())
        var mean = 0.0; for (v in s) mean += v; mean /= s.size
        var pm = 0.0; for (v in p) pm += v; pm /= p.size
        var varAcc = 0.0; for (v in p) { val d = v - pm; varAcc += d * d }
        val std = sqrt(varAcc / p.size)
        var crossings = 0
        for (i in 1 until s.size) if ((s[i - 1] - mean) * (s[i] - mean) < 0) crossings++
        val span = (t.last() - t.first()) / 1e9
        val rateHz = if (span > 0) (t.size - 1) / span else 0.0
        snapshot = PressureFeatureSnapshot(tNanos, pressure, sm, baseline, sm - baseline, rate, std, crossings, rateHz)

        val intervalNs = (updateIntervalSec * 1e9).toLong()
        return if (tNanos - lastWindowUpdate >= intervalNs) { lastWindowUpdate = tNanos; true } else false
    }

    private fun slope(now: Long, spanNs: Long): Double {
        var n = 0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        for (i in t.indices.reversed()) {
            if (now - t[i] > spanNs) break
            val x = (t[i] - now) / 1e9; val y = p[i]
            n++; sx += x; sy += y; sxx += x * x; sxy += x * y
        }
        if (n < 3) return 0.0
        val den = n * sxx - sx * sx
        return if (abs(den) < 1e-12) 0.0 else (n * sxy - sx * sy) / den
    }
}
