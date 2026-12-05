package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * One-time magnetometer calibration from labelled segments (MAG_CLOSED, MAG_OPENING, MAG_OPEN,
 * MAG_CLOSING, MAG_AWAY). Uses |B| so phone orientation matters less.
 *  noise   = pooled std of |B| within the CLOSED and AWAY segments
 *  peakDev = max |B - mean(CLOSED)| within each OPENING/CLOSING segment
 *  distinct if median(peakDev) >= max(4 * noise, 3 µT)
 *  threshold = max(3 * noise, 0.5 * median(peakDev))  (user-specific, never universal)
 *  nearDoor  = |mean(CLOSED) - mean(AWAY)| (a possible approach signature for arrival)
 */
object MagneticCalibration {
    data class Result(
        val closedMean: Double, val awayMean: Double?, val noiseStd: Double,
        val peakDevs: List<Double>, val distinct: Boolean, val threshold: Double, val nearDoorDiff: Double?,
        val summary: String,
    )

    fun analyze(trace: SensorTrace): Result? {
        val m = trace.of(TraceKinds.MAGNETIC)
        if (m.isEmpty()) return null
        val segs = ArrayList<Pair<String, List<Double>>>()
        var cur: String? = null; var buf = ArrayList<Double>()
        val phases = trace.rows.filter { it.kind == TraceKinds.PHASE || it.kind == TraceKinds.MAGNETIC }
        for (r in phases) {
            if (r.kind == TraceKinds.PHASE) { cur?.let { if (buf.isNotEmpty()) segs += it to buf }; cur = r.label; buf = ArrayList() }
            else if (cur != null) buf += r.d
        }
        cur?.let { if (buf.isNotEmpty()) segs += it to buf }
        val closed = segs.filter { it.first == "MAG_CLOSED" }.flatMap { it.second }
        if (closed.size < 20) return null
        val away = segs.filter { it.first == "MAG_AWAY" }.flatMap { it.second }
        fun mean(x: List<Double>) = x.average()
        fun std(x: List<Double>): Double { val mu = mean(x); return sqrt(x.sumOf { (it - mu) * (it - mu) } / x.size) }
        val closedMean = mean(closed)
        val noise = if (away.size > 20) sqrt((std(closed).let { it * it } + std(away).let { it * it }) / 2) else std(closed)
        val moving = segs.filter { it.first == "MAG_OPENING" || it.first == "MAG_CLOSING" }
        val peaks = moving.map { (_, v) -> v.maxOf { abs(it - closedMean) } }
        val med = peaks.sorted().let { if (it.isEmpty()) 0.0 else it[it.size / 2] }
        val distinct = peaks.size >= 3 && med >= max(4 * noise, 3.0)
        val thr = max(3 * noise, 0.5 * med).coerceAtLeast(1.0)
        val near = if (away.isNotEmpty()) abs(closedMean - mean(away)) else null
        val summary = buildString {
            appendLine("### Magnetometer calibration")
            appendLine("Closed-door |B| = %.1f µT, noise std = %.2f µT, ${peaks.size} opening/closing segments, peak deviations: %s µT."
                .format(closedMean, noise, peaks.joinToString(" ") { "%.1f".format(it) }))
            near?.let { appendLine("Near-door vs away difference: %.1f µT%s".format(it, if (it >= max(4 * noise, 3.0)) " (possible approach cue)" else " (not distinctive)")) }
            appendLine(if (distinct) "Magnetic signature DISTINCT — threshold %.1f µT.".format(thr)
                       else "Magnetic signature NOT sufficiently distinctive (need ≥3 segments with median peak ≥ max(4·noise, 3 µT)).")
        }
        return Result(closedMean, away.takeIf { it.isNotEmpty() }?.let(::mean), noise, peaks, distinct, thr, near, summary)
    }
}
