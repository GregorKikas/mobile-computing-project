package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.sqrt

/**
 * Feasibility analysis of a recorded sensor trace (barometer primary, magnetometer fallback).
 *
 * Decision criteria (documented in SENSOR_EVALUATION.md), per sensor feature F:
 *   e_k   = k-th largest entrance-opening peak of F, k = ceil(0.8 * n)   (i.e. 4 of 5 cycles)
 *   negMax = largest F during negative activity (baseline, walking, standing/sitting, interior doors),
 *            excluding [-5 s, +10 s] around entrance markers
 *   ratio = e_k / negMax ; CV = std/mean of entrance peaks
 *   SUITABLE   : n >= 3, ratio >= 1.5 and CV <= 0.6
 *   MARGINAL   : n >= 3, ratio >= 1.0
 *   UNSUITABLE : otherwise;  INSUFFICIENT_DATA if n < 3 or no negative segments
 *   Recommended threshold = sqrt(e_k * negMax) (geometric midpoint), only when ratio >= 1.
 * Five cycles are a feasibility check, not an accuracy evaluation.
 */
object FeasibilityAnalyzer {

    enum class Verdict { SUITABLE, MARGINAL, UNSUITABLE, INSUFFICIENT_DATA }

    data class FeatureResult(
        val name: String, val unit: String,
        val openingPeaks: List<Double>, val closingPeaks: List<Double>,
        val negativeMaxByPhase: Map<String, Double>,
        val ek: Double, val negMax: Double, val ratio: Double, val cv: Double,
        val verdict: Verdict, val recommendedThreshold: Double?,
    )

    data class Report(
        val sensor: String,
        val sampleRateHz: Double,
        val nOpenings: Int, val nClosings: Int,
        val features: List<FeatureResult>,
        val best: FeatureResult?,
        val recoverySec: List<Double?>,
        val detectorOnsetsOutsideEntrance: Map<String, Int>,
        val notes: List<String>,
    ) {
        val verdict get() = best?.verdict ?: Verdict.INSUFFICIENT_DATA
    }

    /**
     * Entrance-event reference windows (ns). [opening] = where the door-opening signature is expected,
     * [closing] = around the closing. Built either from manual markers (legacy traces) or from the
     * acoustic reference events of the automatic experiment.
     */
    data class Refs(val opening: List<Pair<Long, Long>>, val closing: List<Pair<Long, Long>>, val source: String)

    fun markerRefs(trace: SensorTrace): Refs {
        val m = trace.of(TraceKinds.MARKER)
        val o = m.filter { it.label == Markers.ENTRANCE_OPEN }.map { it.tNanos - 2_000_000_000L to it.tNanos + 6_000_000_000L }
        val c = m.filter { it.label == Markers.ENTRANCE_CLOSE }.map { it.tNanos - 2_000_000_000L to it.tNanos + 6_000_000_000L }
        return Refs(o, c, "manual markers")
    }

    private val negativePhases = setOf("BASELINE", "WALKING", "STANDING_SITTING", "INTERIOR_DOORS")

    fun analyzeBarometer(trace: SensorTrace, params: BarometerDoorDetector.Params = BarometerDoorDetector.Params(), refs: Refs = markerRefs(trace)): Report? {
        val p = trace.of(TraceKinds.PRESSURE)
        if (p.size < 40) return null
        val ex = PressureFeatureExtractor()
        val t = LongArray(p.size); val rate = DoubleArray(p.size); val delta = DoubleArray(p.size)
        val std = DoubleArray(p.size); val smooth = DoubleArray(p.size)
        p.forEachIndexed { i, r ->
            ex.add(r.tNanos, r.a); val s = ex.snapshot!!
            t[i] = r.tNanos; rate[i] = abs(s.rate); delta[i] = abs(s.delta); std[i] = s.windowStd; smooth[i] = s.smoothed
        }
        // "Delta" is re-measured against the level just before each marker for entrance peaks.
        val feats = listOf(
            Triple("|rate|", "hPa/s", rate), Triple("|Δ from baseline|", "hPa", delta), Triple("3 s std", "hPa", std),
        )
        val det = BarometerDoorDetector(params)
        val onsets = p.mapNotNull { r -> det.onSample(r.tNanos, floatArrayOf(r.a.toFloat())).firstOrNull { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }?.tNanos }
        val rec = recovery(refs.closing.map { it.first + 2_000_000_000L }, t, smooth)
        return build("Barometer", trace, t, feats, onsets, rec, p.size, refs)
    }

    fun analyzeMagnetometer(trace: SensorTrace, params: MagneticDoorDetector.Params = MagneticDoorDetector.Params(), refs: Refs = markerRefs(trace)): Report? {
        val m = trace.of(TraceKinds.MAGNETIC)
        if (m.size < 40) return null
        val t = LongArray(m.size); val dev = DoubleArray(m.size)
        var sm = Double.NaN; var base = Double.NaN; var last = 0L
        m.forEachIndexed { i, r ->
            val dt = if (last == 0L) 0.0 else (r.tNanos - last) / 1e9; last = r.tNanos
            sm = if (sm.isNaN()) r.d else sm + (dt / 0.2).coerceAtMost(1.0) * (r.d - sm)
            base = if (base.isNaN()) sm else base + (dt / 5.0).coerceAtMost(1.0) * (sm - base)
            t[i] = r.tNanos; dev[i] = abs(sm - base)
        }
        val det = MagneticDoorDetector(params)
        val onsets = m.mapNotNull { r -> det.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())).firstOrNull { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }?.tNanos }
        return build("Magnetometer", trace, t, listOf(Triple("|B| deviation", "µT", dev)), onsets, emptyList(), m.size, refs)
    }

    private fun build(
        sensor: String, trace: SensorTrace, t: LongArray, feats: List<Triple<String, String, DoubleArray>>,
        onsets: List<Long>, recovery: List<Double?>, n: Int, refs: Refs,
    ): Report {
        val all = refs.opening + refs.closing
        fun nearEntrance(x: Long) = all.any { (a, b) -> x >= a - 3_000_000_000L && x <= b + 4_000_000_000L }
        val notes = ArrayList<String>()
        val results = feats.map { (name, unit, v) ->
            fun peak(w: Pair<Long, Long>) = (t.indices).filter { t[it] >= w.first && t[it] <= w.second }.maxOfOrNull { v[it] } ?: 0.0
            val openPeaks = refs.opening.map(::peak); val closePeaks = refs.closing.map(::peak)
            val negByPhase = HashMap<String, Double>()
            for (i in t.indices) {
                if (nearEntrance(t[i])) continue
                val ph = trace.phaseAt(t[i])
                if (ph !in negativePhases) continue
                negByPhase[ph] = maxOf(negByPhase[ph] ?: 0.0, v[i])
            }
            val negMax = negByPhase.values.maxOrNull() ?: 0.0
            val sorted = openPeaks.sortedDescending()
            val k = ceil(0.8 * sorted.size).toInt().coerceAtLeast(1)
            val ek = sorted.getOrElse(k - 1) { 0.0 }
            val mean = openPeaks.average().takeIf { !it.isNaN() } ?: 0.0
            val cv = if (openPeaks.size > 1 && mean > 0) sqrt(openPeaks.sumOf { (it - mean) * (it - mean) } / openPeaks.size) / mean else Double.NaN
            val ratio = if (negMax > 0) ek / negMax else Double.POSITIVE_INFINITY
            val verdict = when {
                openPeaks.size < 3 || negByPhase.isEmpty() -> Verdict.INSUFFICIENT_DATA
                ratio >= 1.5 && cv <= 0.6 -> Verdict.SUITABLE
                ratio >= 1.0 -> Verdict.MARGINAL
                else -> Verdict.UNSUITABLE
            }
            val thr = if (ratio >= 1.0 && negMax > 0 && ek > 0) sqrt(ek * negMax) else null
            FeatureResult(name, unit, openPeaks, closePeaks, negByPhase, ek, negMax, ratio, cv, verdict, thr)
        }
        notes += "Reference events from ${refs.source}."
        if (refs.opening.size < 5) notes += "Only ${refs.opening.size} entrance reference events (protocol asks for 5)."
        notes += "Five cycles are a feasibility check only; this is not an accuracy evaluation."
        val best = results.filter { it.verdict != Verdict.INSUFFICIENT_DATA }.maxByOrNull { if (it.ratio.isInfinite()) 1e9 else it.ratio }
            ?: results.firstOrNull()
        val onsetsByPhase = onsets.filterNot(::nearEntrance).groupingBy { trace.phaseAt(it) }.eachCount()
        val span = (t.last() - t.first()) / 1e9
        return Report(sensor, if (span > 0) (n - 1) / span else 0.0, refs.opening.size, refs.closing.size, results, best, recovery, onsetsByPhase, notes)
    }

    /** Seconds after each ENTRANCE_CLOSE marker until the smoothed pressure is back within 30 % of its excursion. */
    private fun recovery(closes: List<Long>, t: LongArray, smooth: DoubleArray): List<Double?> {
        return closes.map { c ->
            val pre = t.indices.filter { t[it] in (c - 8_000_000_000L)..(c - 5_000_000_000L) }.map { smooth[it] }.average()
            if (pre.isNaN()) return@map null
            val after = t.indices.filter { t[it] >= c && t[it] <= c + 30_000_000_000L }
            val peakIdx = after.maxByOrNull { abs(smooth[it] - pre) } ?: return@map null
            val exc = abs(smooth[peakIdx] - pre)
            if (exc < 1e-4) return@map 0.0
            after.firstOrNull { it > peakIdx && abs(smooth[it] - pre) <= 0.3 * exc }?.let { (t[it] - c) / 1e9 }
        }
    }

    fun toMarkdown(r: Report): String = buildString {
        appendLine("### ${r.sensor} feasibility")
        appendLine("Measured sample rate: %.1f Hz. Entrance reference events: %d opening windows, %d closing windows.".format(r.sampleRateHz, r.nOpenings, r.nClosings))
        appendLine("**Verdict: ${r.verdict}** (best feature: ${r.best?.name ?: "-"})")
        appendLine()
        appendLine("| Feature | Opening peaks | Closing peaks | e_k | Neg. max | Ratio | CV | Verdict | Threshold |")
        appendLine("|---|---|---|---|---|---|---|---|---|")
        for (f in r.features) {
            appendLine("| ${f.name} (${f.unit}) | ${f.openingPeaks.joinToString(" ") { "%.3f".format(it) }} | ${f.closingPeaks.joinToString(" ") { "%.3f".format(it) }} | %.3f | %.3f | %.2f | %.2f | ${f.verdict} | ${f.recommendedThreshold?.let { "%.3f".format(it) } ?: "-"} |"
                .format(f.ek, f.negMax, f.ratio, f.cv))
        }
        appendLine()
        r.best?.let { appendLine("Negative-activity maxima for ${it.name}: " + it.negativeMaxByPhase.entries.joinToString { (k, v) -> "$k %.3f".format(v) }) }
        if (r.recoverySec.isNotEmpty()) appendLine("Recovery after closing (s): " + r.recoverySec.joinToString { it?.let { s -> "%.1f".format(s) } ?: "n/a" })
        appendLine("Detector onsets outside entrance windows (current thresholds): " +
            (if (r.detectorOnsetsOutsideEntrance.isEmpty()) "none" else r.detectorOnsetsOutsideEntrance.entries.joinToString { "${it.key}: ${it.value}" }))
        r.notes.forEach { appendLine("- $it") }
    }
}
