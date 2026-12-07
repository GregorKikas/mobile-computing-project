package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * LEVEL-CHANGE detector of the magnetic doorway crossing: a short V-shaped |B| dip FOLLOWED BY A PERSISTENT LEVEL CHANGE.
 * Part of the production trigger since 2026-12-06 via [CombinedCrossingDetector] with its frozen thresholds
 * (CombinedCrossingDetector.FROZEN_STEP_PARAMS); evaluated in SENSOR_EVALUATION.md §7–§13. "Step" here always means the
 * magnetic level step, never the phone's step detector.
 *
 * Motivation (feasibility sessions 2026-12-05): outward crossings can have shallow dips (4.8–10.4 µT) that overlap
 * ordinary walking, so lowering the dip threshold of [MagneticFrameDetector] is not an option. Each crossing is,
 * however, followed by a level change of several µT whose sign gives the direction (out: rise, in: fall), and the
 * field rebounds strongly from the dip bottom to the new level.
 *
 * Causal algorithm (only past samples are used):
 *  s   = |B| smoothed (EMA, [Params.smoothSec]); ref = median of s over the previous [Params.refSec] (frozen in a dip)
 *  DIP      when ref − s ≥ dipMinUt — NO microphone yet (shallow dips are common in ordinary movement)
 *  dip end  when s recovers above ref − depth/2 within [minDipSec, maxDipSec] (else the candidate is discarded)
 *  decision at dipEnd + postEndSec, from samples in [dipEnd + postStartSec, dipEnd + postEndSec]:
 *     step    = median(post) − ref                    persistent level change (sign = direction)
 *     last    = median(post in the final persistSec) − ref   (still on the same side → persistent)
 *     rebound = median(post) − dip minimum            (V shape relative to the NEW level)
 *     crossing if rebound ≥ reboundMinUt and |step| ≥ stepMinUt and sign(last) = sign(step) and |last| ≥ stepMinUt / 2
 *     direction OUT if step ≥ stepMinUt + directionMarginUt, IN if step ≤ −(stepMinUt + directionMarginUt),
 *     otherwise UNCERTAIN (never assumed to be IN)
 *  On a crossing it emits POSSIBLE_DOOR_OPENING and DOOR_OPENING_CONFIRMED at the DECISION time: that is when the
 *  microphone would realistically start, so lead times are measured from it.
 * After every decision (crossing or not) the detector is refractory for [Params.refractorySec]; the state evolution
 * therefore does not depend on the decision thresholds, and [candidates] can be re-scored with other thresholds
 * ([decide]) without replaying the trace.
 */
class MagneticStepCrossingDetector(var params: Params = Params()) : DoorEventDetector {
    /** Defaults = thresholds frozen on calibration session 20261205_211122 (validated on 20261205_222713; §7). */
    data class Params(
        val dipMinUt: Double = 3.0,
        val stepMinUt: Double = 3.0,
        val reboundMinUt: Double = 14.0,
        val directionMarginUt: Double = 0.5,
        val postStartSec: Double = 1.0,
        val postEndSec: Double = 3.0,
        val persistSec: Double = 0.5,
        val refSec: Double = 3.0,
        val minDipSec: Double = 0.2,
        val maxDipSec: Double = 2.5,
        val smoothSec: Double = 0.2,
        val refractorySec: Double = 4.0,
    )

    /** Every completed dip candidate with its features, at its decision time (crossing or not). */
    data class Candidate(
        val dipStartNanos: Long, val decisionNanos: Long, val refUt: Double, val depthUt: Double, val dipSec: Double,
        val stepUt: Double, val lastUt: Double, val reboundUt: Double, val postSdUt: Double,
    )

    /** Outcome of [decide]: null direction = not a crossing; otherwise "OUT", "IN" or [MagneticFrameDetector.UNCERTAIN]. */
    data class Decision(val crossing: Boolean, val direction: String?, val reason: String)

    companion object {
        fun decide(c: Candidate, p: Params): Decision {
            if (c.reboundUt < p.reboundMinUt) return Decision(false, null, "rebound %.1f < %.1f µT".format(c.reboundUt, p.reboundMinUt))
            if (abs(c.stepUt) < p.stepMinUt) return Decision(false, null, "no persistent change (step %+.1f µT)".format(c.stepUt))
            if (c.lastUt * c.stepUt <= 0 || abs(c.lastUt) < p.stepMinUt / 2) return Decision(false, null, "change not persistent (last %+.1f µT)".format(c.lastUt))
            val dir = when {
                c.stepUt >= p.stepMinUt + p.directionMarginUt -> "OUT"
                c.stepUt <= -(p.stepMinUt + p.directionMarginUt) -> "IN"
                else -> MagneticFrameDetector.UNCERTAIN
            }
            return Decision(true, dir, "crossing $dir")
        }
    }

    val candidates = ArrayList<Candidate>()

    /** A dip that ended without a decision (shorter than [Params.minDipSec] or longer than [Params.maxDipSec]); logged by shadow mode only. */
    data class Discard(val dipStartNanos: Long, val tNanos: Long, val refUt: Double, val depthUt: Double, val dipSec: Double, val reason: String)
    val discarded = ArrayList<Discard>()

    override val source = DoorSensorSource.MAGNETOMETER
    override var state = DetectorState.IDLE
        private set

    private val hist = ArrayDeque<Pair<Long, Double>>()
    private val post = ArrayList<Pair<Long, Double>>()
    private var smoothed = Double.NaN
    private var lastT = 0L
    private var ref = 0.0
    private var dipStart = 0L
    private var dipMin = 0.0
    private var dipEnd = 0L
    private var refractoryUntil = 0L

    override fun reset() { state = DetectorState.IDLE; hist.clear(); post.clear(); smoothed = Double.NaN; lastT = 0 }

    override fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent> {
        val m = sqrt((values[0] * values[0] + values[1] * values[1] + values[2] * values[2]).toDouble())
        val dt = if (lastT == 0L) 0.0 else (tNanos - lastT) / 1e9
        lastT = tNanos
        val p = params
        smoothed = if (smoothed.isNaN()) m else smoothed + (dt / p.smoothSec).coerceAtMost(1.0) * (m - smoothed)
        val out = ArrayList<DoorSensorEvent>(2)
        fun sec(a: Long) = (tNanos - a) / 1e9

        when (state) {
            DetectorState.IDLE, DetectorState.REFRACTORY -> {
                if (state == DetectorState.REFRACTORY && tNanos >= refractoryUntil) state = DetectorState.IDLE
                hist.addLast(tNanos to smoothed)
                while (hist.size > 2 && (tNanos - hist.first().first) / 1e9 > p.refSec) hist.removeFirst()
                if (state == DetectorState.IDLE && hist.size >= 10 && (tNanos - hist.first().first) / 1e9 >= p.refSec * 0.8) {
                    ref = median(hist.map { it.second })
                    if (ref - smoothed >= p.dipMinUt) { dipStart = tNanos; dipMin = smoothed; state = DetectorState.POSSIBLE_DOOR_OPENING }
                }
            }
            DetectorState.POSSIBLE_DOOR_OPENING -> {   // inside the dip (no event: the microphone is NOT started here)
                dipMin = minOf(dipMin, smoothed)
                if (smoothed >= ref - (ref - dipMin) / 2) {
                    if (sec(dipStart) >= p.minDipSec) { dipEnd = tNanos; post.clear(); state = DetectorState.DOOR_OPENING_CONFIRMED }
                    else { discarded += Discard(dipStart, tNanos, ref, ref - dipMin, sec(dipStart), "dip shorter than %.2f s".format(p.minDipSec)); enterRefractory(tNanos) }
                } else if (sec(dipStart) > p.maxDipSec) {
                    discarded += Discard(dipStart, tNanos, ref, ref - dipMin, sec(dipStart), "dip longer than %.1f s (still below ref − depth/2)".format(p.maxDipSec))
                    enterRefractory(tNanos)
                }
            }
            DetectorState.DOOR_OPENING_CONFIRMED -> {  // collecting the post-dip level
                if (sec(dipEnd) >= p.postStartSec) post += tNanos to smoothed
                if (sec(dipEnd) >= p.postEndSec && post.size >= 3) {
                    val lvl = median(post.map { it.second })
                    val tail = post.filter { (tNanos - it.first) / 1e9 <= p.persistSec }.map { it.second }.ifEmpty { listOf(post.last().second) }
                    val mean = post.sumOf { it.second } / post.size
                    val c = Candidate(dipStart, tNanos, ref, ref - dipMin, (dipEnd - dipStart) / 1e9, lvl - ref, median(tail) - ref, lvl - dipMin,
                        sqrt(post.sumOf { (it.second - mean) * (it.second - mean) } / post.size))
                    candidates += c
                    val d = decide(c, p)
                    if (d.crossing) {
                        val detail = "dip %.1f µT (%.2f s), persistent step %+.1f µT, rebound %.1f µT → ${d.direction}".format(c.depthUt, c.dipSec, c.stepUt, c.reboundUt)
                        out += DoorSensorEvent(DoorSensorEventType.POSSIBLE_DOOR_OPENING, tNanos, source, "magnetic doorway crossing: $detail")
                        out += DoorSensorEvent(DoorSensorEventType.DOOR_OPENING_CONFIRMED, tNanos, source, "magnetic doorway crossing: $detail", d.direction)
                    }
                    enterRefractory(tNanos)
                }
            }
            else -> state = DetectorState.IDLE
        }
        return out
    }

    private fun enterRefractory(t: Long) {
        state = DetectorState.REFRACTORY; refractoryUntil = t + (params.refractorySec * 1e9).toLong(); hist.clear(); post.clear()
    }

    private fun median(v: List<Double>): Double { val s = v.sorted(); return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2 }
}
