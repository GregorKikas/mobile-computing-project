package com.heardelock.sensors

import kotlin.math.sqrt

/**
 * DIP detector of the magnetic doorway crossing on |B| (evidence: feasibility experiment 2026-12-05, SENSOR_EVALUATION.md §5).
 * Walking through the entrance doorway with the phone in a pocket produced a short, deep V-shaped dip
 * in |B| (10–24 µT, 0.5–1.9 s), followed by a level step whose sign gives the direction (out: +4.9…+6.6 µT,
 * in: −1.3…−3.4 µT on the test door). Ordinary walking and sitting produced no such dip. What causes the
 * disturbance at the doorway has not been established; only the measured pattern is used.
 *
 *  ref   = median of the smoothed |B| over the previous [refSec] (frozen while a dip is in progress)
 *  POSSIBLE_DOOR_OPENING  when ref − |B| >= dipThresholdUt                         (microphone starts here)
 *  DOOR_OPENING_CONFIRMED when |B| recovers above ref − dip/2 within maxDipSec; direction is decided
 *                         [settleSec] later from the level step:
 *                           step >= directionThresholdUt + directionMarginUt → "OUT"
 *                           step <= directionThresholdUt − directionMarginUt → "IN"
 *                           otherwise                                       → "UNCERTAIN" (never guessed as IN)
 *  DOOR_OPENING_CANCELLED if the "dip" lasts longer than maxDipSec (a level change, not a frame crossing)
 * Thresholds are user/door-specific and come from the feasibility experiment.
 */
class MagneticFrameDetector(var params: Params = Params()) : DoorEventDetector {
    data class Params(
        val dipThresholdUt: Double = 8.0,
        val directionThresholdUt: Double = 1.8,
        /** Half-width of the dead band around [directionThresholdUt] in which the direction is reported as UNCERTAIN. */
        val directionMarginUt: Double = 1.0,
        val minDipSec: Double = 0.2,
        val maxDipSec: Double = 2.5,
        val refSec: Double = 3.0,
        val settleSec: Double = 2.5,
        val smoothSec: Double = 0.2,
        val refractorySec: Double = 4.0,
    )

    enum class Direction { OUT, IN }

    companion object {
        /** DoorSensorEvent.direction value for a confirmed crossing whose level step is inside the dead band. */
        const val UNCERTAIN = "UNCERTAIN"

        fun classify(stepUt: Double, p: Params): Direction? = when {
            stepUt >= p.directionThresholdUt + p.directionMarginUt -> Direction.OUT
            stepUt <= p.directionThresholdUt - p.directionMarginUt -> Direction.IN
            else -> null
        }
    }

    /** Every dip seen (confirmed crossings and cancelled ones) — used by the feasibility analysis to fit thresholds.
     *  [direction] is null for cancelled dips and for confirmed crossings with an uncertain direction. */
    data class Dip(val tNanos: Long, val depthUt: Double, val durSec: Double, val stepUt: Double?, val direction: Direction?, val confirmed: Boolean)
    val dips = ArrayList<Dip>()

    override val source = DoorSensorSource.MAGNETOMETER
    override var state = DetectorState.IDLE
        private set
    var lastDirection: Direction? = null
        private set
    private val hist = ArrayDeque<Pair<Long, Double>>()   // (t, smoothed |B|) for the reference median
    private var smoothed = Double.NaN
    private var lastT = 0L
    private var ref = 0.0
    private var dipStart = 0L
    private var dipMin = 0.0
    private var dipEnd = 0L
    private var refractoryUntil = 0L

    override fun reset() { state = DetectorState.IDLE; hist.clear(); smoothed = Double.NaN; lastT = 0; lastDirection = null }

    override fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent> {
        val m = sqrt((values[0] * values[0] + values[1] * values[1] + values[2] * values[2]).toDouble())
        val dt = if (lastT == 0L) 0.0 else (tNanos - lastT) / 1e9
        lastT = tNanos
        val p = params
        smoothed = if (smoothed.isNaN()) m else smoothed + (dt / p.smoothSec).coerceAtMost(1.0) * (m - smoothed)
        val out = ArrayList<DoorSensorEvent>(1)
        fun emit(type: DoorSensorEventType, detail: String, dir: String? = null) { out += DoorSensorEvent(type, tNanos, source, detail, dir) }
        fun sec(a: Long) = (tNanos - a) / 1e9

        when (state) {
            DetectorState.IDLE, DetectorState.REFRACTORY -> {
                if (state == DetectorState.REFRACTORY && tNanos >= refractoryUntil) state = DetectorState.IDLE
                hist.addLast(tNanos to smoothed)
                while (hist.size > 2 && (tNanos - hist.first().first) / 1e9 > p.refSec) hist.removeFirst()
                if (hist.size >= 10 && (tNanos - hist.first().first) / 1e9 >= p.refSec * 0.8) {
                    ref = median(hist.map { it.second })
                    if (state == DetectorState.IDLE && ref - smoothed >= p.dipThresholdUt) {
                        dipStart = tNanos; dipMin = smoothed
                        state = DetectorState.POSSIBLE_DOOR_OPENING
                        emit(DoorSensorEventType.POSSIBLE_DOOR_OPENING, "|B| dip %.1f µT below %.1f µT (possible magnetic doorway crossing)".format(ref - smoothed, ref))
                    }
                }
            }
            DetectorState.POSSIBLE_DOOR_OPENING -> {
                dipMin = minOf(dipMin, smoothed)
                if (smoothed >= ref - (ref - dipMin) / 2) {
                    val d = sec(dipStart)
                    if (d >= p.minDipSec) { dipEnd = tNanos; state = DetectorState.DOOR_OPENING_CONFIRMED }
                    else { dips += Dip(dipStart, ref - dipMin, d, null, null, false); emit(DoorSensorEventType.DOOR_OPENING_CANCELLED, "dip too short (%.2f s)".format(d)); enterRefractory(tNanos) }
                } else if (sec(dipStart) > p.maxDipSec) {
                    dips += Dip(dipStart, ref - dipMin, sec(dipStart), null, null, false)
                    emit(DoorSensorEventType.DOOR_OPENING_CANCELLED, "level change, not a frame crossing (%.1f s)".format(sec(dipStart)))
                    enterRefractory(tNanos)
                }
            }
            DetectorState.DOOR_OPENING_CONFIRMED -> if (sec(dipEnd) >= p.settleSec) {
                val step = smoothed - ref
                lastDirection = classify(step, p)
                val dirName = lastDirection?.name ?: UNCERTAIN
                dips += Dip(dipStart, ref - dipMin, (dipEnd - dipStart) / 1e9, step, lastDirection, true)
                emit(DoorSensorEventType.DOOR_OPENING_CONFIRMED,
                    "magnetic doorway crossing $dirName (dip %.1f µT, %.2f s; step %+.1f µT)".format(ref - dipMin, (dipEnd - dipStart) / 1e9, step), dirName)
                enterRefractory(tNanos)
            }
            else -> state = DetectorState.IDLE
        }
        return out
    }

    private fun enterRefractory(t: Long) {
        state = DetectorState.REFRACTORY; refractoryUntil = t + (params.refractorySec * 1e9).toLong(); hist.clear()
    }

    private fun median(v: List<Double>): Double { val s = v.sorted(); return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2 }
}
