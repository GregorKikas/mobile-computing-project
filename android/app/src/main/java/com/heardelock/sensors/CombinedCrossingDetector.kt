package com.heardelock.sensors

/**
 * PRODUCTION apartment-door crossing detector (frozen 2026-12-06): the union of the two magnetometer algorithms,
 * both with their current thresholds (no tuning here).
 *  - E = MagneticFrameDetector (dip detector; the user's calibrated dip / direction thresholds). Its events pass
 *    through unchanged, so inward crossings still start the microphone at the dip onset.
 *  - F = MagneticStepCrossingDetector with the frozen shadow-test parameters (dip 3, step 3, rebound 11,
 *    margin 0.5 µT): decides ~3 s after the dip from the persistent level change; catches the shallow outward
 *    crossings E misses.
 * Merge rule (same as the shadow-mode "hypothetical combined trigger" that was evaluated, SENSOR_EVALUATION §8-12):
 *  - E confirmed this crossing with a decisive direction (OUT/IN) between F's dip start - 3 s and F's decision
 *    -> F adds nothing (no duplicate crossing);
 *  - E fired an onset for it but gave no decisive direction (cancelled, UNCERTAIN or no confirmation yet)
 *    -> F's DOOR_OPENING_CONFIRMED (its direction) is emitted; the microphone is already on;
 *  - E did not fire -> F's POSSIBLE_DOOR_OPENING + DOOR_OPENING_CONFIRMED are emitted at F's decision time.
 * Validation: raw Sensor Logger replay at 20 Hz, 18/18 crossings with correct directions (pocket 12/12, hand 6/6).
 * False-trigger performance during ordinary daily activity has NOT been fully established.
 */
class CombinedCrossingDetector(
    eParams: MagneticFrameDetector.Params,
    fParams: MagneticStepCrossingDetector.Params = FROZEN_STEP_PARAMS,
) : DoorEventDetector {
    companion object {
        /** The shadow-test provisional thresholds, accepted unchanged for production. */
        val FROZEN_STEP_PARAMS = MagneticStepCrossingDetector.Params(dipMinUt = 3.0, stepMinUt = 3.0, reboundMinUt = 11.0, directionMarginUt = 0.5)
        const val LOOKBACK_NS = 3_000_000_000L
    }

    val e = MagneticFrameDetector(eParams)
    val f = MagneticStepCrossingDetector(fParams)
    override val source = DoorSensorSource.MAGNETOMETER
    override val state: DetectorState get() = if (e.state != DetectorState.IDLE && e.state != DetectorState.REFRACTORY) e.state else f.state

    private data class EMark(val tNanos: Long, val decisive: Boolean)
    private val eOnsets = ArrayDeque<Long>()
    private val eConfirmed = ArrayDeque<EMark>()

    override fun reset() { e.reset(); f.reset(); eOnsets.clear(); eConfirmed.clear() }

    override fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent> {
        val out = ArrayList<DoorSensorEvent>()
        for (ev in e.onSample(tNanos, values)) {
            when (ev.type) {
                DoorSensorEventType.POSSIBLE_DOOR_OPENING -> { eOnsets.addLast(ev.tNanos); while (eOnsets.size > 10) eOnsets.removeFirst() }
                DoorSensorEventType.DOOR_OPENING_CONFIRMED -> {
                    eConfirmed.addLast(EMark(ev.tNanos, ev.direction == "OUT" || ev.direction == "IN")); while (eConfirmed.size > 10) eConfirmed.removeFirst()
                }
                else -> Unit
            }
            out += ev.copy(detail = "dip detector: ${ev.detail}")
        }
        val fEvents = f.onSample(tNanos, values)
        if (fEvents.isNotEmpty()) {
            val c = f.candidates.last()
            val window = (c.dipStartNanos - LOOKBACK_NS)..c.decisionNanos
            val eDecisive = eConfirmed.any { it.tNanos in window && it.decisive }
            val eOnset = eOnsets.any { it in window }
            if (!eDecisive) for (ev in fEvents) {
                if (ev.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING && eOnset) continue   // microphone already on
                out += ev.copy(detail = "level-change detector: ${ev.detail}")
            }
        }
        return out
    }
}
