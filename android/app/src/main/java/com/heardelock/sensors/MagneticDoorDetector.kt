package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Fallback rule-based detector on the magnetic-field magnitude |B| (orientation-invariant, so it
 * tolerates phone rotation as far as practical). Threshold comes from the user's own calibration —
 * there is no universal threshold.
 *
 * IDLE -> POSSIBLE when |m_s - baseline| >= thresholdUt (mic starts here)
 * POSSIBLE -> CONFIRMED when the excursion persists >= minDurationSec; else CANCELLED
 * CONFIRMED -> DOOR_CLOSED when |m_s - baseline| <= release*threshold for quietSec, or maxEventSec
 */
class MagneticDoorDetector(var params: Params = Params()) : DoorEventDetector {
    data class Params(
        val thresholdUt: Double = 8.0,
        val release: Double = 0.5,
        val minDurationSec: Double = 0.3,
        val quietSec: Double = 2.0,
        val maxEventSec: Double = 45.0,
        val refractorySec: Double = 5.0,
        val baselineTauSec: Double = 5.0,
        val smoothSec: Double = 0.2,
    )

    override val source = DoorSensorSource.MAGNETOMETER
    override var state = DetectorState.IDLE
        private set
    var baseline = Double.NaN
        private set
    var smoothed = Double.NaN
        private set
    private var lastT = 0L
    private var stateSince = 0L
    private var quietSince = 0L

    override fun reset() { state = DetectorState.IDLE; baseline = Double.NaN; smoothed = Double.NaN; lastT = 0 }

    override fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent> {
        val m = sqrt((values[0] * values[0] + values[1] * values[1] + values[2] * values[2]).toDouble())
        val dt = if (lastT == 0L) 0.0 else (tNanos - lastT) / 1e9
        lastT = tNanos
        val pr = params
        smoothed = if (smoothed.isNaN()) m else smoothed + (dt / pr.smoothSec).coerceAtMost(1.0) * (m - smoothed)
        if (baseline.isNaN()) baseline = smoothed
        if (state == DetectorState.IDLE) baseline += (dt / pr.baselineTauSec).coerceAtMost(1.0) * (smoothed - baseline)
        val dev = abs(smoothed - baseline)
        val out = ArrayList<DoorSensorEvent>(1)
        fun emit(type: DoorSensorEventType) {
            out += DoorSensorEvent(type, tNanos, source, "|B|=%.1f µT, dev=%.1f µT (thr %.1f)".format(smoothed, dev, pr.thresholdUt))
        }
        fun go(s: DetectorState) { state = s; stateSince = tNanos }
        val sec = { since: Long -> (tNanos - since) / 1e9 }
        when (state) {
            DetectorState.IDLE -> if (dev >= pr.thresholdUt) { go(DetectorState.POSSIBLE_DOOR_OPENING); emit(DoorSensorEventType.POSSIBLE_DOOR_OPENING) }
            DetectorState.POSSIBLE_DOOR_OPENING -> when {
                dev < pr.release * pr.thresholdUt -> { emit(DoorSensorEventType.DOOR_OPENING_CANCELLED); go(DetectorState.REFRACTORY) }
                sec(stateSince) >= pr.minDurationSec -> { quietSince = 0; go(DetectorState.DOOR_OPENING_CONFIRMED); emit(DoorSensorEventType.DOOR_OPENING_CONFIRMED) }
            }
            DetectorState.DOOR_OPENING_CONFIRMED, DetectorState.DOOR_CLOSING -> {
                if (dev <= pr.release * pr.thresholdUt) { if (quietSince == 0L) quietSince = tNanos } else quietSince = 0
                if ((quietSince != 0L && sec(quietSince) >= pr.quietSec) || sec(stateSince) >= pr.maxEventSec) {
                    emit(DoorSensorEventType.DOOR_CLOSED); go(DetectorState.REFRACTORY)
                }
            }
            DetectorState.REFRACTORY -> if (sec(stateSince) >= pr.refractorySec) { baseline = smoothed; go(DetectorState.IDLE) }
        }
        return out
    }
}
