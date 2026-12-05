package com.heardelock.sensors

import kotlin.math.abs
import kotlin.math.sign

/**
 * Rule-based barometric door-event detector (no ML).
 *
 * IDLE -> POSSIBLE_DOOR_OPENING   when |rate| >= onsetRate or |delta| >= onsetDelta      (mic starts here)
 * POSSIBLE -> CONFIRMED           when, within confirmTimeout, the 3 s window std >= confirmStd and either
 *                                 the peak |delta| since onset >= onsetDelta, or >= 3 samples exceeded onsetRate,
 *                                 or the deviation persisted over >= 2 window updates (0.5 s apart)
 * POSSIBLE -> CANCELLED -> REFRACTORY  otherwise
 * CONFIRMED -> DOOR_CLOSING       on a new transient (|rate| >= onsetRate) at least closingMinAfterOpen later
 * CLOSING/CONFIRMED -> DOOR_CLOSED when quiet (|rate| < release*onsetRate and std < release*confirmStd)
 *                                 for quietSec, or maxEventSec elapsed
 * REFRACTORY -> IDLE              after refractorySec (hysteresis: no immediate re-trigger)
 * The baseline is frozen from onset until the detector returns to IDLE.
 */
class BarometerDoorDetector(var params: Params = Params()) : DoorEventDetector {
    data class Params(
        val onsetRateHpaPerS: Double = 0.06,
        val onsetDeltaHpa: Double = 0.05,
        val confirmStdHpa: Double = 0.015,
        val release: Double = 0.5,
        val confirmTimeoutSec: Double = 3.0,
        val closingMinAfterOpenSec: Double = 1.5,
        val quietSec: Double = 2.0,
        val maxEventSec: Double = 45.0,
        val refractorySec: Double = 5.0,
    )

    override val source = DoorSensorSource.BAROMETER
    val features = PressureFeatureExtractor()
    override var state = DetectorState.IDLE
        private set
    private var stateSince = 0L
    private var openedAt = 0L
    private var quietSince = 0L
    private var persistCount = 0
    private var onsetSign = 0.0
    private var peakDelta = 0.0
    private var strongRateCount = 0

    override fun reset() { features.reset(); state = DetectorState.IDLE; persistCount = 0 }

    override fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent> {
        val windowUpdate = features.add(tNanos, values[0].toDouble())
        val f = features.snapshot ?: return emptyList()
        val pr = params
        val out = ArrayList<DoorSensorEvent>(1)
        fun emit(type: DoorSensorEventType) {
            out += DoorSensorEvent(type, tNanos, source,
                "Δ=%.3f hPa, rate=%.3f hPa/s, std=%.3f, crossings=%d".format(f.delta, f.rate, f.windowStd, f.meanCrossings))
        }
        fun go(s: DetectorState) { state = s; stateSince = tNanos }
        val sec = { since: Long -> (tNanos - since) / 1e9 }
        val strongRate = abs(f.rate) >= pr.onsetRateHpaPerS
        val strongDelta = abs(f.delta) >= pr.onsetDeltaHpa
        val quiet = abs(f.rate) < pr.release * pr.onsetRateHpaPerS && f.windowStd < pr.release * pr.confirmStdHpa

        when (state) {
            DetectorState.IDLE -> if (f.sampleRateHz > 0 && (strongRate || strongDelta)) {
                features.freezeBaseline = true
                persistCount = 0; peakDelta = abs(f.delta); strongRateCount = if (strongRate) 1 else 0
                onsetSign = if (strongRate) sign(f.rate) else sign(f.delta)
                go(DetectorState.POSSIBLE_DOOR_OPENING)
                emit(DoorSensorEventType.POSSIBLE_DOOR_OPENING)
            }
            DetectorState.POSSIBLE_DOOR_OPENING -> {
                if (windowUpdate && (abs(f.delta) >= pr.release * pr.onsetDeltaHpa || strongRate)) persistCount++
                peakDelta = maxOf(peakDelta, abs(f.delta))
                if (strongRate) strongRateCount++
                val evidence = peakDelta >= pr.onsetDeltaHpa || strongRateCount >= 3 || persistCount >= 2
                if (f.windowStd >= pr.confirmStdHpa && evidence) {
                    openedAt = tNanos; quietSince = 0
                    go(DetectorState.DOOR_OPENING_CONFIRMED)
                    emit(DoorSensorEventType.DOOR_OPENING_CONFIRMED)
                } else if (sec(stateSince) > pr.confirmTimeoutSec) {
                    emit(DoorSensorEventType.DOOR_OPENING_CANCELLED)
                    go(DetectorState.REFRACTORY)
                }
            }
            DetectorState.DOOR_OPENING_CONFIRMED -> {
                if (sec(openedAt) >= pr.closingMinAfterOpenSec && strongRate) {
                    quietSince = 0
                    go(DetectorState.DOOR_CLOSING)
                    emit(DoorSensorEventType.DOOR_CLOSING)
                } else {
                    closeIfQuiet(quiet, tNanos, pr, ::emit)
                }
            }
            DetectorState.DOOR_CLOSING -> closeIfQuiet(quiet, tNanos, pr, ::emit)
            DetectorState.REFRACTORY -> if (sec(stateSince) >= pr.refractorySec) {
                features.freezeBaseline = false
                go(DetectorState.IDLE)
            }
        }
        return out
    }

    private fun closeIfQuiet(
        quiet: Boolean, tNanos: Long, pr: Params,
        emit: (DoorSensorEventType) -> Unit,
    ): Boolean {
        if (quiet) { if (quietSince == 0L) quietSince = tNanos } else quietSince = 0
        val quietLongEnough = quietSince != 0L && (tNanos - quietSince) / 1e9 >= pr.quietSec
        val timedOut = (tNanos - openedAt) / 1e9 >= pr.maxEventSec
        if ((state == DetectorState.DOOR_CLOSING && quietLongEnough) || timedOut ||
            (state == DetectorState.DOOR_OPENING_CONFIRMED && quietLongEnough && (tNanos - openedAt) / 1e9 > 20)) {
            emit(DoorSensorEventType.DOOR_CLOSED)
            state = DetectorState.REFRACTORY; stateSince = tNanos
            return true
        }
        return false
    }
}
