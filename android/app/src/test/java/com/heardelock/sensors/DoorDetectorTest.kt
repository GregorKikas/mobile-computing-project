package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

/**
 * Detector logic tests on SYNTHETIC signals (they test the rules, not real-world accuracy).
 * The barometer detector and its marker-based analysis were removed from the app on 2026-12-07 (magnetometer only);
 * their historical results stay in SENSOR_EVALUATION.md.
 */
class DoorDetectorTest {
    private val rnd = Random(7)
    private fun ns(sec: Double) = (sec * 1e9).toLong()

    @Test fun magneticExcursionTriggersAndReturns() {
        val det = MagneticDoorDetector(MagneticDoorDetector.Params(thresholdUt = 6.0))
        val out = ArrayList<DoorSensorEvent>()
        var t = 0.0
        while (t < 40) {
            val bump = if (t in 15.0..18.0) 15.0 else 0.0
            val x = 30.0 + bump + rnd.nextDouble(-0.5, 0.5)
            out += det.onSample(ns(t), floatArrayOf(x.toFloat(), 20f, -10f)); t += 0.05
        }
        assertEquals(1, out.count { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING })
        assertTrue(out.any { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED })
        assertTrue(out.any { it.type == DoorSensorEventType.DOOR_CLOSED })
    }

    /** Sessions recorded before 2026-12-07 contain pressure, step and accelerometer rows: they must still be readable. */
    @Test fun traceCsvRoundTripKeepsLegacyRows() {
        val tr = SensorTrace()
        tr.rows += TraceRow(0, TraceKinds.PHASE, label = "BASELINE")
        var t = 0.0
        while (t < 10) { tr.rows += TraceRow(ns(t), TraceKinds.MAGNETIC, 30.0, 10.0, -20.0, 37.4); t += 0.05 }
        tr.rows += TraceRow(ns(1.0), TraceKinds.PRESSURE, 1013.2)
        tr.rows += TraceRow(ns(2.0), TraceKinds.STEP, 1.0)
        tr.rows += TraceRow(ns(3.0), TraceKinds.ACCEL, 0.0, 0.0, 9.81, 9.81)
        tr.rows.sortBy { it.tNanos }
        val f = java.io.File.createTempFile("trace", ".csv"); tr.write(f)
        val back = SensorTrace.read(f); f.delete()
        assertEquals(tr.rows.size, back.rows.size)
        assertEquals(200, back.of(TraceKinds.MAGNETIC).size)
        assertEquals(1, back.of(TraceKinds.PRESSURE).size)
    }
}
