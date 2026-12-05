package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/**
 * Detector logic tests on SYNTHETIC signals (they test the rules, not real-world accuracy).
 * Door pulse model: a pressure transient of ~0.15 hPa decaying over ~2 s, plus sensor noise.
 */
class DoorDetectorTest {
    private val rnd = Random(7)
    private val hz = 20.0
    private fun ns(sec: Double) = (sec * 1e9).toLong()

    /** Baseline 1013 hPa + noise; door transients at the given times (opening at t, closing at t+4 s). */
    private fun pressure(sec: Double, doors: List<Double>, noise: Double = 0.004, amp: Double = 0.15): Double {
        var p = 1013.0 + noise * rnd.nextDouble(-1.0, 1.0)
        for (d in doors) {
            if (sec >= d) p += amp * exp(-(sec - d) / 0.8) * sin(minOf((sec - d) * 6.0, 3.14))
            if (sec >= d + 4) p -= amp * exp(-(sec - d - 4) / 0.8) * sin(minOf((sec - d - 4) * 6.0, 3.14))
        }
        return p
    }

    private fun runBaro(doors: List<Double>, durSec: Double, noise: Double = 0.004): List<DoorSensorEvent> {
        val det = BarometerDoorDetector()
        val out = ArrayList<DoorSensorEvent>()
        var t = 0.0
        while (t < durSec) { out += det.onSample(ns(t), floatArrayOf(pressure(t, doors, noise).toFloat())); t += 1 / hz }
        return out
    }

    @Test fun quietSignalProducesNoTrigger() {
        val ev = runBaro(emptyList(), 120.0)
        assertTrue(ev.isEmpty())
    }

    @Test fun doorTransientTriggersEarlyAndCloses() {
        val ev = runBaro(listOf(20.0), 60.0)
        val onset = ev.first { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }
        val latency = onset.tNanos / 1e9 - 20.0
        assertTrue("latency $latency", latency in 0.0..1.0)
        assertTrue(ev.any { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED })
        assertTrue(ev.any { it.type == DoorSensorEventType.DOOR_CLOSED })
        assertEquals(1, ev.count { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING })
    }

    @Test fun refractoryPreventsRetriggerStorm() {
        val ev = runBaro(listOf(10.0, 40.0), 80.0)
        assertEquals(2, ev.count { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING })
    }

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

    @Test fun replayAndFeasibilityOnSyntheticTrace() {
        // Synthetic protocol: baseline, 5 entrance cycles, walking (small noise) — exercises the full analysis path.
        val tr = SensorTrace()
        val doors = listOf(60.0, 80.0, 100.0, 120.0, 140.0)
        tr.rows += TraceRow(0, TraceKinds.PHASE, label = "BASELINE")
        tr.rows += TraceRow(ns(50.0), TraceKinds.PHASE, label = "ENTRANCE_CYCLES")
        tr.rows += TraceRow(ns(160.0), TraceKinds.PHASE, label = "WALKING")
        doors.forEach { d ->
            tr.rows += TraceRow(ns(d + 0.3), TraceKinds.MARKER, label = Markers.ENTRANCE_OPEN)
            tr.rows += TraceRow(ns(d + 4.2), TraceKinds.MARKER, label = Markers.ENTRANCE_CLOSE)
        }
        var t = 0.0
        while (t < 220) { tr.rows += TraceRow(ns(t), TraceKinds.PRESSURE, pressure(t, doors)); t += 1 / hz }
        tr.rows.sortBy { it.tNanos }
        val rep = FeasibilityAnalyzer.analyzeBarometer(tr)!!
        assertEquals(5, rep.nOpenings)
        assertEquals(FeasibilityAnalyzer.Verdict.SUITABLE, rep.verdict)
        assertTrue(rep.sampleRateHz in 19.0..21.0)
        val replay = ReplayEvaluator.evaluate(tr)
        val a = replay.first { it.name.startsWith("A") }
        assertEquals(5, a.detected); assertEquals(0, a.missed); assertEquals(0, a.falseActivations)
        assertTrue(replay.first { it.name.startsWith("B") }.available.not())
        // round-trip through the CSV format
        val f = java.io.File.createTempFile("trace", ".csv"); tr.write(f)
        assertEquals(tr.rows.size, SensorTrace.read(f).rows.size); f.delete()
    }
}
