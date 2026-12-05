package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/**
 * Experimental step-crossing detector on SYNTHETIC |B| signals shaped like the real crossings of 2026-12-05
 * (outward: V dip, overshoot to ≈ +8 µT, settling at ≈ +4 µT; inward: deep dip, settling ≈ −5 µT). Not real data.
 */
class MagneticStepCrossingDetectorTest {
    private val hz = 50.0

    /**
     * Level [base] µT; raw V dip of [depth] µT over [dipSec] centred at [tDip]; afterwards an overshoot of [hump] µT
     * (rise 0.2 s, decay 2.5 s) on top of the persistent change [step]. Smoothing (EMA 0.2 s) makes the detected dip
     * shallower than [depth]: depth 10 / 0.7 s ≈ 7 µT, depth 24 / 1.6 s ≈ 20 µT.
     */
    private fun crossing(depth: Double, step: Double, hump: Double = 0.0, dipSec: Double = 0.7, tDip: Double = 10.0, dur: Double = 25.0,
                         noiseSd: Double = 0.2, seed: Int = 1, base: Double = 36.0, t0: Double = 0.0): List<Pair<Double, Double>> {
        val rnd = Random(seed)
        return (0 until (dur * hz).toInt()).map { i ->
            val t = i / hz
            val half = dipSec / 2
            var m = base
            if (t >= tDip - half && t <= tDip + half) m -= depth * (1 - abs(t - tDip) / half)
            if (t > tDip + half) {
                val a = t - (tDip + half)
                m += step + hump * exp(-a / 2.5) * (1 - exp(-a / 0.2))
            }
            t0 + t to m + rnd.nextGaussian(noiseSd)
        }
    }

    private fun Random.nextGaussian(sd: Double): Double {
        val u = nextDouble(1e-12, 1.0); val v = nextDouble()
        return sd * kotlin.math.sqrt(-2 * kotlin.math.ln(u)) * kotlin.math.cos(2 * PI * v)
    }

    private class Run(val events: List<DoorSensorEvent>, val det: MagneticStepCrossingDetector) {
        val confirmed get() = events.filter { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }
        val onsets get() = events.filter { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }
    }

    private fun run(sig: List<Pair<Double, Double>>, p: MagneticStepCrossingDetector.Params = MagneticStepCrossingDetector.Params()): Run {
        val d = MagneticStepCrossingDetector(p)
        val ev = sig.flatMap { (t, m) -> d.onSample((t * 1e9).toLong(), floatArrayOf(m.toFloat(), 0f, 0f)) }
        return Run(ev, d)
    }

    @Test fun shallowOutwardCrossingIsDetectedAtDecisionTimeNotAtTheDip() {
        // ≈ 7 µT detected dip: below the 8.5 µT threshold of the current detector (like session 2 cycle 1, 7.4 µT)
        val sig = crossing(depth = 10.0, step = 4.0, hump = 9.0)
        val r = run(sig)
        assertEquals("OUT", r.confirmed.single().direction)
        val tDecision = r.confirmed.single().tNanos / 1e9
        // microphone starts only after the persistent change was observed: ≈ dip end (10.35 s) + 3 s
        assertEquals(13.4, tDecision, 0.3)
        assertEquals(r.confirmed.single().tNanos, r.onsets.single().tNanos)
        assertTrue("no microphone during the dip", r.events.none { it.tNanos / 1e9 < 13.0 })
        // the current dip detector misses it
        val e = MagneticFrameDetector(MagneticFrameDetector.Params(dipThresholdUt = 8.5))
        val eEv = sig.flatMap { (t, m) -> e.onSample((t * 1e9).toLong(), floatArrayOf(m.toFloat(), 0f, 0f)) }
        assertTrue(eEv.none { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING })
    }

    @Test fun inwardCrossingIsDetectedAsIn() {
        val r = run(crossing(depth = 24.0, step = -5.0, dipSec = 1.6))
        assertEquals("IN", r.confirmed.single().direction)
    }

    @Test fun ordinaryMovementDoesNotTrigger() {
        val rnd = Random(3)
        // walking: 1.2 Hz gait sway ±1.5 µT, slow room-to-room drift ±4 µT, small transient dips without a persistent change
        val walk = (0 until (120 * hz).toInt()).map { i ->
            val t = i / hz
            var m = 38 + 1.5 * sin(2 * PI * 1.2 * t) + 4 * sin(2 * PI * t / 40) + rnd.nextGaussian(0.4)
            for (c in listOf(20.0, 55.0, 90.0)) if (abs(t - c) < 0.4) m -= 6 * (1 - abs(t - c) / 0.4)
            t to m
        }
        assertTrue(run(walk).confirmed.isEmpty())
        // a dip that returns to the same level (no persistent change) and a slow level ramp (no dip)
        assertTrue(run(crossing(depth = 9.0, step = 0.0)).confirmed.isEmpty())
        val ramp = (0 until (30 * hz).toInt()).map { i -> val t = i / hz; t to 36 - (if (t > 10) minOf(10.0, (t - 10) * 2) else 0.0) }
        assertTrue(run(ramp).confirmed.isEmpty())
        // sitting down: shallow dip + moderate persistent change but weak rebound (like the 8.9 µT candidate in session 1)
        val sit = run(crossing(depth = 8.0, step = 3.6, dipSec = 1.8))
        assertTrue(sit.confirmed.isEmpty())
        assertTrue(sit.det.candidates.single().stepUt >= 3.0)   // rejected by the rebound, not by the step
    }

    @Test fun noisySignalsStillWorkAndNoiseAloneDoesNotTrigger() {
        for (seed in 1..5) {
            val r = run(crossing(depth = 10.0, step = 4.0, hump = 9.0, noiseSd = 0.8, seed = seed))
            assertEquals("seed $seed", "OUT", r.confirmed.singleOrNull()?.direction)
        }
        val rnd = Random(9)
        val noise = (0 until (120 * hz).toInt()).map { i -> i / hz to 37 + rnd.nextGaussian(1.0) }
        assertTrue(run(noise).confirmed.isEmpty())
    }

    @Test fun smallPersistentChangeGivesUncertainDirectionNeverIn() {
        val p = MagneticStepCrossingDetector.Params(stepMinUt = 2.0, directionMarginUt = 1.0, reboundMinUt = 8.0)
        // step +2.4 µT: persistent (≥ 2.0) but inside the direction margin (< 3.0)
        val r = run(crossing(depth = 9.0, step = 2.4), p)
        assertEquals(MagneticFrameDetector.UNCERTAIN, r.confirmed.single().direction)
        val c = r.det.candidates.single()
        fun dec(step: Double) = MagneticStepCrossingDetector.decide(c.copy(stepUt = step, lastUt = step), p)
        assertEquals("OUT", dec(3.0).direction); assertEquals("IN", dec(-3.0).direction)
        assertEquals(MagneticFrameDetector.UNCERTAIN, dec(-2.5).direction)
        assertFalse(dec(1.5).crossing)
        // a change that flips sign at the end is not persistent
        assertFalse(MagneticStepCrossingDetector.decide(c.copy(stepUt = 4.0, lastUt = -1.0), p).crossing)
    }

    @Test fun candidatesDoNotDependOnDecisionThresholds() {
        val sig = crossing(depth = 10.0, step = 4.0, hump = 9.0) + crossing(depth = 24.0, step = -5.0, dipSec = 1.6, base = 40.0, t0 = 25.0)
        val a = run(sig, MagneticStepCrossingDetector.Params(stepMinUt = 1.0, reboundMinUt = 4.0)).det.candidates
        val b = run(sig, MagneticStepCrossingDetector.Params(stepMinUt = 50.0, reboundMinUt = 50.0)).det.candidates
        assertEquals(a, b); assertEquals(2, a.size)
    }

    @Test fun evaluationMeasuresLeadFromMicrophoneStartAndMergesFalseActivations() {
        val s = 1_000_000_000L
        val truth = listOf(CrossingEvaluation.Truth(1, 100 * s, "OUT"), CrossingEvaluation.Truth(2, 200 * s, "IN"))
        val trig = listOf(
            CrossingEvaluation.Trigger(96 * s, 96 * s, "OUT", "F"),            // decision 4 s before the lock → lead 4.0
            CrossingEvaluation.Trigger(199_500_000_000L, null, null, "E"),     // only 0.5 s before the lock → not in time
            CrossingEvaluation.Trigger(300 * s, null, null, "E"), CrossingEvaluation.Trigger(310 * s, null, null, "E"),   // one activation
            CrossingEvaluation.Trigger(400 * s, 401 * s, "OUT", "E"),
        )
        val sc = CrossingEvaluation.score("t", trig, truth, { it >= 250 * s }, 0.1)
        assertEquals(4.0, sc.cycles[0].micLeadS!!, 1e-9); assertTrue(sc.cycles[0].directionCorrect)
        assertNull(sc.cycles[1].micLeadS)
        assertEquals(2, sc.falseActivations)
        assertNotNull(sc.medianMicLead)
        assertFalse(sc.meetsCriteria)
    }
}
