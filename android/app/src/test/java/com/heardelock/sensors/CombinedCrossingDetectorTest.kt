package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/** Production crossing detector = dip detector (E) ∪ level-change detector (F), thresholds frozen (synthetic shapes). */
class CombinedCrossingDetectorTest {
    private val hz = 20.0                 // the app's real magnetometer rate
    private val e = MagneticFrameDetector.Params(dipThresholdUt = 8.5, directionThresholdUt = 1.288)

    private fun crossing(depth: Double, step: Double, hump: Double = 0.0, dipSec: Double = 0.7, tDip: Double) = { t: Double ->
        val half = dipSec / 2
        var m = 0.0
        if (t >= tDip - half && t <= tDip + half) m -= depth * (1 - abs(t - tDip) / half)
        if (t > tDip + half) { val a = t - (tDip + half); m += step + hump * exp(-a / 2.5) * (1 - exp(-a / 0.2)) }
        m
    }

    private fun run(until: Double, vararg parts: (Double) -> Double, noise: Double = 0.2): List<Pair<Double, DoorSensorEvent>> {
        val d = CombinedCrossingDetector(e)
        val rnd = Random(3); val out = ArrayList<Pair<Double, DoorSensorEvent>>()
        var i = 0
        while (i / hz < until) {
            val t = i / hz
            val v = 38 + parts.sumOf { it(t) } + rnd.nextDouble(-noise, noise)
            d.onSample((t * 1e9).toLong(), floatArrayOf(v.toFloat(), 0f, 0f)).forEach { out += t to it }
            i++
        }
        return out
    }

    @Test fun shallowOutwardCrossingMissedByTheDipDetectorIsAddedByTheLevelChangeDetector() {
        val ev = run(30.0, crossing(7.0, 7.0, 8.0, tDip = 10.0))
        val types = ev.map { it.second.type }
        assertEquals(listOf(DoorSensorEventType.POSSIBLE_DOOR_OPENING, DoorSensorEventType.DOOR_OPENING_CONFIRMED), types)
        assertEquals("OUT", ev.last().second.direction)
        assertTrue(ev.all { it.second.detail.startsWith("level-change detector") })
        assertTrue("decision ~3-4 s after the dip", ev.first().first in 12.5..15.0)
    }

    @Test fun deepInwardCrossingIsReportedOnceByTheDipDetector() {
        val ev = run(30.0, crossing(20.0, -5.0, dipSec = 1.4, tDip = 10.0))
        val confirmed = ev.filter { it.second.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }
        assertEquals(1, confirmed.size)
        assertEquals("IN", confirmed.single().second.direction)
        assertTrue(confirmed.single().second.detail.startsWith("dip detector"))
        assertEquals(1, ev.count { it.second.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING })
        assertTrue("microphone starts at the dip, before F could decide", ev.first().first < 10.5)
    }

    @Test fun ordinaryMovementProducesNothing() {
        val walk = { t: Double -> 1.5 * sin(2 * PI * 1.2 * t) + 3 * sin(2 * PI * t / 40) }
        assertTrue(run(120.0, walk, noise = 0.4).isEmpty())
    }

    @Test fun frozenLevelChangeParametersAreTheShadowTestValues() {
        val p = CombinedCrossingDetector.FROZEN_STEP_PARAMS
        assertEquals(listOf(3.0, 3.0, 11.0, 0.5), listOf(p.dipMinUt, p.stepMinUt, p.reboundMinUt, p.directionMarginUt))
    }
}
