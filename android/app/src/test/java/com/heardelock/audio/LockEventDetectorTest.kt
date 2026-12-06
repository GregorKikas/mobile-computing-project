package com.heardelock.audio

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.sin

/** Lock-event confirmation and de-duplication; parity with ml/src/evaluation/session.py via shared vectors. */
class LockEventDetectorTest {
    private val doc = JSONObject(File(javaClass.classLoader!!.getResource("parity/lock_event_vectors.json")!!.toURI()).readText())

    private fun replay(starts: List<Double>, p: List<Float>, t: Float, k: Int, stop: Boolean): List<LockEventDetector.LockEvent> {
        val d = LockEventDetector(t, k, doc.getDouble("refractory_s"))
        val out = ArrayList<LockEventDetector.LockEvent>()
        for (i in starts.indices) {
            d.feed(starts[i], p[i])?.let { out += it; if (stop) return out }
        }
        return out
    }

    @Test fun eventsMatchThePythonSessionReplay() {
        val cases = doc.getJSONArray("cases")
        assertTrue(cases.length() >= 40)
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val st = c.getJSONArray("starts_s").let { a -> List(a.length()) { a.getDouble(it) } }
            val p = c.getJSONArray("p_lock").let { a -> List(a.length()) { a.getDouble(it).toFloat() } }
            val ev = replay(st, p, c.getDouble("threshold").toFloat(), c.getInt("consecutive"), c.getBoolean("stop_after_lock"))
            val exp = c.getJSONArray("events")
            val name = "${c.getString("name")} t=${c.getDouble("threshold")} k=${c.getInt("consecutive")} stop=${c.getBoolean("stop_after_lock")}"
            assertEquals(name, exp.length(), ev.size)
            for (j in ev.indices) {
                assertEquals(name, exp.getJSONObject(j).getDouble("decision_s"), ev[j].decisionSec, 1e-9)
                assertEquals(name, exp.getJSONObject(j).getDouble("first_window_start_s"), ev[j].firstWindowStartSec, 1e-9)
            }
        }
    }

    @Test fun windowGridMatchesPython() {
        val g = doc.getJSONObject("window_starts")
        for (n in g.keys()) {
            val a = g.getJSONArray(n)
            assertEquals(List(a.length()) { a.getLong(it) }, AudioEventProcessor.windowStarts(n.toLong()))
        }
    }

    @Test fun consecutivePositiveWindowsAreOneEvent() {
        val d = LockEventDetector(0.8f, 1)
        val e = d.feed(0.0, 0.9f)!!
        assertNull(d.feed(0.5, 0.95f)); assertNull(d.feed(1.0, 0.99f))
        assertEquals(3, e.windows); assertEquals(0.99f, e.peakP, 1e-6f); assertEquals(1.0, e.decisionSec, 1e-9)
        assertNull(d.feed(1.5, 0.1f))
        assertNull("new run within the refractory period", d.feed(2.0, 0.9f))
        d.feed(2.5, 0.1f)
        assertEquals(7.0, d.feed(6.0, 0.9f)!!.decisionSec, 1e-9)
    }

    @Test fun twoConsecutiveRequiredMeansASingleSpikeIsIgnored() {
        val d = LockEventDetector(0.7f, 2)
        assertNull(d.feed(0.0, 0.99f)); assertNull(d.feed(0.5, 0.2f)); assertNull(d.feed(1.0, 0.9f))
        assertEquals(2.5, d.feed(1.5, 0.8f)!!.decisionSec, 1e-9)
    }

    @Test fun locatorProposesTheMelodyOfThisLockAndIgnoresKeypadTones() {
        val sr = AudioConfig.SAMPLE_RATE
        fun signal(vararg notes: Pair<Double, Double>): ShortArray {
            val x = ShortArray(sr * 3) { ((it * 7919 % 400) - 200).toShort() }
            for ((t0, f) in notes) { val a = (t0 * sr).toInt(); for (i in 0 until (0.12 * sr).toInt()) x[a + i] = (x[a + i] + 6000 * sin(2 * Math.PI * f * i / sr)).toInt().toShort() }
            return x
        }
        val p = LockMelodyLocator.propose(signal(1.5 to 2625.0, 1.65 to 3500.0, 1.8 to 4188.0))!!
        assertEquals(1.5, p.startSec, 0.05); assertEquals(1.92, p.endSec, 0.06)
        assertNull(LockMelodyLocator.propose(signal(0.5 to 2656.0, 0.8 to 2656.0, 1.1 to 2656.0, 1.4 to 2656.0)))
    }

    @Test fun vizHelpersHaveTheRightShape() {
        val s = ShortArray(AudioConfig.SAMPLE_RATE * 2) { (it % 100).toShort() }
        val (lo, hi) = AudioViz.envelope(s, 50)
        assertEquals(50, lo.size); assertTrue(hi.all { it >= 0f })
        val (cols, data) = AudioViz.logMelSpectrogram(s, 100)
        assertEquals(100, cols); assertEquals(100 * AudioConfig.N_MELS, data.size)
    }
}
