package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/**
 * Tests the automatic feasibility pipeline on a SYNTHETIC experiment (logic only, not real-world accuracy):
 * audio with door clicks/impacts/lock melodies/footsteps/vibration buzzes + a matching magnetometer trace.
 */
class AutoFeasibilityTest {
    private val sr = 16_000
    private val S = 1_000_000_000L
    private val rnd = Random(3)

    // ---- synthetic audio primitives -------------------------------------------------------------
    private fun burst(x: FloatArray, tSec: Double, amp: Double, decayMs: Double) {
        val k = (tSec * sr).toInt(); val n = (decayMs * 8 * sr / 1000).toInt()
        for (i in 0 until n) if (k + i < x.size) x[k + i] += (amp * exp(-i / (decayMs * sr / 1000)) * rnd.nextDouble(-1.0, 1.0)).toFloat()
    }
    private fun tone(x: FloatArray, tSec: Double, durSec: Double, f: Double, amp: Double) {
        val k = (tSec * sr).toInt(); val n = (durSec * sr).toInt()
        for (i in 0 until n) if (k + i < x.size) x[k + i] += (amp * sin(2 * PI * f * i / sr)).toFloat()
    }
    private fun melody(x: FloatArray, tSec: Double) = listOf(1047.0, 1319.0, 1568.0, 2093.0).forEachIndexed { i, f -> tone(x, tSec + 0.12 * i, 0.12, f, 0.2) }

    private data class Synthetic(val trace: SensorTrace, val audio: FloatArray, val opens: List<Double>, val closes: List<Double>)

    /** Stages (s): GET_READY 0-5, BASELINE 5-25, ENTRANCE 25-125 (5 cycles), WALKING 125-155, STANDING 155-175, INTERIOR 175-220. */
    private fun experiment(audioOffsetSec: Double = 0.3): Synthetic {
        val dur = 222.0
        val audio = FloatArray(((dur - audioOffsetSec) * sr).toInt()) { (0.002 * rnd.nextDouble(-1.0, 1.0)).toFloat() }
        fun at(t: Double) = t - audioOffsetSec   // audio time of trace time t
        val tr = SensorTrace(); val rows = tr.rows
        val stages = listOf("GET_READY" to 0.0, "BASELINE" to 5.0, "ENTRANCE_CYCLES" to 25.0, "WALKING" to 125.0, "STANDING_SITTING" to 155.0, "INTERIOR_DOORS" to 175.0, "DONE" to 220.0)
        stages.forEach { (n, t) -> rows += TraceRow((t * S).toLong(), TraceKinds.PHASE, label = n); if (t > 0 && n != "DONE") rows += TraceRow((t * S).toLong(), TraceKinds.CUE, label = "STAGE:$n") }
        val opens = ArrayList<Double>(); val closes = ArrayList<Double>()
        for (k in 0 until 5) {
            val cue = 25.0 + 3 + k * 20.0
            rows += TraceRow((cue * S).toLong(), TraceKinds.CUE, label = "CYCLE:ENTRANCE_CYCLES:${k + 1}")
            tone(audio, at(cue), 0.36, 180.0, 0.05)         // vibration buzz (must be masked)
            opens += cue + 4; closes += cue + 9
            burst(audio, at(cue + 4), 0.15, 10.0)            // handle click
            burst(audio, at(cue + 9), 0.5, 30.0)             // door slam
            melody(audio, at(cue + 10.5))                    // auto-lock melody
        }
        for (k in 0 until 3) {
            val cue = 175.0 + 3 + k * 15.0
            rows += TraceRow((cue * S).toLong(), TraceKinds.CUE, label = "CYCLE:INTERIOR_DOORS:${k + 1}")
            tone(audio, at(cue), 0.36, 180.0, 0.05)
            burst(audio, at(cue + 3), 0.12, 10.0); burst(audio, at(cue + 7), 0.4, 25.0)
        }
        var t = 126.0; while (t < 154) { burst(audio, at(t), 0.05, 15.0); rows += TraceRow((t * S).toLong(), TraceKinds.STEP, 1.0); t += 0.55 }
        // Magnetometer at 20 Hz (|B| = a): a 15 µT V-shaped dip (0.8 s) at each entrance crossing (cue+4), followed by a
        // level step alternating OUT (+6 µT, odd cycles) and IN (−2.5 µT, even cycles); flat with noise elsewhere.
        // The legacy STEP rows above stay in the trace: the magnetometer-only analysis must ignore them.
        t = 0.0
        while (t < dur - 0.5) {
            var m = 36.0 + rnd.nextDouble(-0.3, 0.3)
            for (i in opens.indices) {
                val o = opens[i]
                if (t in o..(o + 0.8)) m -= 15 * (1 - abs(t - (o + 0.4)) / 0.4)
                if (t > o + 0.8) m += if (i % 2 == 0) 6.0 else -2.5
            }
            rows += TraceRow((t * S).toLong(), TraceKinds.MAGNETIC, m, 0.0, 0.0, abs(m))
            t += 0.05
        }
        rows += TraceRow(0, TraceKinds.WIFI, 1.0, 1.0, -50.0, label = "wifi")
        // Audio clock pairs every 0.25 s: frame f was captured at boot time (audioOffset + f/sr).
        var f = 0L; while (f < audio.size) { val ns = ((audioOffsetSec + f / sr.toDouble()) * 1e9).toLong(); rows += TraceRow(ns, TraceKinds.AUDIO_CLOCK, f.toDouble(), ns.toDouble(), 1.0); f += 4000 }
        rows.sortBy { it.tNanos }
        return Synthetic(tr, audio, opens, closes)
    }

    @Test fun audioClockFitRecoversOffsetAndRate() {
        val rows = (0 until 100).map { i -> val f = i * 1600L; val ns = 5_000_000_000L + (f * 62_499.0).toLong(); TraceRow(ns, TraceKinds.AUDIO_CLOCK, f.toDouble(), ns.toDouble(), 1.0) }
        val c = AudioClock.fit(rows)!!
        assertEquals(5e9, c.toBootNanos(0).toDouble(), 1000.0)
        assertEquals(16_000.26, c.effectiveSampleRate, 0.05)
        assertTrue(c.quality.startsWith("AudioRecord"))
        val fb = AudioClock.fit(rows.map { it.copy(c = 0.0) })!!
        assertTrue(fb.quality.startsWith("FALLBACK"))
    }

    @Test fun detectorClassifiesAcousticShapes() {
        val x = FloatArray(10 * sr) { (0.002 * rnd.nextDouble(-1.0, 1.0)).toFloat() }
        burst(x, 2.0, 0.5, 30.0); melody(x, 5.0)
        val segs = AcousticReferenceDetector.detect(x)
        val impact = segs.single { abs(it.startSample / sr.toDouble() - 2.0) < 0.1 }
        assertEquals(AcousticReferenceDetector.Kind.IMPACT, impact.kind)
        assertTrue(impact.confidence >= 0.7)
        val mel = segs.single { abs(it.startSample / sr.toDouble() - 5.0) < 0.1 }
        assertEquals(AcousticReferenceDetector.Kind.MELODY, mel.kind)
        assertTrue("pitches ${mel.distinctPitches}", mel.distinctPitches >= 3)
        // pure noise floor: nothing detected
        assertTrue(AcousticReferenceDetector.detect(FloatArray(5 * sr) { (0.002 * rnd.nextDouble(-1.0, 1.0)).toFloat() }).isEmpty())
    }

    @Test fun automaticExperimentFindsReferencesAndCalibratesTheDipDetector() {
        val syn = experiment()
        val segs = AcousticReferenceDetector.detect(syn.audio)
        val tones = ToneDetector.detect(syn.audio)
        val current = MagneticFrameDetector.Params()
        val res = AutoFeasibilityAnalyzer.analyze(syn.trace, segs, tones, current, 120.0, alternatingDirections = true)
        val ev = res.events
        // lock melodies found by the tone detector and mapped onto the sensor clock (±60 ms)
        val locks = ev.filter { it.type == AutoFeasibilityAnalyzer.RefType.LOCK_SOUND && it.stage == "ENTRANCE_CYCLES" }
        assertEquals(5, locks.size)
        // the first two notes (1047/1319 Hz) are below the 1.5–4.6 kHz tone band, so the group starts at the 3rd note (+0.24 s)
        locks.zip(syn.closes).forEach { (e, c) -> assertEquals(c + 1.5 + 0.24, e.tNanos / 1e9, 0.06) }
        // the door slam before each melody is found as DOOR_CLOSE
        val closes = ev.filter { it.type == AutoFeasibilityAnalyzer.RefType.DOOR_CLOSE && it.stage == "ENTRANCE_CYCLES" }
        assertEquals(5, closes.size); closes.zip(syn.closes).forEach { (e, t) -> assertEquals(t, e.tNanos / 1e9, 0.06) }
        assertEquals(5, res.cycles.count { it.strict })
        // magnetometer-only comparison: dip detector, level-change detector and the production combination
        assertEquals(listOf("E", "F", "E+F"), res.tunedScores.map { it.config })
        val e = res.tunedScores.first { it.config == "E" }
        assertEquals(5, e.detected); assertEquals(0, e.falseActivations); assertEquals(5, e.directionCorrect)
        // trigger at the dip onset (cue+4), lock melody at cue+10.74 → ~6.5 s lead
        assertTrue("lead ${e.medianLead}", e.medianLead!! in 5.5..7.5)
        val c = res.tunedScores.first { it.config == "E+F" }
        assertEquals(5, c.detected); assertEquals(0, c.falseActivations); assertEquals(5, c.directionCorrect)
        // only the dip detector is fitted: dip threshold within the grid, direction threshold between the IN and OUT steps
        assertEquals(AutoFeasibilityAnalyzer.Recommendation.DIP_CALIBRATION, res.recommendation)
        assertTrue(res.tunedFrame.dipThresholdUt in 6.0..15.0)
        assertTrue("dir ${res.tunedFrame.directionThresholdUt}", res.tunedFrame.directionThresholdUt in -2.5..6.0)
        assertEquals(current, res.currentFrame)
        // the level-change thresholds are never fitted: always the frozen production values
        assertEquals(CombinedCrossingDetector.FROZEN_STEP_PARAMS, res.levelChangeParams)
        assertTrue(res.markdown.contains("no — fixed"))
        // per-cycle level-change features are reported: the outward cycle 1 reaches the fixed thresholds (step +6, rebound ≈ 21 µT)
        val out1 = res.cycles.first { it.stage == "ENTRANCE_CYCLES" && it.cycle == 1 }.level!!
        assertEquals("OUT", out1.decision.direction); assertTrue(out1.reboundUt > 11.0)
        assertNotNull(res.clock); assertTrue(res.markdown.contains("Acoustic-proxy validation"))
        assertTrue(res.markdown.contains("combined magnetic doorway-crossing detector"))
    }

    /** Step rows are context only: removing them changes no fit, score, direction or recommendation, only the Steps column. */
    @Test fun stepContextHasNoEffectOnTheCalibration() {
        val syn = experiment()
        val segs = AcousticReferenceDetector.detect(syn.audio); val tones = ToneDetector.detect(syn.audio)
        val noSteps = SensorTrace(syn.trace.metadata, ArrayList(syn.trace.rows.filter { it.kind != TraceKinds.STEP }))
        assertTrue(syn.trace.rows.any { it.kind == TraceKinds.STEP })
        val a = AutoFeasibilityAnalyzer.analyze(syn.trace, segs, tones, MagneticFrameDetector.Params(), 120.0, alternatingDirections = true)
        val b = AutoFeasibilityAnalyzer.analyze(noSteps, segs, tones, MagneticFrameDetector.Params(), 120.0, alternatingDirections = true)
        assertEquals(a.tunedFrame, b.tunedFrame); assertEquals(a.recommendation, b.recommendation)
        assertEquals(a.tunedScores, b.tunedScores); assertEquals(a.currentScores, b.currentScores)
        assertEquals(a.reasons, b.reasons); assertEquals(a.separation, b.separation)
        assertEquals(a.cycles.map { it.copy(steps = null) }, b.cycles)
        assertTrue(b.cycles.all { it.steps == null })
        assertTrue(a.cycles.all { it.steps != null })   // with step context the column is filled
    }

    @Test fun doorFrameDetectorFindsDipAndDirection() {
        fun run(step: Double): List<DoorSensorEvent> {
            val d = MagneticFrameDetector()
            val out = ArrayList<DoorSensorEvent>()
            var t = 0.0
            while (t < 20) {
                // level 36 µT, V-shaped 15 µT dip at 10–10.8 s, then a level step
                var m = 36.0 + rnd.nextDouble(-0.3, 0.3)
                if (t in 10.0..10.8) m -= 15 * (1 - abs(t - 10.4) / 0.4)
                if (t > 10.8) m += step
                out += d.onSample((t * S).toLong(), floatArrayOf(m.toFloat(), 0f, 0f)); t += 0.05
            }
            return out
        }
        val outward = run(+6.0)
        val on = outward.single { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }
        assertEquals(10.2, on.tNanos / 1e9, 0.3)
        assertEquals("OUT", outward.single { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }.direction)
        assertEquals("IN", run(-2.5).single { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }.direction)
        // a step inside the dead band (+1.8 ± 1.0 µT) is UNCERTAIN, not IN
        assertEquals(MagneticFrameDetector.UNCERTAIN, run(+1.2).single { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }.direction)
        // slow level change (walking past an appliance) is not a frame crossing
        val d = MagneticFrameDetector(); val ev = ArrayList<DoorSensorEvent>(); var t = 0.0
        while (t < 30) { ev += d.onSample((t * S).toLong(), floatArrayOf((36.0 - (if (t > 10) minOf(12.0, (t - 10) * 3) else 0.0)).toFloat(), 0f, 0f)); t += 0.05 }
        assertTrue(ev.none { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED })
    }

    @Test fun toneDetectorGroupsMelodyAndKeypad() {
        val x = FloatArray(12 * sr) { (0.01 * rnd.nextDouble(-1.0, 1.0)).toFloat() }
        tone(x, 2.0, 0.1, 2625.0, 0.05); tone(x, 2.15, 0.15, 3500.0, 0.05)              // lock-like: two notes
        for (k in 0 until 5) tone(x, 6.0 + 0.35 * k, 0.08, 2656.0, 0.05)                  // keypad: 5 equal beeps
        val g = ToneDetector.detect(x)
        assertEquals(ToneDetector.Kind.MELODY, g.single { abs(it.startSample / sr.toDouble() - 2.0) < 0.2 }.kind)
        assertEquals(ToneDetector.Kind.KEYPAD, g.single { abs(it.startSample / sr.toDouble() - 6.0) < 0.2 }.kind)
    }

    @Test fun withoutConfidentReferencesTheResultIsInconclusive() {
        val syn = experiment()
        val quiet = FloatArray(syn.audio.size) { (0.002 * rnd.nextDouble(-1.0, 1.0)).toFloat() }   // no audible door events
        val res = AutoFeasibilityAnalyzer.analyze(syn.trace, AcousticReferenceDetector.detect(quiet), ToneDetector.detect(quiet), MagneticFrameDetector.Params(), null)
        assertEquals(0, res.cycles.count { it.strict })
        assertEquals(AutoFeasibilityAnalyzer.Recommendation.NOT_RELIABLE, res.recommendation)
        assertTrue(res.reasons.any { it.startsWith("INCONCLUSIVE") })
    }
}
