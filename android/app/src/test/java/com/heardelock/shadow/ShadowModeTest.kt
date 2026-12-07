package com.heardelock.shadow

import com.heardelock.sensors.MagneticFrameDetector
import com.heardelock.shadow.ShadowRow.Kind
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

/** Shadow-mode logging on SYNTHETIC signals (shapes as in the 2026-12-05 sessions). */
class ShadowModeTest {
    private val hz = 50.0
    private val S = 1_000_000_000L

    private fun crossing(depth: Double, step: Double, hump: Double = 0.0, dipSec: Double = 0.7, tDip: Double, base: Double = 36.0) = { t: Double ->
        val half = dipSec / 2
        var m = 0.0
        if (t >= tDip - half && t <= tDip + half) m -= depth * (1 - abs(t - tDip) / half)
        if (t > tDip + half) { val a = t - (tDip + half); m += step + hump * exp(-a / 2.5) * (1 - exp(-a / 0.2)) }
        m
    }

    /** Feeds a signal made of [parts] (summed on a 36 µT base) to a monitor; returns the rows. */
    private fun feed(m: ShadowMonitor, until: Double, vararg parts: (Double) -> Double, noise: Double = 0.2, onTime: (Double) -> Unit = {}) {
        val rnd = Random(4)
        var i = 0
        while (i / hz < until) {
            val t = i / hz
            onTime(t)
            val v = 36 + parts.sumOf { it(t) } + rnd.nextDouble(-noise, noise)
            m.onMagnetic((t * S).toLong(), floatArrayOf(v.toFloat(), 0f, 0f))
            i++
        }
    }

    private fun monitor(rows: MutableList<ShadowRow>) = ShadowMonitor(ShadowMonitor.PROVISIONAL, { rows += it })

    @Test fun shadowOnlyOutwardCrossingIsAHypotheticalExtraActivation() {
        val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
        m.start(0, "Magnetometer door-frame crossing (dip ≥ 8.5 µT)")
        feed(m, 30.0, crossing(10.0, 4.0, 9.0, tDip = 10.0))
        val c = rows.single { it.kind == Kind.SHADOW_CROSSING }
        assertEquals("OUT", c.direction)
        assertEquals(false, c.existingFired)
        assertTrue(c.combined!!.startsWith("EXTRA"))
        assertNotNull(c.dipUt); assertNotNull(c.reboundUt); assertNotNull(c.stepUt); assertTrue(c.confidence!! >= 0.5)
        val comb = rows.single { it.kind == Kind.COMBINED_TRIGGER }
        assertEquals("F", comb.combined); assertTrue(comb.detail.contains("HYPOTHETICAL"))
        assertEquals(c.tNanos, comb.tNanos)
        // the monitor only ever produced log rows: no microphone/state-machine kinds exist in its output except what it was told
        assertTrue(rows.none { it.kind == Kind.MIC_ON || it.kind == Kind.EXISTING_TRIGGER })
    }

    /** Step-detector events are walking CONTEXT only: they change the "activity" text and nothing else. */
    @Test fun stepsOnlyChangeTheActivityContext() {
        fun run(steps: Boolean): List<ShadowRow> {
            val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
            m.start(0, "production")
            var next = 5.0
            feed(m, 30.0, crossing(10.0, 4.0, 9.0, tDip = 10.0), onTime = { t -> if (steps && t >= next) { m.onStep((t * S).toLong()); next += 0.5 } })
            return rows
        }
        val without = run(false); val with = run(true)
        assertEquals(without.map { it.copy(activity = null) }, with.map { it.copy(activity = null) })
        assertEquals("no step context", without.single { it.kind == Kind.SHADOW_CROSSING }.activity)
        assertTrue(with.single { it.kind == Kind.SHADOW_CROSSING }.activity!!.startsWith("walking ("))
    }

    @Test fun existingDetectorFiringFirstIsRecordedAndNoExtraActivation() {
        val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
        m.start(0, "test")
        var told = false
        feed(m, 30.0, crossing(24.0, -5.0, dipSec = 1.6, tDip = 10.0), onTime = { t -> if (!told && t >= 9.5) { told = true; m.onExistingTrigger((9.5 * S).toLong(), "frame dip") } })
        val c = rows.single { it.kind == Kind.SHADOW_CROSSING }
        assertEquals("IN", c.direction); assertEquals(true, c.existingFired)
        assertEquals("existing detector already started the microphone", c.combined)
        assertEquals(listOf("E"), rows.filter { it.kind == Kind.COMBINED_TRIGGER }.map { it.combined })
    }

    @Test fun ordinaryMovementIsRecordedAsFalseOnlyWhenShadowFires() {
        val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
        m.start(0, "test")
        m.setOrdinary(1 * S, true)
        val walk = { t: Double -> 1.5 * sin(2 * PI * 1.2 * t) + 4 * sin(2 * PI * t / 40) + (if (abs(t - 30) < 0.4) -6 * (1 - abs(t - 30) / 0.4) else 0.0) }
        feed(m, 90.0, walk, noise = 0.4)
        // an ordinary-movement false trigger: a crossing-like shape during the ordinary period
        feed(m, 0.0)
        m.setOrdinary(90 * S, false)
        m.stop(91 * S, "end")
        val sum = ShadowReport.summarize(rows)
        assertEquals(0, sum.ordinaryShadow)
        assertTrue(sum.ordinaryHours > 0.02)
        assertTrue(sum.markdown.contains("False activations during user-marked ordinary activity"))

        val rows2 = ArrayList<ShadowRow>(); val m2 = monitor(rows2)
        m2.start(0, "test"); m2.setOrdinary(1 * S, true)
        feed(m2, 30.0, crossing(10.0, 4.0, 9.0, tDip = 10.0))
        m2.stop(31 * S, "end")
        val s2 = ShadowReport.summarize(rows2)
        assertEquals(1, s2.ordinaryShadow); assertEquals(1, s2.ordinaryCombined); assertEquals(0, s2.ordinaryExisting)
        assertTrue(rows2.single { it.kind == Kind.SHADOW_CROSSING }.activity!!.contains("ordinary-activity period"))
    }

    @Test fun uncertainDirectionIsLoggedAsUncertain() {
        val rows = ArrayList<ShadowRow>()
        val m = ShadowMonitor(ShadowMonitor.PROVISIONAL.copy(stepMinUt = 2.0, directionMarginUt = 1.0, reboundMinUt = 8.0), { rows += it })
        m.start(0, "test")
        feed(m, 30.0, crossing(9.0, 2.4, tDip = 10.0))
        assertEquals(MagneticFrameDetector.UNCERTAIN, rows.single { it.kind == Kind.SHADOW_CROSSING }.direction)
        assertEquals(1, m.counts.uncertain)
    }

    @Test fun leadIsOnlyComputedAgainstCapturedLockMelodiesNeverEstimated() {
        val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
        m.start(0, "test")
        // crossing A at 10 s (shadow only, mic off → no reference); crossing B at 60 s with captured audio and a melody
        feed(m, 100.0, crossing(10.0, 4.0, 9.0, tDip = 10.0), crossing(24.0, -5.0, dipSec = 1.6, tDip = 60.0))
        val shadowTimes = rows.filter { it.kind == Kind.SHADOW_CROSSING }.map { it.tNanos }
        assertEquals(2, shadowTimes.size)
        m.onExistingTrigger(59 * S, "frame dip"); m.onMic(59 * S, true, "door onset")
        val melodyT = shadowTimes[1] + 3 * S
        m.onAudioAnalysed(ShadowAudioReference.Result(59 * S, 90 * S, "test clock", listOf(ShadowAudioReference.Melody(melodyT, 0.85, "lock-melody candidate"))))
        m.onMic(90 * S, false, "timeout")
        val sum = ShadowReport.summarize(rows)
        assertEquals(1, sum.leads.size)
        assertEquals(3.0, sum.leads.single().shadowLead!!, 1e-6)
        assertEquals((melodyT - 59 * S) / 1e9, sum.leads.single().existingLead!!, 1e-6)
        assertEquals(1, sum.shadowNoReference)          // crossing A: microphone was off
        assertTrue(sum.markdown.contains("NO ACOUSTIC REFERENCE (microphone off)"))
        // with no LOCK_MELODY row at all there are no leads, whatever the triggers
        assertTrue(ShadowReport.summarize(rows.filter { it.kind != Kind.LOCK_MELODY }).leads.isEmpty())
        // audio captured but no melody → reported as such
        val noMel = rows.filter { it.kind != Kind.LOCK_MELODY }
        assertEquals(1, ShadowReport.summarize(noMel).shadowAudioNoMelody)
    }

    @Test fun csvRoundTripKeepsAllFields() {
        val r = ShadowRow(123L, 456L, Kind.SHADOW_CROSSING, "OUT", 7.4, 0.7, 7.6, 4.0, 15.0, 0.68, false, "EXTRA activation, \"quoted\"", "walking (3 steps in 10 s)", null, "crossing OUT, with comma")
        val back = ShadowRow.parseCsv(ShadowRow.HEADER + "\n" + r.toCsv() + "\n").single()
        assertEquals(r, back)
        val m = ShadowRow(1L, 2L, Kind.MIC_ON)
        assertEquals(m, ShadowRow.parseCsv(m.toCsv()).single())
    }

    @Test fun audioReferenceMapsMelodyToBoottime() {
        val sr = 16_000
        val n = sr * 12
        val rnd = Random(2)
        val x = ShortArray(n) { (rnd.nextDouble(-300.0, 300.0)).toInt().toShort() }
        // two-tone melody (2625 + 3500 Hz) at 5.0 s, 0.15 s per note
        fun tone(t0: Double, f: Double) { val a = (t0 * sr).toInt(); for (i in 0 until (0.15 * sr).toInt()) x[a + i] = (x[a + i] + 6000 * sin(2 * PI * f * i / sr)).toInt().toShort() }
        tone(5.0, 2625.0); tone(5.2, 3500.0); tone(5.4, 2625.0)
        val boot0 = 1_000 * S
        val clock = (0 until 48).map { k -> val f = k * 4000L; Triple(f, boot0 + f * 62_500L, true) }   // 16 kHz → 62.5 µs per frame
        val r = ShadowAudioReference.analyse(x, n, clock)!!
        val mel = r.melodies.single()
        assertEquals(5.0, (mel.tNanos - boot0) / 1e9, 0.05)
        assertEquals(boot0, r.startNanos); assertEquals(12.0, (r.endNanos - r.startNanos) / 1e9, 0.01)
        assertNull(ShadowAudioReference.analyse(x, n, emptyList()))
        // a keypad-like two-tone group (1563 + 2656 Hz, no 3.5 kHz) is not a lock-melody reference
        val kp = ShortArray(n) { (rnd.nextDouble(-300.0, 300.0)).toInt().toShort() }
        fun toneK(t0: Double, f: Double) { val a = (t0 * sr).toInt(); for (i in 0 until (0.15 * sr).toInt()) kp[a + i] = (kp[a + i] + 6000 * sin(2 * PI * f * i / sr)).toInt().toShort() }
        toneK(5.0, 1563.0); toneK(5.2, 2656.0); toneK(5.4, 1563.0)
        val rk = ShadowAudioReference.analyse(kp, n, clock)!!
        assertTrue(rk.melodies.isEmpty()); assertEquals(1, rk.otherToneGroups)
        assertTrue(rk.others.single().detail.startsWith("not a lock reference"))
        val kr = ArrayList<ShadowRow>(); ShadowMonitor(ShadowMonitor.PROVISIONAL, { kr += it }).onAudioAnalysed(rk)
        assertEquals(listOf(Kind.AUDIO_ANALYSED, Kind.TONE_GROUP), kr.map { it.kind })      // diagnostic row, never a LOCK_MELODY
        val quiet = ShortArray(n) { (rnd.nextDouble(-300.0, 300.0)).toInt().toShort() }
        assertTrue(ShadowAudioReference.analyse(quiet, n, clock)!!.melodies.isEmpty())
        assertFalse(r.clockQuality.isEmpty())
    }

    @Test fun dipLongerThanTheLimitIsLoggedAsDiscardedNotSilentlyDropped() {
        val rows = ArrayList<ShadowRow>(); val m = monitor(rows)
        m.start(0, "test")
        feed(m, 30.0, crossing(12.0, 5.0, 9.0, dipSec = 6.0, tDip = 10.0))     // below ref − 3 µT for ≈ 3.7 s > maxDipSec 2.5 s
        assertTrue(rows.none { it.kind == Kind.SHADOW_CROSSING })
        val r = rows.single { it.kind == Kind.SHADOW_REJECTED }
        assertTrue(r.detail, r.detail.startsWith("discarded before decision: dip longer than"))
        assertTrue(r.dipUt!! > 3.0)
        assertEquals(1, m.counts.candidates)
    }

    @Test fun lockRuleAcceptsMeasuredLockMelodiesAndRejectsTunesAndKeypad() {
        // tone sets of lock melodies measured on the test door (2026-12-05/06)
        listOf(listOf(1875.0, 2625.0, 3500.0) to 4, listOf(2625.0, 3500.0, 4188.0) to 5, listOf(1750.0, 2094.0, 2625.0, 3500.0) to 4,
            listOf(2094.0, 2625.0, 3500.0) to 3, listOf(2625.0, 3500.0) to 2, listOf(2594.0, 3500.0, 4188.0) to 3,
            listOf(2094.0, 2625.0, 3500.0, 4188.0) to 4).forEach { (f, n) -> assertTrue("$f", ShadowAudioReference.isLockNoteSet(n, f)) }
        // the 18-note tune heard during the ordinary-activity period of the 2026-12-06 shadow test
        assertFalse(ShadowAudioReference.isLockNoteSet(18, listOf(1625.0, 2031.0, 2375.0, 2625.0, 3219.0, 3563.0, 3813.0)))
        assertFalse(ShadowAudioReference.isLockNoteSet(4, listOf(1625.0, 2375.0, 2625.0, 3500.0)))   // two off-set tones
        assertFalse(ShadowAudioReference.isLockNoteSet(11, listOf(1563.0, 2656.0)))                    // keypad
        assertEquals(18 to listOf(1625.0, 2031.0), ShadowAudioReference.parseDescribe("lock-melody candidate: MELODY 18 notes, 1625+2031 Hz, max SNR 35 dB"))
        // an old log row with such a tune is excluded from the references by the report
        val rows = listOf(ShadowRow(0, 0, Kind.SHADOW_START), ShadowRow(S, 1000, Kind.EXISTING_TRIGGER),
            ShadowRow(S, 1000, Kind.AUDIO_ANALYSED, endNanos = 30 * S),
            ShadowRow(10 * S, 10_000, Kind.LOCK_MELODY, confidence = 0.95, detail = "lock-melody candidate: MELODY 18 notes, 1625+2031+2375+2625+3219+3563+3813 Hz, max SNR 35 dB"),
            ShadowRow(31 * S, 31_000, Kind.SHADOW_STOP))
        val sum = ShadowReport.summarize(rows)
        assertTrue(sum.leads.isEmpty()); assertEquals(1, sum.excludedMelodies.size)
    }

    @Test fun annotationsAreMatchedOnlySinceThePreviousNoteAndPartialAudioIsFlagged() {
        val rows = listOf(
            ShadowRow(0, 0, Kind.SHADOW_START),
            ShadowRow(10 * S, 10_000, Kind.SHADOW_CROSSING, direction = "OUT"),
            ShadowRow(20 * S, 20_000, Kind.MANUAL_CROSSING, direction = "OUT"),
            ShadowRow(50 * S, 50_000, Kind.EXISTING_TRIGGER),
            ShadowRow(50 * S, 50_000, Kind.AUDIO_ANALYSED, endNanos = 56 * S),      // microphone off 6 s after the trigger
            ShadowRow(60 * S, 60_000, Kind.MANUAL_CROSSING, direction = "IN"),
            ShadowRow(70 * S, 70_000, Kind.SHADOW_STOP))
        val sum = ShadowReport.summarize(rows)
        val (out, inn) = sum.annotated
        assertEquals("OUT", out.shadowDir); assertNull(out.existing)
        assertTrue(inn.shadow.isEmpty()); assertNotNull(inn.existing)       // the OUT shadow crossing is not attributed to the IN note
        assertTrue(sum.markdown, sum.markdown.contains("PARTIAL audio"))
        assertTrue(sum.markdown.contains("existing 0, shadow 0, combined 0"))
        val lone = ShadowReport.summarize(rows + ShadowRow(65 * S, 65_000, Kind.SHADOW_CROSSING, direction = "OUT"))
        assertTrue(lone.markdown.contains("existing 0, shadow 1"))
    }
}
