package com.heardelock.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

/** Android-silencing and digital-silence detection for Collect captures (diagnosed 2026-12-06). */
class CaptureIntegrityTest {
    private val sr = AudioConfig.SAMPLE_RATE

    /** Quiet but real room noise, like this phone's UNPROCESSED microphone (|x| mostly < 40): never exact zeros for long. */
    private fun noise(n: Int, seed: Int = 1): ShortArray {
        val r = Random(seed)
        return ShortArray(n) { var v = 0; while (v == 0) v = r.nextInt(-40, 41); v.toShort() }
    }

    /** Same layout as the recording saved at 22:29:43: start-up zeros, audio, Android silencing 3.10–11.82 s, audio. */
    private fun observedPattern(): ShortArray {
        val x = noise((13.1 * sr).toInt())
        for (i in 0 until 830) x[i] = 0                                       // microphone start-up (~52 ms), normal
        for (i in (3.10 * sr).toInt() until (11.82 * sr).toInt()) x[i] = 0   // silenced by Android
        return x
    }

    @Test fun continuousRoomNoiseWithStartupZerosIsOk() {
        val x = noise(5 * sr).also { for (i in 0 until 830) it[i] = 0 }
        val ig = CaptureIntegrity.of(x, emptyList())
        assertTrue(ig.summary(), ig.ok)
        assertEquals(5.0, ig.durationS, 1e-9)
    }

    @Test fun observedGapPatternIsDetectedFromTheSamplesAlone() {
        val ig = CaptureIntegrity.of(observedPattern(), emptyList())     // even if no silencing callback arrived
        assertFalse(ig.ok)
        assertEquals(1, ig.zeroRunsS.size)
        assertEquals(3.10, ig.zeroRunsS[0].first, 1e-3); assertEquals(11.82, ig.zeroRunsS[0].second, 1e-3)
        assertTrue(ig.summary(), ig.summary().contains("8.7 s of exact digital silence"))
    }

    @Test fun androidSilencingReportsAreConvertedToSecondsAndBlockSaving() {
        val t = SilenceTracker()
        assertTrue(t.onChange(true, (3.16 * sr).toLong()))
        assertFalse("repeated report is not a change", t.onChange(true, (4 * sr).toLong()))
        assertTrue(t.isSilenced)
        assertTrue(t.onChange(false, (11.86 * sr).toLong()))
        val ig = CaptureIntegrity.of(observedPattern(), t.intervals((13.1 * sr).toLong()))
        assertTrue(ig.androidSilenced)
        assertEquals(8.70, ig.silencedTotalS, 1e-3)
        assertTrue(ig.summary(), ig.summary().startsWith("Android SILENCED the microphone for 8.7 s"))
        assertFalse(ig.ok)
    }

    @Test fun silencingStillOpenAtStopIsClosedAtTheLastFrame() {
        val t = SilenceTracker()
        t.onChange(true, 3 * sr.toLong())
        assertEquals(listOf(3L * sr to 180L * sr), t.intervals(180L * sr))
        assertTrue(t.everSilenced)
    }

    @Test fun zeroRunRulesShortRunsAndLeadingAllowance() {
        val x = noise(3 * sr)
        for (i in 8000 until 8000 + DigitalSilence.MIN_RUN_SAMPLES - 1) x[i] = 0           // 99.9 ms: not a gap
        assertTrue(DigitalSilence.zeroRuns(x).isEmpty())
        for (i in 0 until 3000) x[i] = 0                                                       // 0.19 s leading: allowed
        assertTrue(DigitalSilence.zeroRuns(x).isEmpty())
        for (i in 0 until DigitalSilence.LEADING_ALLOWANCE_SAMPLES) x[i] = 0                   // 0.25 s leading: a gap
        assertEquals(listOf(0 to DigitalSilence.LEADING_ALLOWANCE_SAMPLES), DigitalSilence.zeroRuns(x))
        for (i in x.size - 2000 until x.size) x[i] = 0                                         // trailing 125 ms: a gap
        assertEquals(2, DigitalSilence.zeroRuns(x).size)
    }
}
