package com.heardelock.ui

import com.heardelock.sensors.AutoFeasibilityAnalyzer
import com.heardelock.sensors.DoorSensorEvent
import com.heardelock.sensors.MagneticFrameDetector
import com.heardelock.sensors.MagneticStepCrossingDetector
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/** Visible wording: "magnetic doorway crossing", never a claim that the door frame causes the disturbance. */
class WordingTest {
    private val doorFrame = Regex("""door[- ]frame""", RegexOption.IGNORE_CASE)

    @Test fun savedOlderTextsAreReworded() {
        assertEquals("dip detector: |B| dip 9.0 µT below 36.0 µT (possible magnetic doorway crossing)",
            Wording.legacy("dip detector: |B| dip 9.0 µT below 36.0 µT (door frame?)"))
        assertEquals("magnetic doorway crossing OUT (dip 9.0 µT, 0.80 s; step +5.0 µT)", Wording.legacy("door-frame crossing OUT (dip 9.0 µT, 0.80 s; step +5.0 µT)"))
        assertEquals("MAGNETOMETER (MAGNETIC DOORWAY CROSSING) (auto experiment session_x)", Wording.legacy("MAGNETOMETER (DOOR-FRAME CROSSING) (auto experiment session_x)"))
        assertEquals("level-change detector: magnetic doorway crossing: dip 5", Wording.legacy("level-change detector: step-crossing: dip 5"))
        assertEquals("Lock sound detected", Wording.legacy("Lock sound detected"))
    }

    @Test fun detectorEventTextsSayMagneticDoorwayCrossing() {
        val ev = ArrayList<DoorSensorEvent>()
        val e = MagneticFrameDetector(); val f = MagneticStepCrossingDetector(MagneticStepCrossingDetector.Params(reboundMinUt = 11.0))
        var t = 0.0
        while (t < 20) {
            var m = 36.0
            if (t in 10.0..10.8) m -= 15 * (1 - abs(t - 10.4) / 0.4)
            if (t > 10.8) m += 6.0
            val v = floatArrayOf(m.toFloat(), 0f, 0f); val ns = (t * 1e9).toLong()
            ev += e.onSample(ns, v); ev += f.onSample(ns, v); t += 0.05
        }
        assertTrue(ev.size >= 3)
        for (x in ev) { assertFalse(x.detail, doorFrame.containsMatchIn(x.detail)); assertTrue(x.detail, x.detail.contains("magnetic doorway crossing")) }
    }

    @Test fun noVisibleStringClaimsADoorFrame() {
        val main = File("src/main/java")
        for (file in main.walkTopDown().filter { it.isFile && it.extension == "kt" && it.name != "Wording.kt" })
            file.readLines().forEachIndexed { i, line ->
                val code = line.trimStart()
                if (code.startsWith("*") || code.startsWith("//") || code.startsWith("/*")) return@forEachIndexed
                Regex("\"[^\"]*\"").findAll(line).forEach { lit -> assertFalse("${file.name}:${i + 1} ${lit.value}", doorFrame.containsMatchIn(lit.value)) }
            }
    }

    @Test fun olderSavedReportsAreRecognisedAsHistorical() {
        assertTrue(AutoFeasibilityAnalyzer.isHistoricalReport("# Automatic door-sensor feasibility report (v3)\n| A Barometer only | ..."))
        assertFalse(AutoFeasibilityAnalyzer.isHistoricalReport(AutoFeasibilityAnalyzer.REPORT_TITLE + "\nDevice ..."))
    }
}
