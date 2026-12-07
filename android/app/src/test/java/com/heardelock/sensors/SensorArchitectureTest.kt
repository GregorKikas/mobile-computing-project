package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Guards the sensor architecture (static checks of the manifest and main sources, 2026-12-07):
 *  - the production door sensor is the magnetometer only (combined magnetic doorway-crossing detector with the user's
 *    dip thresholds and the frozen level-change thresholds); no barometer or accelerometer is sampled anywhere;
 *  - the step detector is OPTIONAL CONTEXT only: monitoring registers it next to the magnetometer, but its listener only
 *    records the step time, and no part of the production chain (detector → trigger mapper → state machine → audio /
 *    E0 / lock-event rule) references step context;
 *  - Wi-Fi context is still wired into the state machine.
 */
class SensorArchitectureTest {
    private val main = File("src/main")
    private fun src(path: String) = File(main, "java/com/heardelock/$path").readText()
    private val allSources by lazy { main.walkTopDown().filter { it.isFile && it.extension == "kt" }.associate { it.path to it.readText() } }

    @Test fun noBarometerOrAccelerometerIsSampledAndTheStepDetectorIsOptional() {
        val forbidden = listOf("TYPE_PRESSURE", "TYPE_STEP_COUNTER", "TYPE_ACCELEROMETER")
        for ((path, code) in allSources) for (f in forbidden) assertFalse("$f in $path", code.contains(f))
        // the step detector is requested in exactly one place (SensorHub)
        assertEquals(listOf("SensorHub.kt"), allSources.filterValues { it.contains("TYPE_STEP_DETECTOR") }.keys.map { File(it).name })
        val manifest = File(main, "AndroidManifest.xml").readText()
        assertFalse(manifest.contains("sensor.barometer"))
        assertTrue("step detector optional", manifest.contains("sensor.stepdetector\" android:required=\"false\""))
        assertTrue(manifest.contains("android.permission.RECORD_AUDIO"))
        assertTrue("Wi-Fi SSID still needs location", manifest.contains("ACCESS_FINE_LOCATION"))
    }

    @Test fun monitoringRegistersTheMagnetometerPlusOptionalStepContextAndRunsTheCombinedDetector() {
        val engine = src("service/MonitoringEngine.kt")
        assertEquals(listOf("h.magnetic", "h.step"), Regex("""\.register\((\w+\.\w+)""").findAll(engine).map { it.groupValues[1] }.toList())
        assertTrue(engine.contains("SensorStrategy.MAGNETIC_FRAME -> CombinedCrossingDetector(settings.frame)"))
        assertTrue("Wi-Fi context feeds the state machine", engine.contains("SmInput.HomeWifiChanged"))
        assertEquals(2, Regex("""sm\.getDefaultSensor\(""").findAll(src("sensors/SensorHub.kt")).count())
    }

    @Test fun stepContextNeverReachesTheProductionChain() {
        val engine = src("service/MonitoringEngine.kt")
        // the step listener only records the step time (and copies it to the shadow log)
        val block = engine.substring(engine.indexOf("h.register(h.step"), engine.indexOf("}.getOrDefault(false)"))
        for (f in listOf("handle(", "post", "detector", "onDetectorEvents", "startMic", "stopMic", "recorder", "audio", "lockDetector", "sm."))
            assertFalse("step listener must not touch '$f': $block", block.contains(f))
        // step context is used only for the status display and the event-context JSON
        val uses = engine.lines().filter { it.contains("stepContext") && !it.trimStart().startsWith("//") && !it.trimStart().startsWith("*") }
        for (u in uses) assertTrue("unexpected step-context use: $u", listOf("StepContext()", "stepContext.reset()", "stepContext.available",
            "stepContext.onStep", "stepContext.walking(").any { u.contains(it) })
        assertFalse("walking never feeds the state machine", Regex("""SmInput\.\w+\([^)]*walking""").containsMatchIn(engine))
        // nothing in the production chain mentions step context or walking
        for (f in listOf("sensors/CombinedCrossingDetector.kt", "sensors/MagneticFrameDetector.kt", "events/EventStateMachine.kt", "events/DoorTriggerMapper.kt",
                         "audio/AudioEventProcessor.kt", "audio/LockEventDetector.kt", "ml/SoundClassifier.kt", "service/MonitoringService.kt")) {
            val code = src(f)
            for (w in listOf("StepContext", "stepContext", ".walking", "walking =", "TYPE_STEP", "onStep", "ACTIVITY_RECOGNITION")) assertFalse("$w in $f", code.contains(w))
        }
    }

    @Test fun levelChangeThresholdsAreTheFrozenProductionValues() {
        val f = CombinedCrossingDetector.FROZEN_STEP_PARAMS
        assertEquals(listOf(3.0, 3.0, 11.0, 0.5), listOf(f.dipMinUt, f.stepMinUt, f.reboundMinUt, f.directionMarginUt))
        assertEquals(f, AutoFeasibilityAnalyzer.LEVEL_CHANGE)
        // the calibration Apply path writes only the dip-detector keys
        val apply = src("sensors/FeasibilityExperiment.kt").let { it.substring(it.indexOf("fun applyRecommendation"), it.indexOf("fun importZip")) }
        assertTrue(apply.contains("setFrameThresholds"))
        assertFalse(apply.contains("setShadow")); assertFalse(apply.contains("FROZEN_STEP_PARAMS"))
    }
}
