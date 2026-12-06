package com.heardelock.service

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Guards the screen-off microphone architecture (static checks of the manifest and sources):
 *  - every microphone capture runs inside a microphone-type foreground service that starts only from a visible tap;
 *  - nothing re-arms monitoring from the background (no boot receiver, no sticky restart);
 *  - armed monitoring does not record continuously: AudioRecord starts only in MonitoringEngine.startMic, which only
 *    EventStateMachine's startMic output (a qualifying door event or manual arrival) triggers.
 */
class MicrophoneArchitectureTest {
    private val main = File("src/main")
    private fun src(path: String) = File(main, "java/com/heardelock/$path").readText()
    private val manifest by lazy { File(main, "AndroidManifest.xml").readText() }

    private fun serviceDecl(name: String): String {
        val i = manifest.indexOf("android:name=\".service.$name\"")
        assertTrue("$name declared in the manifest", i >= 0)
        return manifest.substring(manifest.lastIndexOf("<service", i), manifest.indexOf("/>", i))
    }

    @Test fun microphoneServicesHaveTheMicrophoneForegroundType() {
        assertTrue(manifest.contains("android.permission.FOREGROUND_SERVICE_MICROPHONE"))
        for (s in listOf("MonitoringService", "CollectRecordingService", "ExperimentService")) {
            val d = serviceDecl(s)
            assertTrue("$s: $d", Regex("foregroundServiceType=\"[^\"]*microphone").containsMatchIn(d))
            assertTrue("$s not exported", d.contains("android:exported=\"false\""))
        }
    }

    @Test fun nothingStartsMonitoringFromTheBackground() {
        assertFalse("no boot receiver", manifest.contains("BOOT_COMPLETED"))
        for (s in listOf("MonitoringService", "CollectRecordingService", "ExperimentService")) {
            val code = src("service/$s.kt")
            assertFalse("$s must not be sticky (a background restart cannot get microphone access)", code.contains("START_STICKY"))
            assertTrue("$s declares the microphone type in startForeground", code.contains("FOREGROUND_SERVICE_TYPE_MICROPHONE"))
        }
    }

    @Test fun collectRecordsOnlyInsideItsForegroundService() {
        val screen = src("ui/DataCollectionScreen.kt")
        assertFalse("the screen no longer captures audio itself", screen.contains("ClipRecorder.record"))
        assertTrue("Record starts the service before the countdown", screen.contains("CollectRecordingService.start(ctx)"))
        val callers = main.walkTopDown().filter { it.extension == "kt" && it.readText().contains("ClipRecorder.record(") }.map { it.name }.toSet()
        assertEquals("only the app's Collect controller wiring calls ClipRecorder.record", setOf("HearDeLockApp.kt"), callers)
        assertTrue(src("service/CollectRecordingService.kt").contains("collect.run()"))
    }

    @Test fun armedMonitoringStartsTheMicrophoneOnlyFromAStateMachineTrigger() {
        val engine = src("service/MonitoringEngine.kt")
        assertEquals("exactly one AudioRecord start in MonitoringEngine", 1, Regex("recorder\\.start\\(\\)").findAll(engine).count())
        val startMic = engine.substringAfter("private fun startMic(")
        assertTrue("…and it is inside startMic", startMic.substringBefore("private fun stopMic(").contains("recorder.start()"))
        assertEquals("startMic is called only from the state machine output", 1, Regex("(?<!fun )\\bstartMic\\(").findAll(engine).count())
        assertTrue(engine.contains("out.startMic?.let { startMic(it) }"))
        val service = src("service/MonitoringService.kt")
        assertFalse("the monitoring service never opens the microphone itself", service.contains("AudioRecord(") || service.contains("AudioRecorder("))
        assertTrue("persistent notification keeps a Stop Monitoring action", service.contains("\"Stop monitoring\""))
        assertTrue("sensors keep running with the screen off", service.contains("PARTIAL_WAKE_LOCK"))
    }
}
