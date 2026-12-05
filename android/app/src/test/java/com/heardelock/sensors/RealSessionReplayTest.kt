package com.heardelock.sensors

import com.heardelock.audio.WavIO
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * OPT-IN replay of a real exported feasibility session with the exact app analysis code. Skipped unless
 * HEARDELOCK_SESSION points to an extracted session folder (trace.csv [+ audio.wav]); personal data never
 * lives in the repository. Writes report_offline.md next to build/ for inspection.
 *   HEARDELOCK_SESSION=... [HEARDELOCK_EXCLUDE=INTERIOR_DOORS] [HEARDELOCK_ALTERNATING=1] gradlew testDebugUnitTest --tests '*RealSessionReplayTest*'
 */
class RealSessionReplayTest {
    @Test fun replayRealSession() {
        val path = System.getenv("HEARDELOCK_SESSION")
        assumeTrue("HEARDELOCK_SESSION not set", !path.isNullOrBlank())
        val dir = File(path!!)
        val tr = SensorTrace.read(File(dir, "trace.csv")).also { t -> t.rows.removeAll { it.kind == TraceKinds.ACOUSTIC } }
        val audio = File(dir, "audio.wav")
        val f = if (audio.exists()) WavIO.read(audio).let { w -> FloatArray(w.samples.size) { w.samples[it] / 32768f } } else FloatArray(0)
        val t0 = System.currentTimeMillis()
        val res = AutoFeasibilityAnalyzer.analyze(tr, AcousticReferenceDetector.detect(f), ToneDetector.detect(f),
            BarometerDoorDetector.Params(), MagneticDoorDetector.Params(), MagneticFrameDetector.Params(), null,
            excludeStages = System.getenv("HEARDELOCK_EXCLUDE")?.split(',')?.filter { it.isNotBlank() }?.toSet() ?: emptySet(),
            alternatingDirections = System.getenv("HEARDELOCK_ALTERNATING")?.let { it == "1" })
        val out = File("build/report_offline.md"); out.writeText(res.markdown)
        println("Analysis took ${System.currentTimeMillis() - t0} ms; recommendation ${res.recommendation}; report: ${out.absolutePath}")
    }
}
