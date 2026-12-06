package com.heardelock.sensors

import com.heardelock.shadow.ShadowMonitor
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * OPT-IN replay of raw magnetometer recordings made with the Sensor Logger app (Magnetometer.csv: time [epoch ns],
 * seconds_elapsed, z, y, x in µT, calibrated) through the app's own detectors:
 *  - E = MagneticFrameDetector with the phone's production settings (dip 8.5 µT, direction +1.29 µT ± 1.0);
 *  - F = MagneticStepCrossingDetector with the shadow-mode provisional settings (3 / 3 / 11 / 0.5 µT);
 *  - C = CombinedCrossingDetector, the PRODUCTION detector (E ∪ F as wired in MonitoringEngine).
 * The app receives the magnetometer at 20 Hz (50 ms, measured in the feasibility traces), so the 100 Hz recording is
 * replayed decimated to 20 Hz (every 5th sample) and, for comparison, at the full rate.
 *   HEARDELOCK_SENSORLOGGER="<dir1>;<dir2>" gradlew testDebugUnitTest --tests '*SensorLoggerReplayTest*'
 * Writes build/sensorlogger_<dir>_<rate>.csv (one row per detector event / candidate / discarded dip).
 */
class SensorLoggerReplayTest {
    private val production = MagneticFrameDetector.Params(dipThresholdUt = 8.5, directionThresholdUt = 1.288)

    @Test fun replaySensorLoggerRecordings() {
        val env = System.getenv("HEARDELOCK_SENSORLOGGER")
        assumeTrue("HEARDELOCK_SENSORLOGGER not set", !env.isNullOrBlank())
        for (path in env!!.split(';').filter { it.isNotBlank() }) {
            val dir = File(path)
            val lines = File(dir, "Magnetometer.csv").readLines()
            val h = lines.first().split(',')
            val iT = h.indexOf("seconds_elapsed"); val ix = h.indexOf("x"); val iy = h.indexOf("y"); val iz = h.indexOf("z")
            val samples = lines.drop(1).filter { it.isNotBlank() }.map { l ->
                val p = l.split(',')
                (p[iT].toDouble() * 1e9).toLong() to floatArrayOf(p[ix].toFloat(), p[iy].toFloat(), p[iz].toFloat())
            }
            for ((rate, step) in listOf("20hz" to 5, "100hz" to 1)) {
                val e = MagneticFrameDetector(production)
                val f = MagneticStepCrossingDetector(ShadowMonitor.PROVISIONAL)
                val c = CombinedCrossingDetector(production)
                val out = StringBuilder("t_s,detector,kind,direction,dip_ut,dip_s,step_ut,last_ut,rebound_ut,detail\n")
                samples.filterIndexed { i, _ -> i % step == 0 }.forEach { (t, v) ->
                    for (ev in e.onSample(t, v))
                        out.append("%.2f,E,%s,%s,,,,,,\"%s\"\n".format(t / 1e9, ev.type.name, ev.direction ?: "", ev.detail.replace("\"", "'")))
                    f.onSample(t, v)
                    for (ev in c.onSample(t, v))
                        out.append("%.2f,C,%s,%s,,,,,,\"%s\"\n".format(t / 1e9, ev.type.name, ev.direction ?: "", ev.detail.replace("\"", "'")))
                }
                f.candidates.forEach { c ->
                    val d = MagneticStepCrossingDetector.decide(c, ShadowMonitor.PROVISIONAL)
                    out.append("%.2f,F,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,\"%s\"\n".format(c.decisionNanos / 1e9,
                        if (d.crossing) "CROSSING" else "REJECTED", d.direction ?: "", c.depthUt, c.dipSec, c.stepUt, c.lastUt, c.reboundUt, d.reason))
                }
                f.discarded.forEach { d -> out.append("%.2f,F,DISCARDED,,%.2f,%.2f,,,,\"%s\"\n".format(d.tNanos / 1e9, d.depthUt, d.dipSec, d.reason)) }
                File("build/sensorlogger_${dir.name}_$rate.csv").writeText(out.toString())
            }
        }
    }
}
