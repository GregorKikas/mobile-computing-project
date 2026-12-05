package com.heardelock.shadow

import com.heardelock.audio.WavIO
import com.heardelock.events.DoorTriggerMapper
import com.heardelock.events.EventStateMachine
import com.heardelock.events.SmInput
import com.heardelock.events.SmOutput
import com.heardelock.sensors.AcousticReferenceDetector
import com.heardelock.sensors.AudioClock
import com.heardelock.sensors.AutoFeasibilityAnalyzer
import com.heardelock.sensors.BarometerDoorDetector
import com.heardelock.sensors.CrossingEvaluation
import com.heardelock.sensors.DoorSensorEventType
import com.heardelock.sensors.MagneticDoorDetector
import com.heardelock.sensors.MagneticFrameDetector
import com.heardelock.sensors.SensorTrace
import com.heardelock.sensors.ToneDetector
import com.heardelock.sensors.TraceKinds
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * OPT-IN replay of real exported sessions through the SHADOW-MODE code path, as the phone would run it:
 *  - production trigger = MagneticFrameDetector with the phone's settings (8.5 µT, +1.3 µT) → DoorTriggerMapper →
 *    the real EventStateMachine (no sound model, as on the phone today) → microphone windows;
 *  - ShadowMonitor fed with the same magnetometer/step samples and copies of the production events;
 *  - lock-melody references ONLY from the session audio inside those microphone windows (ShadowAudioReference with
 *    the session's own AudioRecord boottime clock pairs) — exactly what shadow mode can know on the phone;
 *  - "ordinary activity" periods = the analysis' negative activity (baseline, walking, standing/sitting minus
 *    out-of-protocol door windows), standing in for the user's button.
 * Also verifies that the production state-machine outputs are identical with and without the shadow monitor attached.
 *   HEARDELOCK_SHADOW_SESSIONS="<dir1>;<dir2>" gradlew testDebugUnitTest --tests '*ShadowReplayTest*'
 * Writes build/shadow_replay_<session>.md.
 */
class ShadowReplayTest {
    private val S = 1_000_000_000L

    @Test fun replayRealSessionsInShadowMode() {
        val env = System.getenv("HEARDELOCK_SHADOW_SESSIONS")
        assumeTrue("HEARDELOCK_SHADOW_SESSIONS not set", !env.isNullOrBlank())
        val production = MagneticFrameDetector.Params(dipThresholdUt = 8.5, directionThresholdUt = 1.3)
        val params = ShadowMonitor.PROVISIONAL
        for (path in env!!.split(';').filter { it.isNotBlank() }) {
            val dir = File(path); val name = dir.name.removePrefix("session_")
            val tr = SensorTrace.read(File(dir, "trace.csv")).also { t -> t.rows.removeAll { it.kind == TraceKinds.ACOUSTIC } }
            val wav = WavIO.read(File(dir, "audio.wav")); val pcm = wav.samples
            val f = FloatArray(pcm.size) { pcm[it] / 32768f }
            val tones = ToneDetector.detect(f)
            val res = AutoFeasibilityAnalyzer.analyze(tr, AcousticReferenceDetector.detect(f), tones, BarometerDoorDetector.Params(),
                MagneticDoorDetector.Params(), production, null, excludeStages = setOf("INTERIOR_DOORS"), alternatingDirections = true)
            val isNeg = AutoFeasibilityAnalyzer.negativePredicate(tr, res)
            val at = tr.of(TraceKinds.AUDIO_CLOCK)
            val clock = AudioClock.fit(at)!!
            fun sampleAt(t: Long) = ((t - clock.offsetNs) / clock.nsPerSample).toLong().coerceIn(0, pcm.size.toLong())

            val rows = ArrayList<ShadowRow>()
            val created = runCatching { java.time.OffsetDateTime.parse(tr.metadata["created"]).toInstant().toEpochMilli() }.getOrDefault(0L)
            val shadow = ShadowMonitor(params, { rows += it }, { ns -> created + (ns - tr.startNanos) / 1_000_000 })

            fun run(withShadow: Boolean): List<SmOutput> {
                val det = MagneticFrameDetector(production); val sm = EventStateMachine(); val outs = ArrayList<SmOutput>()
                var micStart: Long? = null; var nextTick = tr.startNanos
                fun apply(o: SmOutput, t: Long) {
                    outs += o
                    if (o.startMic != null) { micStart = t; if (withShadow) shadow.onMic(t, true, o.startMic!!) }
                    if (o.stopMic != null && micStart != null) {
                        val a = micStart!!; micStart = null
                        if (withShadow) { shadow.onMic(t, false, o.stopMic!!); analyse(shadow, pcm, at, sampleAt(a), sampleAt(t)) }
                    }
                }
                if (withShadow) shadow.start(tr.startNanos, "MagneticFrameDetector 8.5 µT / +1.3 µT (replay)")
                for (r in tr.rows.sortedBy { it.tNanos }) {
                    while (nextTick <= r.tNanos) { apply(sm.handle(SmInput.Tick(nextTick / 1_000_000)), nextTick); nextTick += S / 2 }
                    when (r.kind) {
                        TraceKinds.MAGNETIC -> {
                            if (withShadow) {
                                val neg = isNeg(r.tNanos)
                                if (neg != shadow.ordinary) shadow.setOrdinary(r.tNanos, neg)
                            }
                            val v = floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())
                            for (e in det.onSample(r.tNanos, v)) {
                                val input = DoorTriggerMapper.toInput(e) ?: continue
                                if (withShadow) when (e.type) {
                                    DoorSensorEventType.POSSIBLE_DOOR_OPENING -> shadow.onExistingTrigger(e.tNanos, e.detail)
                                    DoorSensorEventType.DOOR_OPENING_CONFIRMED -> shadow.onExistingConfirmed(e.tNanos, e.direction, e.detail)
                                    else -> Unit
                                }
                                apply(sm.handle(input), e.tNanos)
                            }
                            if (withShadow) shadow.onMagnetic(r.tNanos, v)
                        }
                        TraceKinds.STEP -> if (withShadow) shadow.onStep(r.tNanos)
                    }
                }
                micStart?.let { a -> if (withShadow) { shadow.onMic(tr.endNanos, false, "end of recording"); analyse(shadow, pcm, at, sampleAt(a), sampleAt(tr.endNanos)) } }
                if (withShadow) shadow.stop(tr.endNanos, "end of replay")
                return outs
            }
            val with = run(true); val without = run(false)
            assertEquals("production outputs must not depend on shadow mode", without, with)

            val sum = ShadowReport.summarize(rows)
            // Offline truth check (possible here only because the experiment recorded audio continuously)
            val truth = CrossingEvaluation.truth(res)
            val shadowTrig = rows.filter { it.kind == ShadowRow.Kind.SHADOW_CROSSING }.map { CrossingEvaluation.Trigger(it.tNanos, it.tNanos, it.direction, "F") }
            val eTrig = CrossingEvaluation.frameTriggers(tr, production)
            val sc = listOf(CrossingEvaluation.score("E existing (8.5 µT)", eTrig, truth, isNeg, res.negativeHours),
                CrossingEvaluation.score("F shadow (provisional)", shadowTrig, truth, isNeg, res.negativeHours),
                CrossingEvaluation.score("E ∪ F", eTrig + shadowTrig, truth, isNeg, res.negativeHours))
            val md = buildString {
                appendLine("# Shadow replay — session $name")
                appendLine("Production outputs identical with and without shadow: yes (${with.size} state-machine outputs compared).")
                appendLine("Microphone windows (production trigger, no sound model): ${rows.count { it.kind == ShadowRow.Kind.MIC_ON }}; " +
                    "captured-audio lock melodies: ${rows.count { it.kind == ShadowRow.Kind.LOCK_MELODY }}.")
                appendLine()
                appendLine("## Offline truth check (full continuous experiment audio; not available in shadow mode on the phone)")
                sc.forEach { appendLine("- ${it.label}: ${it.short()}") }
                appendLine("| Cycle | Expected | Lock (s) | " + sc.joinToString(" | ") { it.label.substringBefore(' ') } + " |")
                appendLine("|---|---|---|---|---|---|")
                truth.forEachIndexed { i, t -> appendLine("| ${t.cycle} | ${t.expected} | %.1f | ".format((t.lockNanos - tr.startNanos) / 1e9) +
                    sc.joinToString(" | ") { x -> x.cycles[i].let { c -> if (!c.detected) "missed" else "%.1f s, %s".format(c.micLeadS, c.direction ?: "–") } } + " |") }
                appendLine()
                appendLine("## All tone groups of kind MELODY in the full session audio (lock-reference rule check)")
                appendLine("| t (s) | Conf | Notes | Frequencies (Hz) | Truth lock melody (±1 s) | Lock-reference rule |")
                appendLine("|---|---|---|---|---|---|")
                tones.filter { it.kind == ToneDetector.Kind.MELODY }.forEach { g ->
                    val t = clock.toBootNanos(g.startSample)
                    appendLine("| %.1f | %.2f | ${g.notes.size} | ${g.distinctFreqs.joinToString("+") { "%.0f".format(it) }} | ${if (truth.any { kotlin.math.abs(it.lockNanos - t) <= S }) "yes" else "–"} | ${if (ShadowAudioReference.isLockMelody(g)) "accepted" else "rejected"} |"
                        .format((t - tr.startNanos) / 1e9, g.confidence))
                }
                appendLine()
                appendLine("## What the phone's shadow report would say")
                append(sum.markdown)
            }
            File("build/shadow_replay_$name.md").writeText(md)
            println(md)
        }
    }

    private fun analyse(shadow: ShadowMonitor, pcm: ShortArray, at: List<com.heardelock.sensors.TraceRow>, s0: Long, s1: Long) {
        if (s1 - s0 < 16_000) return
        val n = (s1 - s0).toInt()
        val slice = ShortArray(n) { pcm[(s0 + it).toInt()] }
        // AudioRecord clock pairs of this window, re-based to the window's first sample (as the phone's buffer is)
        val pairs = at.filter { it.a >= s0 && it.a < s1 }.map { Triple(it.a.toLong() - s0, it.b.toLong(), it.c == 1.0) }
        ShadowAudioReference.analyse(slice, n, pairs)?.let { shadow.onAudioAnalysed(it) }
    }
}
