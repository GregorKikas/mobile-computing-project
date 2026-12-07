package com.heardelock.shadow

import com.heardelock.sensors.MagneticStepCrossingDetector
import kotlin.math.abs
import kotlin.math.min

/**
 * One row of the shadow log. Times are CLOCK_BOOTTIME nanoseconds (SensorEvent.timestamp clock) plus wall-clock ms.
 * [kind] keeps the four things the shadow test must not mix up apart:
 *  EXISTING_TRIGGER  — the PRODUCTION detector fired (this is what really started the microphone)
 *  SHADOW_CROSSING   — the experimental detector would have fired (it did NOT start anything)
 *  COMBINED_TRIGGER  — hypothetical "E ∪ F" microphone activation (source E or F; F = an extra activation)
 *  LOCK_MELODY       — an acoustic reference found in audio that the production microphone actually captured
 * Rows of crossings/triggers without captured audio stay without an acoustic reference; no melody time is ever estimated.
 */
data class ShadowRow(
    val tNanos: Long,
    val wallMs: Long,
    val kind: Kind,
    val direction: String? = null,
    val dipUt: Double? = null,
    val dipSec: Double? = null,
    val stepUt: Double? = null,
    val lastUt: Double? = null,
    val reboundUt: Double? = null,
    val confidence: Double? = null,
    val existingFired: Boolean? = null,
    val combined: String? = null,
    val activity: String? = null,
    val endNanos: Long? = null,
    val detail: String = "",
) {
    enum class Kind {
        SHADOW_START, SHADOW_STOP, EXISTING_TRIGGER, EXISTING_CONFIRMED, MIC_ON, MIC_OFF,
        SHADOW_CROSSING, SHADOW_REJECTED, COMBINED_TRIGGER, AUDIO_ANALYSED, LOCK_MELODY,
        ORDINARY_START, ORDINARY_END, MANUAL_CROSSING,
        /** A tone group in captured audio that is NOT accepted as a lock melody (diagnostic only, never a reference). */
        TONE_GROUP,
    }

    fun toCsv(): String = listOf(
        tNanos.toString(), wallMs.toString(), kind.name, direction ?: "", n(dipUt), n(dipSec), n(stepUt), n(lastUt), n(reboundUt), n(confidence),
        existingFired?.toString() ?: "", q(combined ?: ""), q(activity ?: ""), endNanos?.toString() ?: "", q(detail),
    ).joinToString(",")

    companion object {
        const val HEADER = "t_ns,wall_ms,kind,direction,dip_ut,dip_s,step_ut,last_ut,rebound_ut,confidence,existing_fired,combined,activity,end_ns,detail"
        private fun n(x: Double?) = x?.let { "%.3f".format(java.util.Locale.US, it) } ?: ""
        private fun q(s: String) = if (s.any { it == ',' || it == '"' || it == '\n' }) "\"" + s.replace("\"", "\"\"").replace('\n', ' ') + "\"" else s

        fun parseCsv(text: String): List<ShadowRow> = text.lineSequence().filter { it.isNotBlank() && !it.startsWith("t_ns") }.mapNotNull { line ->
            val f = split(line)
            if (f.size < 15) return@mapNotNull null
            runCatching {
                ShadowRow(f[0].toLong(), f[1].toLong(), Kind.valueOf(f[2]), f[3].ifEmpty { null }, f[4].toDoubleOrNull(), f[5].toDoubleOrNull(),
                    f[6].toDoubleOrNull(), f[7].toDoubleOrNull(), f[8].toDoubleOrNull(), f[9].toDoubleOrNull(), f[10].ifEmpty { null }?.toBoolean(),
                    f[11].ifEmpty { null }, f[12].ifEmpty { null }, f[13].toLongOrNull(), f[14])
            }.getOrNull()
        }.toList()

        private fun split(line: String): List<String> {
            val out = ArrayList<String>(); val sb = StringBuilder(); var inQ = false; var i = 0
            while (i < line.length) {
                val c = line[i]
                when {
                    inQ && c == '"' && i + 1 < line.length && line[i + 1] == '"' -> { sb.append('"'); i++ }
                    c == '"' -> inQ = !inQ
                    c == ',' && !inQ -> { out += sb.toString(); sb.clear() }
                    else -> sb.append(c)
                }
                i++
            }
            out += sb.toString()
            return out
        }
    }
}

/**
 * SHADOW-MODE runner for the experimental step-crossing detector (pure Kotlin, no Android types).
 * It receives copies of what the production engine sees and only ever writes log rows to [sink]: it has no access to
 * the microphone, the event state machine or the settings. All public methods are synchronized because the engine
 * calls them from the sensor, engine and audio-analysis threads.
 */
class ShadowMonitor(
    val params: MagneticStepCrossingDetector.Params,
    private val sink: (ShadowRow) -> Unit,
    private val wallOf: (Long) -> Long = { it / 1_000_000 },
) {
    companion object {
        /** Provisional shadow thresholds (dip gate 3 µT, persistent step ≥ 3 µT, rebound ≥ 11 µT, direction margin 0.5 µT). */
        val PROVISIONAL = MagneticStepCrossingDetector.Params(dipMinUt = 3.0, stepMinUt = 3.0, reboundMinUt = 11.0, directionMarginUt = 0.5)
        const val MERGE_NS = 15_000_000_000L          // one microphone activation keeps listening ≥ 15 s
        const val EXISTING_LOOKBACK_NS = 3_000_000_000L

        /** Margin score, NOT a probability: 0.5 = exactly at the thresholds, 1.0 = twice the thresholds (capped). */
        fun confidence(c: MagneticStepCrossingDetector.Candidate, p: MagneticStepCrossingDetector.Params): Double =
            (0.5 * min(c.reboundUt / p.reboundMinUt, abs(c.stepUt) / p.stepMinUt)).coerceIn(0.0, 1.0)
    }

    private val det = MagneticStepCrossingDetector(params)
    private var seen = 0
    private var seenDiscards = 0
    private val existingOnsets = ArrayDeque<Long>()
    private val steps = ArrayDeque<Long>()
    /** The optional step detector is registered (walking context for the log only). */
    @Volatile var stepContext = false
    private var lastCombined: Long? = null
    var ordinary = false
        private set

    data class Counts(val candidates: Int = 0, val out: Int = 0, val inward: Int = 0, val uncertain: Int = 0, val extra: Int = 0, val existing: Int = 0,
                      val melodies: Int = 0, val lastEvent: String? = null)
    var counts = Counts()
        private set

    private fun emit(r: ShadowRow) = sink(r)

    @Synchronized fun start(t: Long, production: String) = emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.SHADOW_START,
        detail = "shadow thresholds: dip ≥ %.1f µT, persistent step ≥ %.1f µT (direction margin %.1f), rebound ≥ %.1f µT; production trigger: %s; shadow never starts the microphone"
            .format(params.dipMinUt, params.stepMinUt, params.directionMarginUt, params.reboundMinUt, production)))

    @Synchronized fun stop(t: Long, reason: String) {
        if (ordinary) { ordinary = false; emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.ORDINARY_END, detail = "closed by shadow stop")) }
        emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.SHADOW_STOP, detail = reason))
    }

    /** Step-detector event: CONTEXT ONLY (the "activity" column); never affects a shadow or production decision. */
    @Synchronized fun onStep(t: Long) { stepContext = true; steps.addLast(t); while (steps.size > 50) steps.removeFirst() }

    @Synchronized fun onMagnetic(t: Long, values: FloatArray) {
        det.onSample(t, values)             // detector events are deliberately ignored: nothing is triggered
        while (seen < det.candidates.size) handleCandidate(det.candidates[seen++])
        while (seenDiscards < det.discarded.size) handleDiscard(det.discarded[seenDiscards++])
    }

    /** A dip the detector discarded before any decision (too short / too long): logged as rejected so missed crossings can be explained. */
    private fun handleDiscard(d: MagneticStepCrossingDetector.Discard) {
        emit(ShadowRow(d.tNanos, wallOf(d.tNanos), ShadowRow.Kind.SHADOW_REJECTED, dipUt = d.depthUt, dipSec = d.dipSec,
            existingFired = existingOnsets.any { it in (d.dipStartNanos - EXISTING_LOOKBACK_NS)..d.tNanos }, activity = activity(d.tNanos),
            detail = "discarded before decision: ${d.reason}"))
        counts = counts.copy(candidates = counts.candidates + 1)
    }

    /** Context for the log: walking from the optional step detector (if available) + the user's ordinary-activity mark. */
    private fun activity(t: Long): String {
        val walk = if (!stepContext) "no step context" else steps.count { it in (t - 10_000_000_000L)..t }.let { n ->
            if (n > 0) "walking ($n steps in 10 s)" else "stationary (no steps in 10 s)" }
        return walk + if (ordinary) "; ordinary-activity period" else ""
    }


    private fun handleCandidate(c: MagneticStepCrossingDetector.Candidate) {
        val t = c.decisionNanos
        val d = MagneticStepCrossingDetector.decide(c, params)
        val existing = existingOnsets.any { it in (c.dipStartNanos - EXISTING_LOOKBACK_NS)..t }
        var combined: String? = null
        if (d.crossing) {
            val lc = lastCombined
            combined = if (lc != null && t - lc <= MERGE_NS) {
                if (existing) "existing detector already started the microphone" else "within an earlier combined activation"
            } else {
                lastCombined = t
                emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.COMBINED_TRIGGER, direction = d.direction, existingFired = false,
                    combined = "F", detail = "HYPOTHETICAL extra microphone activation (shadow detector only; nothing was started)"))
                "EXTRA activation (existing detector did not fire)"
            }
        }
        emit(ShadowRow(t, wallOf(t), if (d.crossing) ShadowRow.Kind.SHADOW_CROSSING else ShadowRow.Kind.SHADOW_REJECTED,
            direction = if (d.crossing) d.direction else null, dipUt = c.depthUt, dipSec = c.dipSec, stepUt = c.stepUt, lastUt = c.lastUt,
            reboundUt = c.reboundUt, confidence = confidence(c, params), existingFired = existing, combined = combined, activity = activity(t),
            detail = d.reason))
        val k = counts
        counts = k.copy(candidates = k.candidates + 1,
            out = k.out + if (d.crossing && d.direction == "OUT") 1 else 0,
            inward = k.inward + if (d.crossing && d.direction == "IN") 1 else 0,
            uncertain = k.uncertain + if (d.crossing && d.direction != "OUT" && d.direction != "IN") 1 else 0,
            extra = k.extra + if (combined?.startsWith("EXTRA") == true) 1 else 0,
            lastEvent = if (d.crossing) "shadow crossing ${d.direction} (rebound %.1f µT, step %+.1f µT)".format(c.reboundUt, c.stepUt) else k.lastEvent)
    }

    /** The production detector fired (POSSIBLE_DOOR_OPENING passed to the state machine). */
    @Synchronized fun onExistingTrigger(t: Long, detail: String) {
        existingOnsets.addLast(t); while (existingOnsets.size > 20) existingOnsets.removeFirst()
        emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.EXISTING_TRIGGER, existingFired = true, activity = activity(t), detail = detail))
        val lc = lastCombined
        if (lc == null || t - lc > MERGE_NS) {
            lastCombined = t
            emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.COMBINED_TRIGGER, existingFired = true, combined = "E", detail = "same as the existing detector activation"))
        }
        counts = counts.copy(existing = counts.existing + 1, lastEvent = "existing detector fired")
    }

    @Synchronized fun onExistingConfirmed(t: Long, direction: String?, detail: String) =
        emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.EXISTING_CONFIRMED, direction = direction, existingFired = true, detail = detail))

    @Synchronized fun onMic(t: Long, on: Boolean, reason: String) =
        emit(ShadowRow(t, wallOf(t), if (on) ShadowRow.Kind.MIC_ON else ShadowRow.Kind.MIC_OFF, detail = "production microphone: $reason"))

    /** Results of [ShadowAudioReference.analyse] for one production microphone episode. */
    @Synchronized fun onAudioAnalysed(r: ShadowAudioReference.Result) {
        emit(ShadowRow(r.startNanos, wallOf(r.startNanos), ShadowRow.Kind.AUDIO_ANALYSED, endNanos = r.endNanos,
            detail = "captured audio %.1f s analysed for lock melodies (clock: %s); %d lock-melody group(s) matching this lock (2.6 + 3.5 kHz signature, lock note set, ≤ %d notes); %d other tone group(s) (keypad/unlock/other, not used)"
                .format((r.endNanos - r.startNanos) / 1e9, r.clockQuality, r.melodies.size, ShadowAudioReference.MAX_LOCK_NOTES, r.otherToneGroups)))
        r.melodies.forEach { m -> emit(ShadowRow(m.tNanos, wallOf(m.tNanos), ShadowRow.Kind.LOCK_MELODY, confidence = m.confidence, detail = m.detail)) }
        r.others.forEach { m -> emit(ShadowRow(m.tNanos, wallOf(m.tNanos), ShadowRow.Kind.TONE_GROUP, confidence = m.confidence, detail = m.detail)) }
        counts = counts.copy(melodies = counts.melodies + r.melodies.size)
    }

    @Synchronized fun setOrdinary(t: Long, on: Boolean) {
        if (on == ordinary) return
        ordinary = on
        emit(ShadowRow(t, wallOf(t), if (on) ShadowRow.Kind.ORDINARY_START else ShadowRow.Kind.ORDINARY_END,
            detail = if (on) "user: ordinary activity, no door crossings from now" else "user: ordinary-activity period ended"))
    }

    /** Optional user annotation after a real crossing; approximate time, never used as a lock-melody time. */
    @Synchronized fun manualCrossing(t: Long, direction: String) =
        emit(ShadowRow(t, wallOf(t), ShadowRow.Kind.MANUAL_CROSSING, direction = direction, detail = "user annotation (approximate time)"))
}
