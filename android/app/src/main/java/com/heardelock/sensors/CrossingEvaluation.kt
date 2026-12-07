package com.heardelock.sensors

import kotlin.math.max

/**
 * EXPERIMENTAL offline scoring of door-frame triggers against a feasibility session's acoustic-proxy ground truth
 * (strict lock-melody cycles from [AutoFeasibilityAnalyzer]). Used to compare the current dip detector (E), the
 * step-crossing detector (F) and their union (E ∪ F) with a calibration/validation split.
 *
 * Lead times are REALISTIC: measured from the moment the microphone would start (a trigger's [Trigger.micNanos]:
 * E = dip onset as detected in real time, F = decision time after the persistent change was observed), and,
 * separately, from the moment the direction was confirmed. Nothing is measured from the retrospective dip start.
 */
object CrossingEvaluation {
    private const val S = 1_000_000_000L
    /** Triggers closer than this are one microphone activation (the state machine keeps listening ≥ 15 s). */
    const val MERGE_S = 15.0

    data class Trigger(val micNanos: Long, val confirmNanos: Long?, val direction: String?, val source: String)

    data class Truth(val cycle: Int, val lockNanos: Long, val expected: String?)

    data class CycleResult(val truth: Truth, val micLeadS: Double?, val confirmLeadS: Double?, val direction: String?, val source: String?) {
        val detected get() = micLeadS != null
        val directionCorrect get() = detected && truth.expected != null && direction == truth.expected
    }

    data class Score(
        val label: String, val cycles: List<CycleResult>, val falseActivations: Int, val falseTimesS: List<Double>, val negativeMin: Double,
    ) {
        val detected get() = cycles.count { it.detected }
        val directionCorrect get() = cycles.count { it.directionCorrect }
        val uncertain get() = cycles.count { it.detected && it.direction == MagneticFrameDetector.UNCERTAIN }
        val medianMicLead get() = cycles.mapNotNull { it.micLeadS }.sorted().let { if (it.isEmpty()) null else it[it.size / 2] }
        val minMicLead get() = cycles.mapNotNull { it.micLeadS }.minOrNull()
        val minConfirmLead get() = cycles.mapNotNull { it.confirmLeadS }.minOrNull()
        val falsePerHour get() = if (negativeMin > 0) falseActivations / (negativeMin / 60) else 0.0
        /** Same thresholds as the app's analysis: ≥ 80 % detected with ≥ 1 s lead and ≤ 2 false activations. */
        val meetsCriteria get() = cycles.size >= 3 && detected >= 0.8 * cycles.size && falseActivations <= 2
        fun short() = "%d/%d detected, direction %d/%d (%d uncertain), %d false (%.0f/h over %.1f min), mic lead median %s s, min %s s, confirm-lead min %s s"
            .format(detected, cycles.size, directionCorrect, detected, uncertain, falseActivations, falsePerHour, negativeMin,
                f1(medianMicLead), f1(minMicLead), f1(minConfirmLead))
    }

    fun truth(r: AutoFeasibilityAnalyzer.Result): List<Truth> =
        r.cycles.filter { it.stage == "ENTRANCE_CYCLES" && it.strict && it.lockT != null }.map { Truth(it.cycle, it.lockT!!, it.expectedDirection) }

    /** Current detector E: the microphone starts at the real-time dip onset; direction from its later confirmation. */
    fun frameTriggers(trace: SensorTrace, p: MagneticFrameDetector.Params): List<Trigger> {
        val d = MagneticFrameDetector(p); val out = ArrayList<Trigger>()
        trace.of(TraceKinds.MAGNETIC).forEach { r ->
            d.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())).forEach { e ->
                when (e.type) {
                    DoorSensorEventType.POSSIBLE_DOOR_OPENING -> out += Trigger(e.tNanos, null, null, "E")
                    DoorSensorEventType.DOOR_OPENING_CONFIRMED -> if (out.isNotEmpty()) out[out.size - 1] = out.last().copy(confirmNanos = e.tNanos, direction = e.direction)
                    else -> Unit
                }
            }
        }
        return out
    }

    /** Replays the level-change detector (F) once and returns its candidates (independent of the decision thresholds). */
    fun stepCandidates(trace: SensorTrace, p: MagneticStepCrossingDetector.Params): List<MagneticStepCrossingDetector.Candidate> {
        val d = MagneticStepCrossingDetector(p)
        trace.of(TraceKinds.MAGNETIC).forEach { r -> d.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())) }
        return d.candidates
    }

    /** Detector F: the microphone starts at the decision time (= confirmation). */
    fun stepTriggers(cands: List<MagneticStepCrossingDetector.Candidate>, p: MagneticStepCrossingDetector.Params): List<Trigger> =
        cands.mapNotNull { c -> MagneticStepCrossingDetector.decide(c, p).takeIf { it.crossing }?.let { Trigger(c.decisionNanos, c.decisionNanos, it.direction, "F") } }

    fun score(label: String, triggers: List<Trigger>, truth: List<Truth>, isNegative: (Long) -> Boolean, negativeHours: Double): Score {
        val sorted = triggers.sortedBy { it.micNanos }
        val cycles = truth.map { t ->
            val win = sorted.filter { it.micNanos in (t.lockNanos - (AutoFeasibilityAnalyzer.LEAD_MAX_S * S).toLong())..(t.lockNanos - (AutoFeasibilityAnalyzer.LEAD_MIN_S * S).toLong()) }
            if (win.isEmpty()) CycleResult(t, null, null, null, null)
            else {
                // Direction: prefer the level-change detector's persistent-change direction, else the first confirmed one.
                val dirT = win.firstOrNull { it.source == "F" } ?: win.firstOrNull { it.direction != null }
                val conf = win.mapNotNull { it.confirmNanos }.minOrNull()
                CycleResult(t, (t.lockNanos - win.first().micNanos) / 1e9, conf?.let { (t.lockNanos - it) / 1e9 }, dirT?.direction,
                    win.map { it.source }.distinct().joinToString("+"))
            }
        }
        val windows = truth.map { it.lockNanos - (AutoFeasibilityAnalyzer.LEAD_MAX_S * S).toLong() to it.lockNanos + 5 * S }
        val falses = sorted.filter { isNegative(it.micNanos) && windows.none { w -> it.micNanos in w.first..w.second } }
        val activations = ArrayList<Long>()
        for (f in falses) if (activations.isEmpty() || (f.micNanos - activations.last()) / 1e9 > MERGE_S) activations += f.micNanos
        return Score(label, cycles, activations.size, activations.map { it / 1e9 }, max(0.0, negativeHours * 60))
    }

    private fun f1(x: Double?) = x?.let { "%.1f".format(it) } ?: "–"
}
