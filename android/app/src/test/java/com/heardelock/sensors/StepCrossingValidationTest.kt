package com.heardelock.sensors

import com.heardelock.audio.WavIO
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * OPT-IN calibration → validation of the experimental step-crossing detector (F) on two REAL exported sessions.
 * Skipped unless HEARDELOCK_CAL and HEARDELOCK_VAL point to extracted session folders (trace.csv + audio.wav); personal
 * data never lives in the repository. Both sessions are analysed with the interior-door stage excluded and
 * alternating out/in cycles (the protocol of the 2026-12-05 sessions).
 *
 * Thresholds of F are chosen on the CALIBRATION session only, by a rule fixed before looking at validation results:
 *   1. maximise strict cycles detected (mic on ≥ 1 s before the lock melody) by E ∪ F,
 *   2. then minimise false activations, 3. then maximise correct directions;
 *   among the tied configurations: the LOWEST dip gate (the dip is only a shape gate; the persistent step and the
 *   rebound are the discriminators), then the middle of the tied step range, then the middle of the tied rebound range.
 * The validation session is then scored with those frozen thresholds. E uses fixed parameters per fold
 * (HEARDELOCK_E_DIP / HEARDELOCK_E_DIR, default 8.5 / +1.3 µT = the values fitted on session 1 and applied on the phone).
 *   HEARDELOCK_CAL=... HEARDELOCK_VAL=... gradlew testDebugUnitTest --tests '*StepCrossingValidationTest*'
 * Writes build/step_validation_<cal>_to_<val>.md.
 */
class StepCrossingValidationTest {
    private class Session(val name: String, val trace: SensorTrace, val result: AutoFeasibilityAnalyzer.Result) {
        val truth = CrossingEvaluation.truth(result)
        val isNeg = AutoFeasibilityAnalyzer.negativePredicate(trace, result)
        fun rel(ns: Long) = (ns - trace.startNanos) / 1e9
    }

    private fun load(path: String, frame: MagneticFrameDetector.Params): Session {
        val dir = File(path)
        val tr = SensorTrace.read(File(dir, "trace.csv")).also { t -> t.rows.removeAll { it.kind == TraceKinds.ACOUSTIC } }
        val w = WavIO.read(File(dir, "audio.wav")); val f = FloatArray(w.samples.size) { w.samples[it] / 32768f }
        val r = AutoFeasibilityAnalyzer.analyze(tr, AcousticReferenceDetector.detect(f), ToneDetector.detect(f), BarometerDoorDetector.Params(),
            MagneticDoorDetector.Params(), frame, null, excludeStages = setOf("INTERIOR_DOORS"), alternatingDirections = true)
        return Session(dir.name.removePrefix("session_"), tr, r)
    }

    private data class Cfg(val dip: Double, val step: Double, val rebound: Double)

    @Test fun calibrateOnOneSessionValidateOnTheOther() {
        val calPath = System.getenv("HEARDELOCK_CAL"); val valPath = System.getenv("HEARDELOCK_VAL")
        assumeTrue("HEARDELOCK_CAL / HEARDELOCK_VAL not set", !calPath.isNullOrBlank() && !valPath.isNullOrBlank())
        val eParams = MagneticFrameDetector.Params(
            dipThresholdUt = System.getenv("HEARDELOCK_E_DIP")?.toDouble() ?: 8.5,
            directionThresholdUt = System.getenv("HEARDELOCK_E_DIR")?.toDouble() ?: 1.3)
        val cal = load(calPath!!, eParams); val va = load(valPath!!, eParams)
        val base = MagneticStepCrossingDetector.Params()
        val eTrig = HashMap<String, List<CrossingEvaluation.Trigger>>()

        fun scoreAll(s: Session, cfg: Cfg, cands: List<MagneticStepCrossingDetector.Candidate>): Triple<CrossingEvaluation.Score, CrossingEvaluation.Score, CrossingEvaluation.Score> {
            val p = base.copy(dipMinUt = cfg.dip, stepMinUt = cfg.step, reboundMinUt = cfg.rebound)
            val e = eTrig.getOrPut(s.name) { CrossingEvaluation.frameTriggers(s.trace, eParams) }; val f = CrossingEvaluation.stepTriggers(cands, p)
            fun sc(l: String, t: List<CrossingEvaluation.Trigger>) = CrossingEvaluation.score(l, t, s.truth, s.isNeg, s.result.negativeHours)
            return Triple(sc("E current dip detector", e), sc("F step-crossing (experimental)", f), sc("E ∪ F", e + f))
        }

        // ---- calibration grid (calibration session only) ---------------------------------------------------------
        val dips = (6..16).map { it * 0.5 }; val stepsG = (2..10).map { it * 0.5 }; val rebounds = (4..18).map { it.toDouble() }
        val calCands = dips.associateWith { CrossingEvaluation.stepCandidates(cal.trace, base.copy(dipMinUt = it)) }
        val valCands = dips.associateWith { CrossingEvaluation.stepCandidates(va.trace, base.copy(dipMinUt = it)) }
        val grid = dips.flatMap { d -> stepsG.flatMap { s -> rebounds.map { r -> Cfg(d, s, r) } } }
        val calScores = grid.associateWith { scoreAll(cal, it, calCands[it.dip]!!).third }
        val best = calScores.values.minWith(compareBy({ -it.detected }, { it.falseActivations }, { -it.directionCorrect }))
        val tied = grid.filter { val s = calScores[it]!!; s.detected == best.detected && s.falseActivations == best.falseActivations && s.directionCorrect == best.directionCorrect }
        val dipSel = tied.minOf { it.dip }
        val t1 = tied.filter { it.dip == dipSel }
        val stepVals = t1.map { it.step }.distinct().sorted(); val stepSel = stepVals[stepVals.size / 2]
        val t2 = t1.filter { it.step == stepSel }
        val rbVals = t2.map { it.rebound }.distinct().sorted(); val rbSel = rbVals[rbVals.size / 2]
        val chosen = Cfg(dipSel, stepSel, rbSel)

        val (calE, calF, calEF) = scoreAll(cal, chosen, calCands[chosen.dip]!!)
        val (valE, valF, valEF) = scoreAll(va, chosen, valCands[chosen.dip]!!)
        // Robustness (reported, NOT used for selection): validation results of every calibration-tied configuration.
        val tiedVal = tied.map { scoreAll(va, it, valCands[it.dip]!!).third }

        val md = buildString {
            appendLine("# Step-crossing detector: calibration ${cal.name} → validation ${va.name}")
            appendLine("E (current dip detector) fixed at dip ≥ %.1f µT, direction %+.1f ± %.1f µT. Interior-door stage excluded; alternating out/in."
                .format(eParams.dipThresholdUt, eParams.directionThresholdUt, eParams.directionMarginUt))
            appendLine("Ground truth: lock melodies with confidence ≥ 0.7 (acoustic proxy). Negative activity = baseline, walking, standing/sitting minus out-of-protocol door windows.")
            appendLine()
            appendLine("## Calibration (${cal.name})")
            appendLine("Grid: dip gate ${dips.first()}–${dips.last()} µT, step ${stepsG.first()}–${stepsG.last()} µT, rebound ${rebounds.first()}–${rebounds.last()} µT (${grid.size} configurations).")
            appendLine("Best E ∪ F on calibration: ${best.detected}/${best.cycles.size} detected, ${best.falseActivations} false, ${best.directionCorrect} correct directions; ${tied.size} tied configurations.")
            appendLine("Tied ranges: dip %.1f–%.1f, step %.1f–%.1f, rebound %.0f–%.0f µT.".format(tied.minOf { it.dip }, tied.maxOf { it.dip }, tied.minOf { it.step }, tied.maxOf { it.step }, tied.minOf { it.rebound }, tied.maxOf { it.rebound }))
            appendLine("**Selected (frozen): dip gate %.1f µT, persistent step ≥ %.1f µT (direction margin %.1f), rebound ≥ %.0f µT.**".format(chosen.dip, chosen.step, base.directionMarginUt, chosen.rebound))
            appendLine()
            appendLine("| Config | Calibration ${cal.name} (in-sample) | Validation ${va.name} (independent) |")
            appendLine("|---|---|---|")
            listOf(calE to valE, calF to valF, calEF to valEF).forEach { (c, v) -> appendLine("| ${c.label} | ${c.short()}${if (c.meetsCriteria) " ✅" else ""} | ${v.short()}${if (v.meetsCriteria) " ✅" else ""} |") }
            appendLine()
            appendLine("Robustness: over all ${tied.size} calibration-tied configurations, validation E ∪ F detected " +
                "${tiedVal.minOf { it.detected }}–${tiedVal.maxOf { it.detected }}/${va.truth.size}, false ${tiedVal.minOf { it.falseActivations }}–${tiedVal.maxOf { it.falseActivations }}, " +
                "meets criteria in ${tiedVal.count { it.meetsCriteria }}/${tied.size}.")
            for ((s, sc) in listOf(cal to listOf(calE, calF, calEF), va to listOf(valE, valF, valEF))) {
                appendLine()
                appendLine("### Per cycle — ${s.name}")
                appendLine("| Cycle | Expected | Lock (s) | " + sc.joinToString(" | ") { "${it.label.substringBefore(' ')}: mic lead / confirm lead / dir" } + " |")
                appendLine("|---|---|---|" + sc.joinToString("") { "---|" })
                s.truth.forEachIndexed { i, t ->
                    appendLine("| ${t.cycle} | ${t.expected} | %.1f | ".format(s.rel(t.lockNanos)) + sc.joinToString(" | ") { x ->
                        val c = x.cycles[i]; if (!c.detected) "missed" else "%.1f / %s / %s".format(c.micLeadS, c.confirmLeadS?.let { "%.1f".format(it) } ?: "–", c.direction ?: "–")
                    } + " |")
                }
                sc.forEach { x -> if (x.falseTimesS.isNotEmpty()) appendLine("- ${x.label} false activations at " + x.falseTimesS.joinToString { "%.1f s (%s)".format(it - s.trace.startNanos / 1e9, s.trace.phaseAt((it * 1e9).toLong())) }) }
                val cands = (if (s === cal) calCands else valCands)[chosen.dip]!!
                appendLine()
                appendLine("Step-detector candidates (dip gate %.1f µT): t / dip / dur / step / last / rebound → decision".format(chosen.dip))
                cands.forEach { c ->
                    val d = MagneticStepCrossingDetector.decide(c, base.copy(dipMinUt = chosen.dip, stepMinUt = chosen.step, reboundMinUt = chosen.rebound))
                    appendLine("- %.1f s %s: dip %.1f µT, %.2f s, step %+.1f, last %+.1f, rebound %.1f → %s".format(s.rel(c.decisionNanos), s.trace.phaseAt(c.decisionNanos), c.depthUt, c.dipSec, c.stepUt, c.lastUt, c.reboundUt, d.reason))
                }
            }
        }
        val out = File("build/step_validation_${cal.name}_to_${va.name}.md"); out.writeText(md)
        println(md)
    }
}
