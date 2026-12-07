package com.heardelock.sensors

import com.heardelock.sensors.AcousticReferenceDetector.Kind as K
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Automatic (marker-free) calibration analysis of the PRODUCTION combined magnetic doorway-crossing detector
 * ([CombinedCrossingDetector] = dip detector [MagneticFrameDetector] ∪ level-change detector [MagneticStepCrossingDetector])
 * with ACOUSTIC-PROXY references. Magnetometer only (since 2026-12-07; the barometer, step-detector and legacy
 * |B|-deviation configurations were removed from the app; their historical results stay in SENSOR_EVALUATION.md).
 *
 * Reference per entrance cycle = the LOCK MELODY found by the narrowband ToneDetector. What matters for HearDeLock is
 * that the microphone is ON BEFORE the lock melody, so each trigger is scored by its LEAD TIME = lock − trigger:
 *  detected  = first trigger in [lock − 20 s, lock − 1 s]
 *  false     = triggers in the negative stages (baseline, walking, standing/sitting[, interior doors]) outside any
 *              window of door activity heard outside the protocol (e.g. coming back in after the last cycle)
 * Strict cycles: lock melody confidence >= 0.7. Others are excluded and listed.
 *
 * What is calibrated and what is fixed:
 *  - Dip detector (E): the dip and direction thresholds are FITTED on the strict cycles (unchanged algorithm: grid
 *    search of the dip threshold by replaying the detector; direction threshold between the outward and inward level
 *    steps). The fitted values are only applied when the user presses Apply (FeasibilityExperiment.applyRecommendation).
 *  - Level-change detector (F): FIXED at [CombinedCrossingDetector.FROZEN_STEP_PARAMS] (3 / 3 / 11 / 0.5 µT). Its per-cycle
 *    dip, step and rebound and the ordinary-movement maxima are REPORTED for review only. They are not fitted: on the
 *    2026-12-05 calibration/validation sessions the best rebound threshold differed between folds (14 vs 8 µT) and 1,080
 *    configurations tied (SENSOR_EVALUATION.md §7), so a per-door fit from one session is not reliable.
 *  - Combined (E ∪ F): scored with the current and with the fitted dip thresholds, F fixed; this is what monitoring runs.
 *  - Step-detector rows (optional) are CONTEXT only: counted per cycle for the report, never used by a fit or a score.
 * Fitted thresholds come from the same cycles (optimistic). This is acoustic-proxy validation, not independently
 * verified physical ground truth.
 */
object AutoFeasibilityAnalyzer {

    enum class RefType { LOCK_SOUND, KEYPAD_ENTRY, DOOR_CLOSE, DOOR_OPEN, UNLOCK_SOUND, OTHER, UNKNOWN }

    data class AcousticEvent(
        val tNanos: Long, val endNanos: Long, val type: RefType, val confidence: Double,
        val stage: String, val cycle: Int?, val shape: String, val detail: String,
    )

    /** Level-change (F) features of the strongest candidate (max rebound) whose dip started in a window. */
    data class LevelChange(val dipUt: Double, val stepUt: Double, val reboundUt: Double, val decision: MagneticStepCrossingDetector.Decision)

    data class CycleRow(
        val stage: String, val cycle: Int, val expectedDirection: String?, val strict: Boolean,
        val lockT: Long?, val lockConf: Double?, val lockDetail: String?, val keypadT: Long?, val closeT: Long?,
        /** Dip detector (fitted thresholds): onset, confirmed direction, deepest dip and its level step in the lead window. */
        val frameT: Long?, val frameDir: String?, val frameDepth: Double?, val frameStep: Double?,
        /** Level-change detector (fixed thresholds). */
        val level: LevelChange?,
        /** Combined detector (fitted dip thresholds + fixed level-change thresholds): first trigger and final direction. */
        val combinedT: Long?, val combinedDir: String?,
        val magChange: Double?, val wifi: String,
        /** Step-detector events in the cycle (context only); null when the trace has no step context. */
        val steps: Int?,
        val frameLead: Double?, val combinedLead: Double?,
    )

    data class ConfigScore(
        val config: String, val label: String, val available: Boolean, val thresholds: String,
        val strictEvents: Int, val detected: Int, val missed: Int, val falseActivations: Int, val falsePerHour: Double,
        val medianLead: Double?, val minLead: Double?, val leadStd: Double?, val directionCorrect: Int?, val directionTotal: Int?,
        val reliable: Boolean,
    )

    enum class Recommendation(val label: String) {
        /** The dip detector with the fitted thresholds meets the criteria: the user may apply them. */
        DIP_CALIBRATION("FITTED DIP-DETECTOR THRESHOLDS (apply to use them)"),
        NOT_RELIABLE("CALIBRATION NOT RELIABLE (keep the current thresholds)"),
    }

    data class Result(
        val events: List<AcousticEvent>, val cycles: List<CycleRow>,
        /** Scores with the thresholds the analysis was started with (the phone's current dip thresholds). */
        val currentScores: List<ConfigScore>,
        /** Scores with the fitted dip thresholds (level-change thresholds unchanged). */
        val tunedScores: List<ConfigScore>,
        val currentFrame: MagneticFrameDetector.Params, val tunedFrame: MagneticFrameDetector.Params,
        val levelChangeParams: MagneticStepCrossingDetector.Params,
        val recommendation: Recommendation, val reasons: List<String>, val clock: AudioClock?, val negativeHours: Double,
        val excludedStages: Set<String>, val outsideProtocol: List<Long>, val lockSignatureHz: List<Double>,
        val separation: List<String>, val markdown: String,
    )

    private const val S = 1_000_000_000L
    const val STRICT_CONF = 0.7
    const val LEAD_MAX_S = 20.0
    const val LEAD_MIN_S = 1.0
    private val ALL_NEG = setOf("BASELINE", "WALKING", "STANDING_SITTING", "INTERIOR_DOORS")
    private val DOOR_STAGES = setOf("ENTRANCE_CYCLES", "INTERIOR_DOORS")
    /** First line of every report written by this (magnetometer-only) analysis; older saved reports are historical. */
    const val REPORT_TITLE = "# Door sensor calibration report — combined magnetic doorway-crossing detector"
    /** True for a saved report written by an older app version (e.g. with barometer comparisons): historical research data. */
    fun isHistoricalReport(markdown: String) = !markdown.startsWith(REPORT_TITLE)
    /** The level-change detector is never calibrated here: monitoring always uses these values. */
    val LEVEL_CHANGE = CombinedCrossingDetector.FROZEN_STEP_PARAMS

    data class Cycle(val stage: String, val index: Int, val start: Long, val end: Long)

    fun cycles(trace: SensorTrace): List<Cycle> {
        val cues = trace.of(TraceKinds.CUE).filter { it.label.startsWith("CYCLE:") }
        val phases = trace.of(TraceKinds.PHASE)
        return cues.mapIndexed { i, c ->
            val p = c.label.split(':')
            val stageEnd = phases.firstOrNull { it.tNanos > c.tNanos }?.tNanos ?: trace.endNanos
            val next = cues.getOrNull(i + 1)?.tNanos?.takeIf { it < stageEnd } ?: stageEnd
            Cycle(p.getOrElse(1) { "?" }, p.getOrElse(2) { "0" }.toInt(), c.tNanos, next)
        }
    }

    /**
     * [frame] = the dip-detector thresholds currently used on the phone (the starting point of the fit).
     * Traces recorded before 2026-12-07 may also contain pressure and accelerometer rows: they are ignored. Step rows
     * are context only (per-cycle counts in the report).
     */
    fun analyze(
        trace: SensorTrace, segs: List<AcousticReferenceDetector.Segment>, tones: List<ToneDetector.Group>,
        frame: MagneticFrameDetector.Params,
        micStartMs: Double?, excludeStages: Set<String> = emptySet(), alternatingDirections: Boolean? = null,
    ): Result {
        val clock = AudioClock.fit(trace.of(TraceKinds.AUDIO_CLOCK))
        val cues = trace.of(TraceKinds.CUE).map { it.tNanos }
        fun masked(t: Long) = cues.any { c -> t in (c - S / 5)..(c + S) }
        val alternating = alternatingDirections ?: (trace.metadata["protocol"]?.contains("alternating") == true)
        val cyc = cycles(trace).filter { it.stage !in excludeStages }
        val entrance = cyc.filter { it.stage == "ENTRANCE_CYCLES" }
        val negStages = ALL_NEG - excludeStages

        // ---- acoustic references -------------------------------------------------------------------------
        val tg = if (clock == null) emptyList() else tones.map { Triple(it, clock.toBootNanos(it.startSample), clock.toBootNanos(it.endSample)) }.filterNot { masked(it.second) }
        val bb = if (clock == null) emptyList() else segs.map { Triple(it, clock.toBootNanos(it.startSample), clock.toBootNanos(it.endSample)) }.filterNot { masked(it.second) }
        val events = ArrayList<AcousticEvent>()
        val usedTones = HashSet<Int>()
        for (c in cyc) {
            val inWin = tg.indices.filter { tg[it].second in (c.start + S)..c.end }
            val lock = inWin.filter { tg[it].first.kind == ToneDetector.Kind.MELODY }
                .maxWithOrNull(compareBy({ tg[it].first.distinctFreqs.size }, { tg[it].first.maxSnr }))
            lock?.let { i ->
                val g = tg[i].first; usedTones += i
                events += AcousticEvent(tg[i].second, tg[i].third, RefType.LOCK_SOUND, g.confidence, c.stage, c.index, "MELODY", g.describe())
                val lt = tg[i].second
                bb.filter { it.first.kind in setOf(K.IMPACT, K.TRANSIENT) && it.second in (lt - 6 * S)..(lt - S / 5) }.maxByOrNull { it.first.riseDb }?.let { (sg, a, b) ->
                    events += AcousticEvent(a, b, RefType.DOOR_CLOSE, (sg.confidence * 0.9).coerceAtMost(0.8), c.stage, c.index, sg.kind.name, sg.describe() + " (strongest transient ≤6 s before the lock melody)")
                }
            }
            inWin.filter { it !in usedTones && tg[it].first.kind == ToneDetector.Kind.KEYPAD }.forEach { i ->
                usedTones += i
                events += AcousticEvent(tg[i].second, tg[i].third, RefType.KEYPAD_ENTRY, tg[i].first.confidence, c.stage, c.index, "KEYPAD", tg[i].first.describe())
            }
        }
        val outside = ArrayList<Long>()
        tg.indices.filter { it !in usedTones }.forEach { i ->
            val (g, a, b) = tg[i]; val st = trace.phaseAt(a)
            if (st in excludeStages) return@forEach
            val doorLike = (g.kind == ToneDetector.Kind.MELODY && g.confidence >= STRICT_CONF) || g.kind == ToneDetector.Kind.KEYPAD
            if (doorLike && st !in DOOR_STAGES) outside += a
            events += AcousticEvent(a, b, if (doorLike) RefType.OTHER else RefType.UNKNOWN, g.confidence, st, null, g.kind.name,
                g.describe() + if (doorLike && st !in DOOR_STAGES) " — door activity OUTSIDE the protocol (window excluded from negatives)" else "")
        }
        events.sortBy { it.tNanos }
        fun ev(c: Cycle, t: RefType) = events.firstOrNull { it.stage == c.stage && it.cycle == c.index && it.type == t }
        val strict = entrance.filter { (ev(it, RefType.LOCK_SOUND)?.confidence ?: 0.0) >= STRICT_CONF }
        val lockOf = strict.associateWith { ev(it, RefType.LOCK_SOUND)!!.tNanos }

        // ---- negative time and exclusion windows ------------------------------------------------------------
        val excl = exclusionWindows(outside)
        val negPred = negativeOf(trace, negStages, excl)
        fun isNegative(t: Long) = negPred(t)
        val negHours = negativeSeconds(trace, negStages, excl) / 3600.0

        // ---- dip detector: feature separation + fitted dip / direction thresholds (unchanged algorithm) ---------
        val sep = ArrayList<String>()
        val M = trace.of(TraceKinds.MAGNETIC)
        val scanDet = MagneticFrameDetector(frame.copy(dipThresholdUt = 4.0))
        M.forEach { r -> scanDet.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())) }
        val scan = scanDet.dips
        val cycDips = strict.map { c -> val l = lockOf[c]!!; c to scan.filter { it.tNanos in (l - (LEAD_MAX_S * S).toLong())..(l - S) }.maxByOrNull { it.depthUt } }
        val withDip = cycDips.mapNotNull { (c, d) -> d?.let { c to it } }
        val negDips = scan.filter { isNegative(it.tNanos) }
        val tunedFrame = if (withDip.size >= 3) {
            var dirThr = frame.directionThresholdUt
            if (alternating) {
                val o = withDip.filter { it.first.index % 2 == 1 }.mapNotNull { it.second.stepUt }
                val i = withDip.filter { it.first.index % 2 == 0 }.mapNotNull { it.second.stepUt }
                if (o.isNotEmpty() && i.isNotEmpty() && o.min() > i.max()) dirThr = (o.min() + i.max()) / 2
            }
            // Dip threshold: grid search by replaying the detector (depth alone may overlap with negative dips; the
            // detector's duration/shape rules also matter). Best = most detections, then fewest false, then highest threshold.
            val grid = (12..30).map { it * 0.5 }
            val scored = grid.map { thr -> thr to score(trace, strict, lockOf, ::isNegative, frame.copy(dipThresholdUt = thr, directionThresholdUt = dirThr), negHours, alternating, only = "E").single() }
            // Among equally good thresholds take the middle of the tied range (margin to both misses and false triggers).
            val top = scored.minWith(compareBy<Pair<Double, ConfigScore>>({ -it.second.detected }, { it.second.falseActivations })).second
            val tied = scored.filter { it.second.detected == top.detected && it.second.falseActivations == top.falseActivations }.map { it.first }
            val best = (tied.sorted().let { (it.first() + it.last()) / 2 }) to top
            sep += "Dip detector — dip depth (µT): cycles ${withDip.joinToString(" ") { "%.1f".format(it.second.depthUt) }}; dips during ordinary movement " +
                (if (negDips.isEmpty()) "none" else negDips.joinToString(" ") { "%.1f%s".format(it.depthUt, if (it.confirmed) "" else " (rejected by shape)") }) +
                "; level steps ${withDip.joinToString(" ") { it.second.stepUt?.let { s -> "%+.1f".format(s) } ?: "?" }}"
            sep += "Dip detector — dip-threshold grid (µT → detected/false): " + scored.filter { (t, _) -> t % 1.0 == 0.0 }.joinToString(", ") { (t, sc) -> "%.0f→%d/%d".format(t, sc.detected, sc.falseActivations) } +
                " → best range %.1f–%.1f µT, fitted dip threshold %.1f µT (middle), direction threshold %+.1f µT".format(tied.min(), tied.max(), best.first, dirThr)
            frame.copy(dipThresholdUt = best.first, directionThresholdUt = dirThr)
        } else { sep += "Dip detector: fewer than 3 strict cycles with a dip; the current thresholds are kept"; frame }

        // ---- level-change detector: reported, never fitted ----------------------------------------------------------
        val lcDet = MagneticStepCrossingDetector(LEVEL_CHANGE)
        M.forEach { r -> lcDet.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())) }
        val lcCands = lcDet.candidates.toList()
        fun levelIn(a: Long, b: Long) = lcCands.filter { it.dipStartNanos in a..b }.maxByOrNull { it.reboundUt }
            ?.let { LevelChange(it.depthUt, it.stepUt, it.reboundUt, MagneticStepCrossingDetector.decide(it, LEVEL_CHANGE)) }
        run {
            val byDir = strict.mapNotNull { c -> val l = lockOf[c]!!; levelIn(l - (LEAD_MAX_S * S).toLong(), l - S)?.let { c to it } }
            fun range(x: List<Double>, sign: Boolean = false) = if (x.isEmpty()) "–" else
                (if (sign) "%+.1f … %+.1f" else "%.1f … %.1f").format(x.min(), x.max())
            val groups = if (alternating) listOf("OUT" to byDir.filter { it.first.index % 2 == 1 }, "IN" to byDir.filter { it.first.index % 2 == 0 })
                         else listOf("all" to byDir)
            val neg = lcCands.filter { isNegative(it.dipStartNanos) }
            val p = LEVEL_CHANGE
            sep += "Level-change detector (FIXED, not calibrated: dip ≥ %.0f, |step| ≥ %.0f, rebound ≥ %.0f, direction margin %.1f µT) — "
                .format(p.dipMinUt, p.stepMinUt, p.reboundMinUt, p.directionMarginUt) +
                groups.joinToString("; ") { (g, xs) -> "$g crossings (${xs.size}): step ${range(xs.map { it.second.stepUt }, true)} µT, rebound ${range(xs.map { it.second.reboundUt })} µT, " +
                    "${xs.count { it.second.decision.crossing }} reach the thresholds" } +
                "; ordinary movement (${neg.size} dip candidates): " + (if (neg.isEmpty()) "none" else
                    "max |step| %.1f µT, max rebound %.1f µT, %d reach the thresholds".format(neg.maxOf { abs(it.stepUt) }, neg.maxOf { it.reboundUt },
                        neg.count { MagneticStepCrossingDetector.decide(it, p).crossing }))
            sep += "Level-change thresholds are shown for review only. They are not fitted per door: on the two 2026-12-05 sessions the best " +
                "rebound threshold differed between folds (14 vs 8 µT) and 1,080 configurations tied (SENSOR_EVALUATION.md §7)."
        }

        val currentScores = score(trace, strict, lockOf, ::isNegative, frame, negHours, alternating)
        val tunedScores = score(trace, strict, lockOf, ::isNegative, tunedFrame, negHours, alternating)

        // ---- per-cycle table (fitted dip thresholds, fixed level change) ------------------------------------------
        val frameEv = detectorEvents(trace) { MagneticFrameDetector(tunedFrame) }
        val combEv = detectorEvents(trace) { CombinedCrossingDetector(tunedFrame, LEVEL_CHANGE) }
        val wifi = trace.of(TraceKinds.WIFI)
        val stepRows = trace.of(TraceKinds.STEP).map { it.tNanos }
        val hasSteps = stepRows.isNotEmpty()
        val rows = cyc.map { c ->
            val lk = ev(c, RefType.LOCK_SOUND); val l = lk?.tNanos
            val a = l?.let { it - (LEAD_MAX_S * S).toLong() } ?: c.start
            val b = l?.let { it - S } ?: c.end
            val fE = frameEv.firstOrNull { it.first in a..b }; val cE = combEv.firstOrNull { it.first in a..b }
            val mb = M.filter { it.tNanos in c.start..(c.start + 2 * S) }.map { it.d }.takeIf { it.isNotEmpty() }?.average()
            val w = wifi.lastOrNull { it.tNanos <= c.start }
            val dip = l?.let { scan.filter { d -> d.tNanos in a..b }.maxByOrNull { it.depthUt } }
            CycleRow(c.stage, c.index, if (alternating && c.stage == "ENTRANCE_CYCLES") (if (c.index % 2 == 1) "OUT" else "IN") else null,
                c in strict, l, lk?.confidence, lk?.detail, ev(c, RefType.KEYPAD_ENTRY)?.tNanos, ev(c, RefType.DOOR_CLOSE)?.tNanos,
                fE?.first, fE?.second, dip?.depthUt, dip?.stepUt, levelIn(a, b), cE?.first, cE?.second,
                mb?.let { base -> M.filter { it.tNanos in c.start..c.end }.maxOfOrNull { abs(it.d - base) } },
                w?.let { if (it.a == 1.0) "connected ${it.c.toInt()} dBm" else "disconnected" } ?: "n/a",
                if (hasSteps) stepRows.count { it in c.start..c.end } else null,
                l?.let { lt -> fE?.let { (lt - it.first) / 1e9 } }, l?.let { lt -> cE?.let { (lt - it.first) / 1e9 } })
        }

        // ---- lock signature + recommendation --------------------------------------------------------------------
        val locks = strict.mapNotNull { c -> tg.firstOrNull { it.second == lockOf[c] }?.first }
        val clusters = ArrayList<MutableList<Double>>()
        for (f in locks.flatMap { it.distinctFreqs }.sorted()) if (clusters.isNotEmpty() && f - clusters.last().last() <= 120) clusters.last() += f else clusters += mutableListOf(f)
        val sig = clusters.filter { it.size >= max(2, (0.8 * locks.size).toInt()) }.map { it.average() }
        val reasons = ArrayList<String>()
        if (excludeStages.isNotEmpty()) reasons += "Excluded from the analysis: ${excludeStages.joinToString()}."
        if (outside.isNotEmpty()) reasons += "${outside.size} door-like sound group(s) heard outside the door stages (e.g. coming back in after the last cycle); a −25…+5 s window around each is excluded from the negatives."
        val rec: Recommendation
        if (strict.size < 3) {
            rec = Recommendation.NOT_RELIABLE
            reasons += "INCONCLUSIVE: only ${strict.size} of ${entrance.size} entrance cycles have a confident lock-melody reference (need >= 3)."
        } else {
            val by = tunedScores.associateBy { it.config }
            // Same rule as before the barometer was removed: the fitted dip thresholds are offered when the dip detector
            // with those thresholds meets the criteria on its own.
            rec = if (by["E"]!!.reliable) Recommendation.DIP_CALIBRATION else Recommendation.NOT_RELIABLE
            reasons += "Fitted dip-detector thresholds: dip ≥ %.1f µT, direction step %+.2f µT (current: dip ≥ %.1f µT, %+.2f µT)%s."
                .format(tunedFrame.dipThresholdUt, tunedFrame.directionThresholdUt, frame.dipThresholdUt, frame.directionThresholdUt,
                    if (rec == Recommendation.DIP_CALIBRATION) " — applied only if you press Apply" else " — not offered")
            reasons += "Level-change thresholds stay FIXED at dip %.0f, step %.0f, rebound %.0f, margin %.1f µT (not calibrated).".format(
                LEVEL_CHANGE.dipMinUt, LEVEL_CHANGE.stepMinUt, LEVEL_CHANGE.reboundMinUt, LEVEL_CHANGE.directionMarginUt)
            tunedScores.forEach { s ->
                reasons += "${s.config} ${s.label}: " + if (!s.available) "not available" else
                    "${s.detected}/${s.strictEvents} with the mic on ≥ ${LEAD_MIN_S.toInt()} s before the lock melody (median lead ${f1(s.medianLead)} s), ${s.falseActivations} false (%.1f/h)".format(s.falsePerHour) +
                        (s.directionTotal?.let { ", direction ${s.directionCorrect}/$it" } ?: "") + " → ${if (s.reliable) "meets" else "fails"} criteria"
            }
            reasons += "Criteria: >= 3 strict cycles, >= 80 %% detected with >= ${LEAD_MIN_S.toInt()} s lead, <= 2 false activations over %.1f min of ordinary movement.".format(negHours * 60)
            reasons += "Thresholds were fitted on these same cycles: optimistic. Confirm on real departures before relying on them."
            val kp = rows.filter { it.keypadT != null && it.combinedT != null }
            val inLeads = rows.filter { it.expectedDirection == "IN" && it.strict && it.combinedLead != null }.map { it.combinedLead!! }.sorted()
            if (kp.isNotEmpty() || inLeads.isNotEmpty()) reasons += "Inward crossings: the crossing trigger starts the microphone on its own (no Wi-Fi or manual step) and listens for the auto-lock melody after the door closes" +
                (if (inLeads.isNotEmpty()) " — %d inward cycle(s) with the mic on %.1f s (median) before the lock melody".format(inLeads.size, inLeads[inLeads.size / 2]) else "") +
                (if (kp.isNotEmpty()) ". Keypad entry is heard %.1f s (median) before the crossing, so the unlock sound is not captured (not required).".format(kp.map { (it.combinedT!! - it.keypadT!!) / 1e9 }.sorted()[kp.size / 2]) else ".")
            micStartMs?.let { reasons += "Measured AudioRecord start latency %.0f ms (small compared with the lead times).".format(it) }
        }
        val res = Result(events, rows, currentScores, tunedScores, frame, tunedFrame, LEVEL_CHANGE, rec, reasons, clock, negHours, excludeStages, outside, sig, sep, "")
        return res.copy(markdown = markdown(trace, res, entrance.size, strict.size))
    }

    private fun exclusionWindows(outside: List<Long>) = outside.map { it - 25 * S to it + 5 * S }

    private fun negativeOf(trace: SensorTrace, negStages: Set<String>, excl: List<Pair<Long, Long>>): (Long) -> Boolean =
        { t -> trace.phaseAt(t) in negStages && excl.none { t in it.first..it.second } }

    /** The analysis' own negative-activity definition for [r] (stages minus exclusions minus out-of-protocol door windows). */
    fun negativePredicate(trace: SensorTrace, r: Result): (Long) -> Boolean =
        negativeOf(trace, ALL_NEG - r.excludedStages, exclusionWindows(r.outsideProtocol))

    private fun negativeSeconds(trace: SensorTrace, neg: Set<String>, excl: List<Pair<Long, Long>>): Double {
        val ph = trace.of(TraceKinds.PHASE)
        var total = 0.0
        ph.indices.filter { ph[it].label in neg }.forEach { i ->
            val a = ph[i].tNanos; val b = ph.getOrNull(i + 1)?.tNanos ?: trace.endNanos
            var sec = (b - a) / 1e9
            excl.forEach { (x, y) -> sec -= max(0L, minOf(b, y) - max(a, x)) / 1e9 }
            total += max(0.0, sec)
        }
        return total
    }

    /** (onset time, final confirmed direction or null) for a magnetometer detector replayed over the trace. */
    private fun detectorEvents(trace: SensorTrace, make: () -> DoorEventDetector): List<Pair<Long, String?>> {
        val d = make(); val out = ArrayList<Pair<Long, String?>>()
        trace.of(TraceKinds.MAGNETIC).forEach { r ->
            d.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())).forEach { e ->
                when (e.type) {
                    DoorSensorEventType.POSSIBLE_DOOR_OPENING -> out += e.tNanos to null
                    DoorSensorEventType.DOOR_OPENING_CONFIRMED -> if (out.isNotEmpty()) out[out.size - 1] = out.last().first to e.direction
                    else -> Unit
                }
            }
        }
        return out
    }

    private fun score(
        trace: SensorTrace, strict: List<Cycle>, lockOf: Map<Cycle, Long>, isNegative: (Long) -> Boolean,
        frame: MagneticFrameDetector.Params, negHours: Double, alternating: Boolean,
        only: String? = null,
    ): List<ConfigScore> {
        val hasM = trace.rows.any { it.kind == TraceKinds.MAGNETIC }
        val e by lazy { detectorEvents(trace) { MagneticFrameDetector(frame) } }
        val ft = "dip≥%.1f µT, dir step %+.1f ± %.1f µT (inside = uncertain)".format(frame.dipThresholdUt, frame.directionThresholdUt, frame.directionMarginUt)
        val lt = "fixed: dip≥%.0f, |step|≥%.0f, rebound≥%.0f, margin %.1f µT".format(LEVEL_CHANGE.dipMinUt, LEVEL_CHANGE.stepMinUt, LEVEL_CHANGE.reboundMinUt, LEVEL_CHANGE.directionMarginUt)
        fun sc(cfg: String, label: String, avail: Boolean, trig: List<Long>, th: String, dirs: Map<Long, String?>? = null): ConfigScore {
            val leads = ArrayList<Double>(); var dirOk = 0; var dirN = 0
            val windows = strict.map { cy -> val l = lockOf[cy]!!; l - (LEAD_MAX_S * S).toLong() to l + 5 * S }
            strict.forEach { cy ->
                val l = lockOf[cy]!!
                trig.firstOrNull { it in (l - (LEAD_MAX_S * S).toLong())..(l - (LEAD_MIN_S * S).toLong()) }?.let { t ->
                    leads += (l - t) / 1e9
                    if (dirs != null && alternating) { dirN++; if (dirs[t] == (if (cy.index % 2 == 1) "OUT" else "IN")) dirOk++ }
                }
            }
            val falses = trig.filter { t -> isNegative(t) && windows.none { t in it.first..it.second } }
            val med = leads.sorted().let { if (it.isEmpty()) null else it[it.size / 2] }
            val sd = if (leads.size > 1) leads.average().let { m -> sqrt(leads.sumOf { (it - m) * (it - m) } / leads.size) } else null
            val recall = if (strict.isEmpty()) 0.0 else leads.size.toDouble() / strict.size
            return ConfigScore(cfg, label, avail, th, strict.size, leads.size, strict.size - leads.size, falses.size,
                if (negHours > 0) falses.size / negHours else 0.0, med, leads.minOrNull(), sd,
                if (dirs != null && alternating) dirOk else null, if (dirs != null && alternating) dirN else null,
                avail && strict.size >= 3 && recall >= 0.8 && falses.size <= 2)
        }
        if (only == "E") return listOf(sc("E", "Dip detector", hasM, e.map { it.first }, ft, e.toMap()))
        val f = detectorEvents(trace) { MagneticStepCrossingDetector(LEVEL_CHANGE) }
        val c = detectorEvents(trace) { CombinedCrossingDetector(frame, LEVEL_CHANGE) }
        return listOf(
            sc("E", "Dip detector", hasM, e.map { it.first }, ft, e.toMap()),
            sc("F", "Level-change detector", hasM, f.map { it.first }, lt, f.toMap()),
            sc("E+F", "Combined detector (production)", hasM, c.map { it.first }, "$ft + level change ($lt)", c.toMap()),
        )
    }

    private fun f1(x: Double?) = x?.let { "%.1f".format(it) } ?: "–"
    private fun f2(x: Double?) = x?.let { "%.2f".format(it) } ?: "–"

    private fun markdown(trace: SensorTrace, r: Result, nEntrance: Int, nStrict: Int): String = buildString {
        val t0 = trace.startNanos
        fun rel(t: Long?) = t?.let { "%.1f".format((it - t0) / 1e9) } ?: "–"
        appendLine(REPORT_TITLE)
        appendLine("Device ${trace.metadata["device"]} · position ${trace.metadata["phone_position"]} · duration %.0f s · created ${trace.metadata["created"]}".format(trace.durationSec))
        appendLine()
        appendLine("> **Acoustic-proxy validation.** References are lock melodies found by a narrowband tone detector, not independently verified ground truth. A handful of cycles establishes feasibility, not reliable accuracy.")
        appendLine()
        appendLine("## Recommendation: **${r.recommendation.label}**")
        r.reasons.forEach { appendLine("- $it") }
        if (r.lockSignatureHz.isNotEmpty()) appendLine("- Lock-melody signature (frequencies present in ≥ 80 % of lock melodies): ${r.lockSignatureHz.joinToString(" + ") { "%.0f Hz".format(it) }}.")
        appendLine()
        appendLine("## Calibrated vs fixed thresholds")
        appendLine("| Detector part | Threshold | Current | This analysis | Calibrated? |")
        appendLine("|---|---|---|---|---|")
        appendLine("| Dip detector | dip depth | %.1f µT | %.1f µT (fitted) | yes, on Apply |".format(r.currentFrame.dipThresholdUt, r.tunedFrame.dipThresholdUt))
        appendLine("| Dip detector | direction step | %+.2f µT | %+.2f µT (fitted) | yes, on Apply |".format(r.currentFrame.directionThresholdUt, r.tunedFrame.directionThresholdUt))
        val p = r.levelChangeParams
        appendLine("| Level-change detector | dip / step / rebound / margin | %.0f / %.0f / %.0f / %.1f µT | same (reported only) | no — fixed |".format(p.dipMinUt, p.stepMinUt, p.reboundMinUt, p.directionMarginUt))
        appendLine()
        appendLine("## Synchronisation")
        appendLine(r.clock?.let { "Audio→sensor clock: ${it.quality}; residual %.2f ms; effective audio rate %.2f Hz. Times are seconds from trace start on the sensor (boottime) clock.".format(it.residualMs, it.effectiveSampleRate) }
            ?: "No audio clock — acoustic references unavailable.")
        appendLine()
        appendLine("## Acoustic reference events")
        appendLine("Entrance cycles analysed: $nEntrance; with a confident (≥ $STRICT_CONF) lock-melody reference: **$nStrict**.")
        appendLine()
        appendLine("| t (s) | Stage | Cycle | Type | Conf. | Detail |")
        appendLine("|---|---|---|---|---|---|")
        r.events.filter { it.type != RefType.UNKNOWN }.forEach { appendLine("| ${rel(it.tNanos)} | ${it.stage} | ${it.cycle ?: ""} | ${it.type} | ${f2(it.confidence)} | ${it.detail} |") }
        appendLine()
        appendLine("## Per-cycle crossings (fitted dip thresholds, fixed level change; lead = seconds the microphone would be on before the lock melody)")
        appendLine("| Stage | # | Expected | Strict | Lock (s) | Keypad (s) | Close (s) | Dip trig | Dip dir | Dip (µT) | Dip-det. step (µT) | LC dip (µT) | LC step (µT) | LC rebound (µT) | LC decision | Combined trig | Combined dir | Dip lead | Combined lead | ΔB (µT) | Steps (context) |")
        appendLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        r.cycles.forEach { c ->
            val lc = c.level
            appendLine("| ${c.stage} | ${c.cycle} | ${c.expectedDirection ?: ""} | ${if (c.strict) "yes" else "no"} | ${rel(c.lockT)} | ${rel(c.keypadT)} | ${rel(c.closeT)} | ${rel(c.frameT)} | ${c.frameDir ?: "–"} | ${f1(c.frameDepth)} | ${c.frameStep?.let { "%+.1f".format(it) } ?: "–"} | " +
                "${f1(lc?.dipUt)} | ${lc?.stepUt?.let { "%+.1f".format(it) } ?: "–"} | ${f1(lc?.reboundUt)} | ${lc?.decision?.let { if (it.crossing) it.direction else "no: ${it.reason}" } ?: "–"} | " +
                "${rel(c.combinedT)} | ${c.combinedDir ?: "–"} | ${f1(c.frameLead)} | ${f1(c.combinedLead)} | ${f1(c.magChange)} | ${c.steps ?: "–"} |")
        }
        appendLine("Steps = step-detector events in the cycle: walking context only, not used by any detector, fit or score.")
        appendLine()
        appendLine("## Doorway crossings vs ordinary movement")
        r.separation.forEach { appendLine("- $it") }
        appendLine()
        for ((title, sc) in listOf("Fitted dip thresholds (optimistic)" to r.tunedScores, "Current thresholds (as on this phone)" to r.currentScores)) {
            appendLine("## Detector comparison — $title")
            appendLine("Ordinary-movement time: %.1f min (stages: ${(ALL_NEG - r.excludedStages).joinToString()}).".format(r.negativeHours * 60))
            appendLine()
            appendLine("| Detector | Thresholds | Strict | Detected (lead ≥ ${LEAD_MIN_S.toInt()} s) | Missed | False act. | False/h | Median lead (s) | Min lead (s) | Lead SD | Direction | Meets criteria |")
            appendLine("|---|---|---|---|---|---|---|---|---|---|---|---|")
            sc.forEach { s -> appendLine("| ${s.config} ${s.label} | ${s.thresholds} | ${s.strictEvents} | ${s.detected} | ${s.missed} | ${s.falseActivations} | %.1f | ${f1(s.medianLead)} | ${f1(s.minLead)} | ${f1(s.leadStd)} | ${s.directionTotal?.let { "${s.directionCorrect}/$it" } ?: "–"} | ${if (!s.available) "n/a" else if (s.reliable) "yes" else "no"} |".format(s.falsePerHour)) }
            appendLine()
        }
        val unc = r.cycles.filter { it.stage == "ENTRANCE_CYCLES" && !it.strict }
        if (unc.isNotEmpty()) { appendLine("## Uncertain entrance cycles (excluded)"); unc.forEach { appendLine("- cycle ${it.cycle}: lock ${rel(it.lockT)} conf ${f2(it.lockConf)}") } }
    }
}
