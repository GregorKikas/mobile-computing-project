package com.heardelock.sensors

import com.heardelock.sensors.AcousticReferenceDetector.Kind as K
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Automatic (marker-free) door-sensor feasibility analysis with ACOUSTIC-PROXY references (v3).
 *
 * Reference per entrance cycle = the LOCK MELODY found by the narrowband ToneDetector (robust in a pocket; the
 * broadband-only v2 reference failed on real pocket audio). What matters for HearDeLock is that the microphone
 * is ON BEFORE the lock melody, so each sensor trigger is scored by its LEAD TIME = lock − trigger:
 *  detected  = first trigger in [lock − 20 s, lock − 1 s]
 *  false     = triggers in the negative stages (baseline, walking, standing/sitting[, interior doors]) outside
 *              any window of door activity heard outside the protocol (e.g. coming back in after the last cycle)
 * Strict cycles: lock melody confidence >= 0.7. Others are excluded and listed.
 * Configurations: A barometer · B magnetometer deviation · C barometer + home Wi-Fi · D magnetometer deviation +
 * motion · E magnetometer door-frame crossing (with direction). Default and fitted thresholds are both reported;
 * fitted thresholds come from the same cycles (optimistic).
 * This is acoustic-proxy validation, not independently verified physical ground truth.
 */
object AutoFeasibilityAnalyzer {

    enum class RefType { LOCK_SOUND, KEYPAD_ENTRY, DOOR_CLOSE, DOOR_OPEN, UNLOCK_SOUND, OTHER, UNKNOWN }

    data class AcousticEvent(
        val tNanos: Long, val endNanos: Long, val type: RefType, val confidence: Double,
        val stage: String, val cycle: Int?, val shape: String, val detail: String,
    )

    data class CycleRow(
        val stage: String, val cycle: Int, val expectedDirection: String?, val strict: Boolean,
        val lockT: Long?, val lockConf: Double?, val lockDetail: String?, val keypadT: Long?, val closeT: Long?,
        val baroT: Long?, val magT: Long?, val frameT: Long?, val frameDir: String?, val frameDepth: Double?, val frameStep: Double?,
        val pressureBefore: Double?, val pressureAfter: Double?, val peakRate: Double?, val magChange: Double?,
        val steps: Int, val accelStd: Double?, val wifi: String,
        val baroLead: Double?, val magLead: Double?, val frameLead: Double?,
    )

    data class ConfigScore(
        val config: String, val label: String, val available: Boolean, val thresholds: String,
        val strictEvents: Int, val detected: Int, val missed: Int, val falseActivations: Int, val falsePerHour: Double,
        val medianLead: Double?, val minLead: Double?, val leadStd: Double?, val directionCorrect: Int?, val directionTotal: Int?,
        val reliable: Boolean,
    )

    enum class Recommendation(val label: String) {
        BAROMETER("BAROMETER"), MAGNETOMETER("MAGNETOMETER"), MAGNETOMETER_DOOR_FRAME("MAGNETOMETER (DOOR-FRAME CROSSING)"),
        BAROMETER_WIFI("BAROMETER + HOME WIFI CONTEXT"), MAGNETOMETER_MOTION("MAGNETOMETER + MOTION CONTEXT"),
        NOT_RELIABLE("SENSOR DETECTION NOT RELIABLE"),
    }

    data class Result(
        val events: List<AcousticEvent>, val cycles: List<CycleRow>, val defaultScores: List<ConfigScore>, val tunedScores: List<ConfigScore>,
        val tunedBaro: BarometerDoorDetector.Params, val tunedMag: MagneticDoorDetector.Params, val tunedFrame: MagneticFrameDetector.Params,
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

    fun analyze(
        trace: SensorTrace, segs: List<AcousticReferenceDetector.Segment>, tones: List<ToneDetector.Group>,
        baro: BarometerDoorDetector.Params, mag: MagneticDoorDetector.Params, frame: MagneticFrameDetector.Params,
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

        // ---- feature separation + fitted thresholds -----------------------------------------------------------
        val sep = ArrayList<String>()
        val P = trace.of(TraceKinds.PRESSURE); val M = trace.of(TraceKinds.MAGNETIC)
        val pf = PressureFeatureExtractor()
        val pt = LongArray(P.size); val pRate = DoubleArray(P.size); val pDelta = DoubleArray(P.size)
        P.forEachIndexed { i, r -> pf.add(r.tNanos, r.a); val s = pf.snapshot!!; pt[i] = r.tNanos; pRate[i] = abs(s.rate); pDelta[i] = abs(s.delta) }
        val mt = LongArray(M.size); val mDev = DoubleArray(M.size)
        run {
            var sm = Double.NaN; var base = Double.NaN; var last = 0L
            M.forEachIndexed { i, r ->
                val dt = if (last == 0L) 0.0 else (r.tNanos - last) / 1e9; last = r.tNanos
                sm = if (sm.isNaN()) r.d else sm + (dt / 0.2).coerceAtMost(1.0) * (r.d - sm)
                base = if (base.isNaN()) sm else base + (dt / 5.0).coerceAtMost(1.0) * (sm - base); mt[i] = r.tNanos; mDev[i] = abs(sm - base)
            }
        }
        fun fitFeature(name: String, unit: String, t: LongArray, v: DoubleArray, default: Double): Double {
            val peaks = strict.map { c -> val l = lockOf[c]!!; t.indices.filter { t[it] in (l - (LEAD_MAX_S * S).toLong())..(l - S) }.maxOfOrNull { v[it] } ?: 0.0 }
            val negMax = t.indices.filter { isNegative(t[it]) }.maxOfOrNull { v[it] } ?: 0.0
            if (peaks.isEmpty()) { sep += "$name: no strict references"; return default }
            val sorted = peaks.sortedDescending(); val ek = sorted[(Math.ceil(0.8 * sorted.size).toInt() - 1).coerceAtLeast(0)]
            val thr = if (ek > negMax && negMax > 0) sqrt(ek * negMax) else max(default, negMax * 1.5)
            sep += "$name ($unit): cycle peaks ${peaks.joinToString(" ") { "%.3f".format(it) }}; negative max %.3f; e_k/negMax %.2f → fitted threshold %.3f"
                .format(negMax, if (negMax > 0) ek / negMax else Double.POSITIVE_INFINITY, thr)
            return thr
        }
        val tunedBaro = baro.copy(onsetRateHpaPerS = fitFeature("Barometer |rate|", "hPa/s", pt, pRate, baro.onsetRateHpaPerS),
            onsetDeltaHpa = fitFeature("Barometer |Δ|", "hPa", pt, pDelta, baro.onsetDeltaHpa))
        val tunedMag = mag.copy(thresholdUt = fitFeature("Magnetometer |B| deviation", "µT", mt, mDev, mag.thresholdUt))
        // Door-frame: scan all dips with a low threshold to fit the dip and direction thresholds.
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
            val scored = grid.map { thr -> thr to score(trace, strict, lockOf, ::isNegative, baro, mag, frame.copy(dipThresholdUt = thr, directionThresholdUt = dirThr), negHours, alternating, only = "E").single() }
            // Among equally good thresholds take the middle of the tied range (margin to both misses and false triggers).
            val top = scored.minWith(compareBy<Pair<Double, ConfigScore>>({ -it.second.detected }, { it.second.falseActivations })).second
            val tied = scored.filter { it.second.detected == top.detected && it.second.falseActivations == top.falseActivations }.map { it.first }
            val best = (tied.sorted().let { (it.first() + it.last()) / 2 }) to top
            sep += "Door-frame dip depth (µT): cycles ${withDip.joinToString(" ") { "%.1f".format(it.second.depthUt) }}; dips during negative activity " +
                (if (negDips.isEmpty()) "none" else negDips.joinToString(" ") { "%.1f%s".format(it.depthUt, if (it.confirmed) "" else " (rejected by shape)") }) +
                "; level steps ${withDip.joinToString(" ") { it.second.stepUt?.let { s -> "%+.1f".format(s) } ?: "?" }}"
            sep += "Dip-threshold grid (µT → detected/false): " + scored.filter { (t, _) -> t % 1.0 == 0.0 }.joinToString(", ") { (t, sc) -> "%.0f→%d/%d".format(t, sc.detected, sc.falseActivations) } +
                " → best range %.1f–%.1f µT, fitted dip threshold %.1f µT (middle), direction threshold %+.1f µT".format(tied.min(), tied.max(), best.first, dirThr)
            frame.copy(dipThresholdUt = best.first, directionThresholdUt = dirThr)
        } else { sep += "Door-frame: fewer than 3 strict cycles with a dip; defaults kept"; frame }

        val defaultScores = score(trace, strict, lockOf, ::isNegative, baro, mag, frame, negHours, alternating)
        val tunedScores = score(trace, strict, lockOf, ::isNegative, tunedBaro, tunedMag, tunedFrame, negHours, alternating)

        // ---- per-cycle table (fitted) ------------------------------------------------------------------------
        val baroOn = onsets(trace, TraceKinds.PRESSURE) { BarometerDoorDetector(tunedBaro) }
        val magOn = onsets(trace, TraceKinds.MAGNETIC) { MagneticDoorDetector(tunedMag) }
        val frameEv = frameEvents(trace, tunedFrame)
        val steps = trace.of(TraceKinds.STEP).map { it.tNanos }; val acc = trace.of(TraceKinds.ACCEL); val wifi = trace.of(TraceKinds.WIFI)
        val rows = cyc.map { c ->
            val lk = ev(c, RefType.LOCK_SOUND); val l = lk?.tNanos
            val a = l?.let { it - (LEAD_MAX_S * S).toLong() } ?: c.start
            val b = l?.let { it - S } ?: c.end
            val bT = baroOn.firstOrNull { it in a..b }; val mT = magOn.firstOrNull { it in a..b }; val fE = frameEv.firstOrNull { it.first in a..b }
            fun meanP(x: Long, y: Long) = P.filter { it.tNanos in x..y }.map { it.a }.takeIf { it.isNotEmpty() }?.average()
            val mb = M.filter { it.tNanos in c.start..(c.start + 2 * S) }.map { it.d }.takeIf { it.isNotEmpty() }?.average()
            val accW = acc.filter { it.tNanos in c.start..c.end }.map { it.d }
            val w = wifi.lastOrNull { it.tNanos <= c.start }
            val dip = l?.let { scan.filter { d -> d.tNanos in a..b }.maxByOrNull { it.depthUt } }
            CycleRow(c.stage, c.index, if (alternating && c.stage == "ENTRANCE_CYCLES") (if (c.index % 2 == 1) "OUT" else "IN") else null,
                c in strict, l, lk?.confidence, lk?.detail, ev(c, RefType.KEYPAD_ENTRY)?.tNanos, ev(c, RefType.DOOR_CLOSE)?.tNanos,
                bT, mT, fE?.first, fE?.second, dip?.depthUt, dip?.stepUt,
                meanP(c.start, c.start + 2 * S), meanP(c.end - 4 * S, c.end), peakRate(P, c.start, c.end),
                mb?.let { base -> M.filter { it.tNanos in c.start..c.end }.maxOfOrNull { abs(it.d - base) } },
                steps.count { it in c.start..c.end }, if (accW.size > 3) accW.average().let { m -> sqrt(accW.sumOf { (it - m) * (it - m) } / accW.size) } else null,
                w?.let { if (it.a == 1.0) "connected ${it.c.toInt()} dBm" else "disconnected" } ?: "n/a",
                l?.let { lt -> bT?.let { (lt - it) / 1e9 } }, l?.let { lt -> mT?.let { (lt - it) / 1e9 } }, l?.let { lt -> fE?.let { (lt - it.first) / 1e9 } })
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
            val single = listOf("A", "B", "E").mapNotNull { by[it] }.filter { it.reliable }
                .sortedWith(compareBy<ConfigScore>({ it.falseActivations }, { -(it.minLead ?: 0.0) }))
            rec = when {
                single.isNotEmpty() -> when (single.first().config) { "A" -> Recommendation.BAROMETER; "B" -> Recommendation.MAGNETOMETER; else -> Recommendation.MAGNETOMETER_DOOR_FRAME }
                by["C"]!!.reliable -> Recommendation.BAROMETER_WIFI
                by["D"]!!.reliable -> Recommendation.MAGNETOMETER_MOTION
                else -> Recommendation.NOT_RELIABLE
            }
            tunedScores.forEach { s ->
                reasons += "${s.config} ${s.label}: " + if (!s.available) "not available" else
                    "${s.detected}/${s.strictEvents} with the mic on ≥ ${LEAD_MIN_S.toInt()} s before the lock melody (median lead ${f1(s.medianLead)} s), ${s.falseActivations} false (%.1f/h)".format(s.falsePerHour) +
                        (s.directionTotal?.let { ", direction ${s.directionCorrect}/$it" } ?: "") + " → ${if (s.reliable) "meets" else "fails"} criteria"
            }
            reasons += "Criteria: >= 3 strict cycles, >= 80 %% detected with >= ${LEAD_MIN_S.toInt()} s lead, <= 2 false activations over %.1f min of negative activity.".format(negHours * 60)
            reasons += "Thresholds were fitted on these same cycles: optimistic. Confirm on real departures before relying on them."
            val kp = rows.filter { it.keypadT != null && it.frameT != null }
            val inLeads = rows.filter { it.expectedDirection == "IN" && it.strict && it.frameLead != null }.map { it.frameLead!! }.sorted()
            if (kp.isNotEmpty() || inLeads.isNotEmpty()) reasons += "Inward crossings: the door-frame trigger starts the microphone on its own (no Wi-Fi or manual step) and listens for the auto-lock melody after the door closes" +
                (if (inLeads.isNotEmpty()) " — %d inward cycle(s) with the mic on %.1f s (median) before the lock melody".format(inLeads.size, inLeads[inLeads.size / 2]) else "") +
                (if (kp.isNotEmpty()) ". Keypad entry is heard %.1f s (median) before the crossing, so the unlock sound is not captured (not required).".format(kp.map { (it.frameT!! - it.keypadT!!) / 1e9 }.sorted()[kp.size / 2]) else ".")
            micStartMs?.let { reasons += "Measured AudioRecord start latency %.0f ms (small compared with the lead times).".format(it) }
        }
        val res = Result(events, rows, defaultScores, tunedScores, tunedBaro, tunedMag, tunedFrame, rec, reasons, clock, negHours, excludeStages, outside, sig, sep, "")
        return res.copy(markdown = markdown(trace, res, entrance.size, strict.size))
    }

    private fun peakRate(P: List<TraceRow>, a: Long, b: Long): Double? {
        val w = P.filter { it.tNanos in a..b }; if (w.size < 6) return null
        var best = 0.0; for (i in 5 until w.size) best = max(best, abs((w[i].a - w[i - 5].a) / ((w[i].tNanos - w[i - 5].tNanos) / 1e9))); return best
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

    private fun onsets(trace: SensorTrace, kind: String, make: () -> DoorEventDetector): List<Long> {
        val d = make()
        return trace.rows.filter { it.kind == kind }.flatMap { r -> d.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat())) }
            .filter { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }.map { it.tNanos }
    }

    /** (onset time, confirmed direction or null) for the door-frame detector. */
    private fun frameEvents(trace: SensorTrace, p: MagneticFrameDetector.Params): List<Pair<Long, String?>> {
        val d = MagneticFrameDetector(p); val out = ArrayList<Pair<Long, String?>>()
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
        baro: BarometerDoorDetector.Params, mag: MagneticDoorDetector.Params, frame: MagneticFrameDetector.Params, negHours: Double, alternating: Boolean,
        only: String? = null,
    ): List<ConfigScore> {
        val hasP = trace.rows.any { it.kind == TraceKinds.PRESSURE }; val hasM = trace.rows.any { it.kind == TraceKinds.MAGNETIC }
        val e by lazy { frameEvents(trace, frame) }
        val ft = "dip≥%.1f µT, dir step %+.1f ± %.1f µT (inside = uncertain)".format(frame.dipThresholdUt, frame.directionThresholdUt, frame.directionMarginUt)
        val a = if (only == "E") emptyList() else onsets(trace, TraceKinds.PRESSURE) { BarometerDoorDetector(baro) }
        val b = if (only == "E") emptyList() else onsets(trace, TraceKinds.MAGNETIC) { MagneticDoorDetector(mag) }
        val wifi = trace.of(TraceKinds.WIFI)
        val c = a.filter { t -> val w = wifi.lastOrNull { it.tNanos <= t }; w == null || w.a == 1.0 || t - w.tNanos <= 180 * S }
        val steps = trace.of(TraceKinds.STEP).map { it.tNanos }; val acc = trace.of(TraceKinds.ACCEL)
        val d = b.filter { t ->
            steps.any { it in (t - 10 * S)..(t + 2 * S) } ||
                acc.filter { it.tNanos in (t - 3 * S)..t }.map { it.d }.let { w -> w.size > 5 && w.average().let { m -> sqrt(w.sumOf { (it - m) * (it - m) } / w.size) } > 0.6 }
        }
        val bt = "rate≥%.3f hPa/s, Δ≥%.3f hPa".format(baro.onsetRateHpaPerS, baro.onsetDeltaHpa)
        val mt = "dev≥%.1f µT".format(mag.thresholdUt)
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
        if (only == "E") return listOf(sc("E", "Magnetometer door-frame crossing", hasM, e.map { it.first }, ft, e.toMap()))
        return listOf(
            sc("A", "Barometer only", hasP, a, bt),
            sc("B", "Magnetometer deviation", hasM, b, mt),
            sc("C", "Barometer + home Wi-Fi", hasP, c, bt),
            sc("D", "Magnetometer deviation + motion", hasM, d, "$mt + motion"),
            sc("E", "Magnetometer door-frame crossing", hasM, e.map { it.first }, ft, e.toMap()),
        )
    }

    private fun f1(x: Double?) = x?.let { "%.1f".format(it) } ?: "–"
    private fun f2(x: Double?) = x?.let { "%.2f".format(it) } ?: "–"
    private fun f3(x: Double?) = x?.let { "%.3f".format(it) } ?: "–"

    private fun markdown(trace: SensorTrace, r: Result, nEntrance: Int, nStrict: Int): String = buildString {
        val t0 = trace.startNanos
        fun rel(t: Long?) = t?.let { "%.1f".format((it - t0) / 1e9) } ?: "–"
        appendLine("# Automatic door-sensor feasibility report (v3)")
        appendLine("Device ${trace.metadata["device"]} · position ${trace.metadata["phone_position"]} · duration %.0f s · created ${trace.metadata["created"]}".format(trace.durationSec))
        appendLine()
        appendLine("> **Acoustic-proxy validation.** References are lock melodies found by a narrowband tone detector, not independently verified ground truth. A handful of cycles establishes feasibility, not reliable accuracy.")
        appendLine()
        appendLine("## Recommendation: **${r.recommendation.label}**")
        r.reasons.forEach { appendLine("- $it") }
        if (r.lockSignatureHz.isNotEmpty()) appendLine("- Lock-melody signature (frequencies present in ≥ 80 % of lock melodies): ${r.lockSignatureHz.joinToString(" + ") { "%.0f Hz".format(it) }}.")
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
        appendLine("## Per-cycle comparison (fitted thresholds; lead = seconds the microphone would be on before the lock melody)")
        appendLine("| Stage | # | Expected | Strict | Lock (s) | Keypad (s) | Close (s) | Baro trig | Mag-dev trig | Frame trig | Frame dir | Dip (µT) | Step (µT) | Baro lead | Mag lead | Frame lead | P start→end (hPa) | Peak rate | ΔB (µT) | Steps | Acc SD |")
        appendLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        r.cycles.forEach { c ->
            appendLine("| ${c.stage} | ${c.cycle} | ${c.expectedDirection ?: ""} | ${if (c.strict) "yes" else "no"} | ${rel(c.lockT)} | ${rel(c.keypadT)} | ${rel(c.closeT)} | ${rel(c.baroT)} | ${rel(c.magT)} | ${rel(c.frameT)} | ${c.frameDir ?: "–"} | ${f1(c.frameDepth)} | ${c.frameStep?.let { "%+.1f".format(it) } ?: "–"} | ${f1(c.baroLead)} | ${f1(c.magLead)} | ${f1(c.frameLead)} | ${f3(c.pressureBefore)}→${f3(c.pressureAfter)} | ${f3(c.peakRate)} | ${f1(c.magChange)} | ${c.steps} | ${f2(c.accelStd)} |")
        }
        appendLine()
        appendLine("## Feature separation (strict cycles vs negative activity)")
        r.separation.forEach { appendLine("- $it") }
        appendLine()
        for ((title, sc) in listOf("Fitted thresholds (optimistic)" to r.tunedScores, "Default thresholds" to r.defaultScores)) {
            appendLine("## Configuration comparison — $title")
            appendLine("Negative-activity time: %.1f min (stages: ${(ALL_NEG - r.excludedStages).joinToString()}).".format(r.negativeHours * 60))
            appendLine()
            appendLine("| Config | Thresholds | Strict | Detected (lead ≥ ${LEAD_MIN_S.toInt()} s) | Missed | False act. | False/h | Median lead (s) | Min lead (s) | Lead SD | Direction | Meets criteria |")
            appendLine("|---|---|---|---|---|---|---|---|---|---|---|---|")
            sc.forEach { s -> appendLine("| ${s.config} ${s.label} | ${s.thresholds} | ${s.strictEvents} | ${s.detected} | ${s.missed} | ${s.falseActivations} | %.1f | ${f1(s.medianLead)} | ${f1(s.minLead)} | ${f1(s.leadStd)} | ${s.directionTotal?.let { "${s.directionCorrect}/$it" } ?: "–"} | ${if (!s.available) "n/a" else if (s.reliable) "yes" else "no"} |".format(s.falsePerHour)) }
            appendLine()
        }
        val unc = r.cycles.filter { it.stage == "ENTRANCE_CYCLES" && !it.strict }
        if (unc.isNotEmpty()) { appendLine("## Uncertain entrance cycles (excluded)"); unc.forEach { appendLine("- cycle ${it.cycle}: lock ${rel(it.lockT)} conf ${f2(it.lockConf)}") } }
    }
}
