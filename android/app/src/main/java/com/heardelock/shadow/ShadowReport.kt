package com.heardelock.shadow

import com.heardelock.shadow.ShadowRow.Kind
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Summarises a shadow log (pure Kotlin). Lead times are computed ONLY against LOCK_MELODY rows, which exist only when
 * the production microphone captured audio; every other trigger is reported with its acoustic status
 * ("lock melody followed", "audio captured, no lock melody", "NO ACOUSTIC REFERENCE — microphone off").
 */
object ShadowReport {
    private const val S = 1_000_000_000L
    const val LEAD_MIN_S = 1.0
    const val LEAD_MAX_S = 20.0
    const val MANUAL_LOOKBACK_S = 90.0

    data class Lead(val melodyT: Long, val existingLead: Double?, val shadowLead: Double?, val shadowDir: String?, val combinedLead: Double?, val combinedSource: String?)

    /** One user-annotated crossing and what fired between the previous annotation (or [MANUAL_LOOKBACK_S]) and the note. */
    data class Annotated(val note: ShadowRow, val existing: ShadowRow?, val shadow: List<ShadowRow>, val rejected: List<ShadowRow>) {
        val shadowDir get() = shadow.firstOrNull()?.direction
        val combined get() = existing != null || shadow.isNotEmpty()
    }

    data class Summary(
        val shadowHours: Double, val ordinaryHours: Double,
        val existing: Int, val shadowCrossings: Int, val shadowRejected: Int, val combined: Int, val combinedExtra: Int,
        val ordinaryExisting: Int, val ordinaryShadow: Int, val ordinaryCombined: Int,
        val leads: List<Lead>, val shadowNoReference: Int, val shadowAudioNoMelody: Int, val markdown: String,
        val annotated: List<Annotated> = emptyList(), val excludedMelodies: List<ShadowRow> = emptyList(), val shadowPartialAudio: Int = 0,
    )

    private fun intervals(rows: List<ShadowRow>, open: Kind, close: Set<Kind>, end: Long): List<Pair<Long, Long>> {
        val out = ArrayList<Pair<Long, Long>>(); var start: Long? = null
        for (r in rows) {
            if (r.kind == open && start == null) start = r.tNanos
            else if (r.kind in close && start != null) { out += start to r.tNanos; start = null }
        }
        start?.let { out += it to end }
        return out
    }

    fun summarize(all: List<ShadowRow>): Summary {
        val rows = all.sortedBy { it.tNanos }
        val end = rows.lastOrNull()?.tNanos ?: 0L
        val shadowOn = intervals(rows, Kind.SHADOW_START, setOf(Kind.SHADOW_STOP), end)
        val ordinary = intervals(rows, Kind.ORDINARY_START, setOf(Kind.ORDINARY_END, Kind.SHADOW_STOP), end)
        fun inOrd(t: Long) = ordinary.any { t in it.first..it.second }
        val audio = rows.filter { it.kind == Kind.AUDIO_ANALYSED && it.endNanos != null }.map { it.tNanos to it.endNanos!! }
        // LOCK_MELODY rows are re-checked against the current lock rule (older logs used the signature check only)
        val (melodies, excludedMel) = rows.filter { it.kind == Kind.LOCK_MELODY }.partition { r ->
            ShadowAudioReference.parseDescribe(r.detail)?.let { (n, f) -> ShadowAudioReference.isLockNoteSet(n, f) } ?: true
        }
        val existing = rows.filter { it.kind == Kind.EXISTING_TRIGGER }
        val shadow = rows.filter { it.kind == Kind.SHADOW_CROSSING }
        val rejected = rows.filter { it.kind == Kind.SHADOW_REJECTED }
        val combined = rows.filter { it.kind == Kind.COMBINED_TRIGGER }
        fun h(iv: List<Pair<Long, Long>>) = iv.sumOf { (it.second - it.first).toDouble() } / S / 3600

        fun window(l: Long) = (l - (LEAD_MAX_S * S).toLong())..(l - (LEAD_MIN_S * S).toLong())
        val leads = melodies.map { m ->
            val w = window(m.tNanos)
            val e = existing.firstOrNull { it.tNanos in w }; val f = shadow.firstOrNull { it.tNanos in w }; val c = combined.firstOrNull { it.tNanos in w }
            Lead(m.tNanos, e?.let { (m.tNanos - it.tNanos) / 1e9 }, f?.let { (m.tNanos - it.tNanos) / 1e9 }, f?.direction,
                c?.let { (m.tNanos - it.tNanos) / 1e9 }, c?.combined)
        }
        fun acoustic(t: Long): String {
            val mel = melodies.firstOrNull { it.tNanos - t in (LEAD_MIN_S * S).toLong()..(LEAD_MAX_S * S).toLong() }
            if (mel != null) return "lock melody followed, lead %.1f s".format((mel.tNanos - t) / 1e9)
            val w0 = t + (LEAD_MIN_S * S).toLong(); val w1 = t + (LEAD_MAX_S * S).toLong()
            val over = audio.filter { (a, b) -> a <= w1 && b >= w0 }
            if (over.isEmpty()) return "NO ACOUSTIC REFERENCE (microphone off)"
            val covered = over.sumOf { (a, b) -> (minOf(b, w1) - maxOf(a, w0)).coerceAtLeast(0L) } / 1e9
            return if (covered >= LEAD_MAX_S - LEAD_MIN_S - 0.5) "audio captured, no lock melody detected within ${LEAD_MAX_S.toInt()} s (the detector can miss weak melodies)"
                   else "PARTIAL audio (%.0f of %.0f s after the trigger captured), no lock melody detected in it".format(Locale.US, covered, LEAD_MAX_S - LEAD_MIN_S)
        }
        val shadowStatus = shadow.map { it to acoustic(it.tNanos) }

        val t0 = rows.firstOrNull()?.tNanos ?: 0L
        val wall = SimpleDateFormat("HH:mm:ss", Locale.US)
        fun ts(r: ShadowRow) = wall.format(Date(r.wallMs))
        fun f1(x: Double?) = x?.let { "%.1f".format(Locale.US, it) } ?: "–"
        fun perH(n: Int, hours: Double) = if (hours > 0) "%.1f/h".format(Locale.US, n / hours) else "–"
        val shadowH = h(shadowOn); val ordH = h(ordinary)
        val ordE = existing.count { inOrd(it.tNanos) }; val ordF = shadow.count { inOrd(it.tNanos) }; val ordC = combined.count { inOrd(it.tNanos) }
        // activations outside ordinary periods that no crossing note followed within MANUAL_LOOKBACK_S (only meaningful when every real crossing was noted)
        val notes = rows.filter { it.kind == Kind.MANUAL_CROSSING }.map { it.tNanos }
        fun unnoted(t: Long) = !inOrd(t) && notes.none { it - t in 0..(MANUAL_LOOKBACK_S * S).toLong() }
        val unE = existing.count { unnoted(it.tNanos) }; val unF = shadow.count { unnoted(it.tNanos) }; val unC = combined.count { unnoted(it.tNanos) }
        val params = rows.lastOrNull { it.kind == Kind.SHADOW_START }?.detail ?: "–"
        val manual = rows.filter { it.kind == Kind.MANUAL_CROSSING }
        val annotated = manual.mapIndexed { i, m ->
            val from = maxOf(m.tNanos - (MANUAL_LOOKBACK_S * S).toLong(), if (i > 0) manual[i - 1].tNanos + 1 else Long.MIN_VALUE)
            val w = from..m.tNanos
            Annotated(m, existing.firstOrNull { it.tNanos in w }, shadow.filter { it.tNanos in w }, rejected.filter { it.tNanos in w })
        }

        val md = buildString {
            appendLine("# HearDeLock shadow-mode report (EXPERIMENTAL)")
            appendLine("The shadow detector never started the microphone and never changed events. \"Existing\" = the production trigger;")
            appendLine("\"Shadow\" = the experimental step-crossing detector; \"Combined\" = hypothetical E ∪ F (one activation per 15 s).")
            appendLine("Lead times use ONLY lock melodies found in audio the production microphone actually captured.")
            appendLine("\"No lock melody detected\" does NOT mean the door did not lock: the strict detector misses weak melodies (2026-12-06 test: 7 of 15).")
            appendLine()
            appendLine("- Settings: $params")
            appendLine("- Shadow logging time: %.2f h; user-marked ordinary-activity time: %.2f h".format(Locale.US, shadowH, ordH))
            appendLine("- Existing detector activations: ${existing.size}")
            appendLine("- Shadow crossings: ${shadow.size} (OUT ${shadow.count { it.direction == "OUT" }}, IN ${shadow.count { it.direction == "IN" }}, UNCERTAIN ${shadow.count { it.direction != "OUT" && it.direction != "IN" }}); rejected candidates: ${rejected.size}")
            appendLine("- Hypothetical combined activations: ${combined.size} (from existing ${combined.count { it.combined == "E" }}, EXTRA from shadow only ${combined.count { it.combined == "F" }})")
            appendLine()
            appendLine("## False activations during user-marked ordinary activity (no door crossings)")
            if (ordinary.isEmpty()) appendLine("No ordinary-activity period was marked, so false activations cannot be separated from real crossings.")
            else {
                appendLine("| Trigger | Activations | Rate |")
                appendLine("|---|---|---|")
                appendLine("| Existing detector (real microphone starts) | $ordE | ${perH(ordE, ordH)} |")
                appendLine("| Shadow detector (hypothetical) | $ordF | ${perH(ordF, ordH)} |")
                appendLine("| Combined E ∪ F (hypothetical) | $ordC | ${perH(ordC, ordH)} |")
            }
            if (notes.isNotEmpty()) {
                appendLine()
                appendLine("Outside ordinary periods, activations NOT followed by a crossing note within ${MANUAL_LOOKBACK_S.toInt()} s " +
                    "(false only if every real crossing was noted): existing $unE, shadow $unF, combined $unC.")
            }
            appendLine()
            appendLine("## Lock melodies in captured audio (acoustic reference exists)")
            if (leads.isEmpty()) appendLine("None. (Audio is only available while the production trigger had the microphone on.)")
            else {
                appendLine("| Melody time | Existing lead (s) | Shadow lead (s) | Shadow direction | Combined lead (s) | Combined source | Tones |")
                appendLine("|---|---|---|---|---|---|---|")
                leads.forEach { l ->
                    val r = melodies.first { it.tNanos == l.melodyT }
                    appendLine("| ${ts(r)} | ${f1(l.existingLead)} | ${l.shadowLead?.let { f1(it) } ?: "did not fire"} | ${l.shadowDir ?: "–"} | ${f1(l.combinedLead)} | ${l.combinedSource ?: "–"} | ${r.detail.removePrefix("lock-melody candidate: ")} |")
                }
            }
            val tones = rows.filter { it.kind == Kind.TONE_GROUP }
            if (tones.isNotEmpty()) {
                appendLine()
                appendLine("Other tone groups in captured audio (diagnostic only; NOT lock references): ${tones.size}")
                tones.forEach { appendLine("- ${ts(it)} conf ${it.confidence?.let { c -> "%.2f".format(Locale.US, c) } ?: "–"}: ${it.detail}") }
            }
            if (excludedMel.isNotEmpty()) {
                appendLine()
                appendLine("Tone groups logged as lock melodies but NOT accepted by the current lock rule (not used as references):")
                excludedMel.forEach { appendLine("- ${ts(it)}: ${it.detail}") }
            }
            appendLine()
            appendLine("## Shadow crossings")
            if (shadow.isEmpty()) appendLine("None.")
            else {
                appendLine("| Time | Dir | Dip (µT) | Rebound (µT) | Step (µT) | Score | Existing also fired | Combined | Activity | Acoustic status |")
                appendLine("|---|---|---|---|---|---|---|---|---|---|")
                shadowStatus.forEach { (r, st) ->
                    appendLine("| ${ts(r)} | ${r.direction} | ${f1(r.dipUt)} | ${f1(r.reboundUt)} | ${r.stepUt?.let { "%+.1f".format(Locale.US, it) } ?: "–"} | ${r.confidence?.let { "%.2f".format(Locale.US, it) } ?: "–"} | ${if (r.existingFired == true) "yes" else "no"} | ${r.combined ?: "–"} | ${r.activity ?: "–"} | $st |")
                }
            }
            appendLine()
            appendLine("## Existing detector activations")
            if (existing.isEmpty()) appendLine("None.")
            else existing.forEach { r -> appendLine("- ${ts(r)}: ${acoustic(r.tNanos)}; shadow ${if (shadow.any { it.tNanos - r.tNanos in 0..(10 * S) }) "also fired" else "did not fire"} within 10 s; ${r.activity ?: ""}") }
            if (annotated.isNotEmpty()) {
                appendLine()
                appendLine("## User-annotated crossings (approximate times; not acoustic references)")
                appendLine("Each note is matched with what fired after the previous note (at most ${MANUAL_LOOKBACK_S.toInt()} s before it).")
                appendLine("| Direction | Notes | Existing fired | Shadow fired (correct dir / UNCERTAIN / wrong) | Combined fired |")
                appendLine("|---|---|---|---|---|")
                for (dir in listOf("OUT", "IN")) {
                    val a = annotated.filter { it.note.direction == dir }
                    if (a.isEmpty()) continue
                    appendLine("| $dir | ${a.size} | ${a.count { it.existing != null }} | ${a.count { it.shadow.isNotEmpty() }} " +
                        "(${a.count { it.shadowDir == dir }} / ${a.count { it.shadow.isNotEmpty() && it.shadowDir != "OUT" && it.shadowDir != "IN" }} / " +
                        "${a.count { it.shadow.isNotEmpty() && (it.shadowDir == "OUT" || it.shadowDir == "IN") && it.shadowDir != dir }}) | ${a.count { it.combined }} |")
                }
                annotated.forEach { a ->
                    val m = a.note
                    fun ago(r: ShadowRow) = "%.0f s before the note".format(Locale.US, (m.tNanos - r.tNanos) / 1e9)
                    appendLine("- ${ts(m)} ${m.direction}: existing ${a.existing?.let { "fired ${ago(it)}" } ?: "did not fire"}; " +
                        "shadow ${if (a.shadow.isEmpty()) "did not fire" else a.shadow.joinToString(", ") { "fired ${it.direction} ${ago(it)}" }}" +
                        (if (a.shadow.isEmpty() && a.rejected.isNotEmpty()) "; rejected: " + a.rejected.joinToString(", ") { "${it.detail} (dip ${f1(it.dipUt)} µT, ${ago(it)})" } else ""))
                }
            }
            appendLine()
            appendLine("## All shadow candidates (crossings and rejected)")
            (shadow + rejected).sortedBy { it.tNanos }.forEach { r ->
                appendLine("- ${ts(r)} +%.1f s: %s dip %s µT (%s s), step %s, last %s, rebound %s, score %s — %s; %s".format(Locale.US, (r.tNanos - t0) / 1e9,
                    if (r.kind == Kind.SHADOW_CROSSING) "CROSSING ${r.direction}" else "rejected", f1(r.dipUt), r.dipSec?.let { "%.2f".format(Locale.US, it) } ?: "–",
                    r.stepUt?.let { "%+.1f".format(Locale.US, it) } ?: "–", r.lastUt?.let { "%+.1f".format(Locale.US, it) } ?: "–", f1(r.reboundUt),
                    r.confidence?.let { "%.2f".format(Locale.US, it) } ?: "–", r.detail, r.activity ?: ""))
            }
        }
        return Summary(shadowH, ordH, existing.size, shadow.size, rejected.size, combined.size, combined.count { it.combined == "F" }, ordE, ordF, ordC,
            leads, shadowStatus.count { it.second.startsWith("NO ACOUSTIC") }, shadowStatus.count { it.second.startsWith("audio captured") }, md,
            annotated, excludedMel, shadowStatus.count { it.second.startsWith("PARTIAL") })
    }
}
