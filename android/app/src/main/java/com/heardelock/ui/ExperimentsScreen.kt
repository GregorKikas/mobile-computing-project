package com.heardelock.ui

import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.WavIO
import com.heardelock.data.EffectiveClip
import com.heardelock.experiment.ExperimentAssets
import com.heardelock.experiment.ExperimentBenchmark
import com.heardelock.experiment.LatencyStats
import com.heardelock.experiment.ModelBenchmark
import com.heardelock.experiment.SessionReplay
import com.heardelock.ml.ModelStatus
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

/** Experiments / model evaluation: sensor, audio and classification visualisations, evaluation, FP32 vs INT8, benchmark. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ExperimentsScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val results = remember { ExperimentAssets.results(ctx) }
    // A benchmark saved on this phone is shown only if it measured the packaged run (older results, e.g. bin1, are ignored);
    // otherwise the packaged, measured Pixel benchmark of these models is shown.
    val packagedBench = remember { ExperimentAssets.packagedBenchmark(ctx) }
    var bench by remember { mutableStateOf(ExperimentBenchmark.load(ctx)?.takeIf { it.run != null && it.run == results?.run } ?: packagedBench) }
    var benchRunning by remember { mutableStateOf(false) }
    var benchMsg by remember { mutableStateOf<String?>(null) }

    ScreenColumn {
        BodyNote("Every number below comes from the evaluation files or from measurements on a phone. This screen uses its own " +
            "packaged copy of the evaluated models; it never changes monitoring.")
        if (results == null) InfoNote("No experiment results are packaged in this build (run ml export_experiment.py and rebuild). Metrics: not yet available.",
            Tone.Error, Icons.Filled.Warning)

        SectionCard("A. Sensor: magnetic field and crossing decisions (live)", icon = AppIcons.Sensor) {
            BodyNote("Starts the magnetometer only (no microphone) and runs the production crossing detector (dip detector + level-change " +
                "detector, current thresholds) on live data.")
            LiveCrossingView(technical = true)
        }
        AudioCards(results?.threshold)

        SectionCard("D. Model evaluation — full final test", icon = AppIcons.Chart) {
            if (results == null) BodyNote("not yet available") else {
                StatusRow("Run / model", "${results.run} · ${results.selectedModel}")
                StatusRow("Split", results.splitType)
                StatusRow("Test recordings", results.testRecordings)
                StatusRow("Decision rule", "p(lock) ≥ %.2f in %d consecutive window(s)".format(Locale.US, results.threshold, results.consecutive))
                if (results.cv.isNotEmpty()) {
                    SubHeading("Model selection (cross-validation, grouped by recording)")
                    results.cv.forEach { (k, p, f) -> StatusRow("$k ($p params)", "CV macro-F1 %.3f".format(Locale.US, f)) }
                }
                results.selectionNote?.let { StatusRow("Selection", it) }
                val w = results.window.getValue("fp32")
                CardDivider()
                SubHeading("FP32, window level (${w.nLock} lock / ${w.nNotLock} not_lock windows)")
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MetricTile("Accuracy", fmtNum(w.accuracy), Modifier.weight(1f))
                    MetricTile("Precision", fmtNum(w.precision), Modifier.weight(1f))
                    MetricTile("Recall", fmtNum(w.recall), Modifier.weight(1f))
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MetricTile("F1 (lock)", fmtNum(w.f1), Modifier.weight(1f))
                    MetricTile("Macro-F1", fmtNum(w.macroF1), Modifier.weight(1f))
                }
                ConfusionMatrixView(w.cm)
                StatusRow("False positives / negatives", "${w.falsePositives} / ${w.falseNegatives}")
                BodyNote("False positive = an incorrect lock alert (another sound taken for the lock); false negative = a missed locking sound. " +
                    "Precision = share of lock decisions that were right; recall = share of lock windows that were found.")
                if (w.bySubtype.isNotEmpty()) StatusRow("FP by negative source", w.bySubtype.entries.joinToString(" · ") { "${it.key} ${it.value.second}/${it.value.first}" })
                val s = results.session.getValue("fp32")
                CardDivider()
                SubHeading("FP32, complete sessions (stop after lock, 180 s timeout)")
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MetricTile("Locks detected", "${s.detected}/${s.positives}", Modifier.weight(1f), "missed ${s.missed} · false early ${s.falseEarly}", Tone.Success)
                    MetricTile("Median delay", "${fmtNum(s.delayMedianS)} s", Modifier.weight(1f), "max ${fmtNum(s.delayMaxS)} s from melody start")
                }
                StatusRow("Negative recordings with a false event", "${s.negativesWithFalseEvent}/${s.negatives}")
                s.falseLockEvents?.let { n -> StatusRow("False lock events", "$n in " + (s.negativeAudioS?.let { "%.1f min".format(Locale.US, it / 60) } ?: "–") + " of negative audio") }
                StatusRow("False alarms per hour", (s.falseAlarmsPerHour?.let { fmtNum(it) } ?: "–") + (s.falseAlarmNote?.let { " ($it)" } ?: ""))
            }
        }

        SectionCard("E. Optimisation: FP32 vs INT8 (post-training quantisation)", icon = AppIcons.Chip) {
            if (results == null) BodyNote("not yet available") else {
                val f = results.window.getValue("fp32"); val i = results.window.getValue("int8")
                CompareBars("Model size (KiB)", results.sizeBytes["fp32"]!! / 1024.0, results.sizeBytes["int8"]!! / 1024.0, " KiB", higherIsBetter = false)
                results.sizeReductionPercent?.let { BodyNote("Size reduction: %.1f %%".format(Locale.US, it)) }
                CompareBars("Accuracy (full final test windows)", f.accuracy, i.accuracy)
                CompareBars("Precision (lock)", f.precision, i.precision)
                CompareBars("Recall (lock)", f.recall, i.recall)
                CompareBars("F1 (lock)", f.f1, i.f1)
                SubHeading("Confusion matrices (full final test)")
                BodyNote("FP32"); ConfusionMatrixView(f.cm)
                BodyNote("INT8"); ConfusionMatrixView(i.cm)
                results.host["fp32"]?.modelMedianMs?.let {
                    CompareBars("Desktop (host) model latency, median (ms) — NOT phone", results.host["fp32"]?.modelMedianMs, results.host["int8"]?.modelMedianMs, " ms", false)
                }
                BodyNote("Phone latency: see F. On-device model benchmark.")
            }
        }

        SectionCard("F. On-device model benchmark", icon = AppIcons.Chip) {
            val b = bench
            if (b == null) BodyNote("Pixel latency: not yet measured for these models — run the benchmark.") else {
                val packaged = b === packagedBench
                val thisDevice = "${Build.MANUFACTURER} ${Build.MODEL}"
                StatusPill(if (packaged) "Packaged measurement · ${b.device}" else "Measured on this phone · ${b.device}", if (packaged) Tone.Info else Tone.Success)
                if (packaged && !b.device.contains(Build.MODEL, ignoreCase = true))
                    InfoNote("These numbers were measured on ${b.device}, not on this phone ($thisDevice). Run the benchmark to measure this phone.", Tone.Info, Icons.Filled.Info)
                StatusRow("Device / time", "${b.device} · ${b.timestamp}")
                StatusRow("Models", b.run ?: "–")
                StatusRow("Runs", "${b.threads} threads, ${b.warmup} warm-up + ${b.models.values.first().inference.runs} timed runs per model")
                b.subset?.let { StatusRow("Input windows", "${it.windows} identical windows (${it.lock} lock / ${it.notLock} not_lock)") }
                val fp = b.models["fp32"]; val i8 = b.models["int8"]
                fun lat(m: ModelBenchmark?, pick: (ModelBenchmark) -> LatencyStats) = m?.let { pick(it) }?.let { "%.2f / %.2f ms".format(Locale.US, it.medianMs, it.p95Ms) } ?: "–"
                StatusRow("Inference median / p95 — INT8", lat(i8) { it.inference })
                StatusRow("Inference median / p95 — FP32", lat(fp) { it.inference })
                StatusRow("Preprocessing (log-mel) — INT8 run", lat(i8) { it.preprocessing })
                CompareBars("Inference median (ms)", fp?.inference?.medianMs, i8?.inference?.medianMs, " ms", false)
                CompareBars("Total: preprocessing + inference, median (ms)", fp?.total?.medianMs, i8?.total?.medianMs, " ms", false)
                CompareBars("Model size (KiB)", fp?.sizeBytes?.let { it / 1024.0 }, i8?.sizeBytes?.let { it / 1024.0 }, " KiB", false)
                b.agreement?.let { (a, n) -> StatusRow("FP32 vs INT8 decisions", if (a == n) "agree on all $n benchmark windows" else "agree on $a of $n benchmark windows") }
                StatusRow("max |p(lock) − Python|", "FP32 ${fmtNum(fp?.maxAbsDiffVsPython)}, INT8 ${fmtNum(i8?.maxAbsDiffVsPython)}")
            }
            SecondaryButton(if (benchRunning) "Running…" else "Run benchmark on this phone (FP32 vs INT8)", modifier = Modifier.fillMaxWidth(),
                enabled = !benchRunning && results != null, onClick = {
                    benchRunning = true; benchMsg = "Benchmark running (FP32 and INT8)…"
                    scope.launch {
                        val r = withContext(Dispatchers.Default) { ExperimentBenchmark.run(ctx) }
                        if (r != null) { val f2 = withContext(Dispatchers.IO) { ExperimentBenchmark.save(ctx, r) }; bench = r; benchMsg = "Saved ${f2.name} (exports folder)" }
                        else benchMsg = "Benchmark unavailable: experiment models or test windows are missing in this build"
                        benchRunning = false
                    }
                })
            benchMsg?.let { BodyNote(it) }
        }
    }
}

/** B + C. A recording's waveform / spectrogram and its streaming lock / not_lock classification. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AudioCards(threshold: Float?) {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val clips by app.dataset.clips.collectAsStateWithLifecycle()
    val annotations by app.dataset.annotations.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    var selected by remember { mutableStateOf<EffectiveClip?>(null) }
    var samples by remember { mutableStateOf<ShortArray?>(null) }
    var variant by remember { mutableStateOf("fp32") }
    var replay by remember { mutableStateOf<SessionReplay.Result?>(null) }
    var replayMsg by remember { mutableStateOf<String?>(null) }
    val list = remember(clips, annotations) { clips.sortedByDescending { it.timestampMs }.map { EffectiveClip.of(it, annotations[it.filename]) } }

    SectionCard("B. Audio: waveform and log-mel spectrogram", icon = AppIcons.Mic) {
        if (list.isEmpty()) BodyNote("No recordings on this phone yet (Collect tab).")
        else BodyNote("Choose a recording:")
        ChoiceChips(list.take(24).map { e -> e.meta.id to "${e.binary} %.0fs %s".format(Locale.US, e.meta.durationS, fmtTime(e.meta.timestampMs).substring(11, 16)) },
            selected?.meta?.id, { id ->
                val e = list.first { it.meta.id == id }
                selected = e; replay = null; replayMsg = null
                scope.launch { samples = withContext(Dispatchers.IO) { WavIO.read(app.dataset.fileOf(e.meta)).samples } }
            })
        val s = samples; val e = selected
        if (s != null && e != null) {
            StatusRow("Expected label", "${e.binary}" + (e.subtype?.let { " ($it)" } ?: "") + " · original '${e.meta.label}'" +
                (e.melody?.let { " · melody %.2f–%.2f s".format(Locale.US, it.first, it.second) } ?: ""))
            WaveformView(s, highlight = e.melody)
            SpectrogramView(s)
        }
    }
    SectionCard("C. Binary classification: lock vs not_lock over time", icon = AppIcons.Chart) {
        val s = samples; val e = selected
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ChoiceChips(ExperimentAssets.VARIANTS.map { it to it.uppercase() }, variant, { variant = it; replay = null })
            SecondaryButton("Classify selected recording", enabled = s != null, onClick = {
                replayMsg = "Classifying…"
                scope.launch {
                    val clf = withContext(Dispatchers.IO) { ExperimentAssets.classifier(ctx, variant) }
                    if (clf.status !is ModelStatus.Loaded) { replay = null; replayMsg = "UNAVAILABLE: no ${variant.uppercase()} experiment model in this build (${clf.status.text})"; return@launch }
                    val r = withContext(Dispatchers.Default) { SessionReplay.run(s!!, clf) }
                    replay = r
                    replayMsg = if (r == null) "UNAVAILABLE: classification failed" else null
                }
            })
        }
        if (s == null) BodyNote("Select a recording in B first.")
        replayMsg?.let { InfoNote(it, if (it.startsWith("UNAVAILABLE")) Tone.Error else Tone.Info) }
        val r = replay
        if (r != null && s != null && e != null) {
            val dur = s.size.toDouble() / AudioConfig.SAMPLE_RATE
            val th = threshold ?: 0.5f
            ProbabilityTimeline(r.starts, r.pLock, th, dur, e.melody, r.events.map { it.decisionSec })
            val first = r.events.firstOrNull()
            StatusRow("Windows", "${r.starts.size} × 1 s every 0.5 s · mean inference %.2f ms".format(Locale.US, r.inferenceMs / r.starts.size.coerceAtLeast(1)))
            StatusRow("max p(lock) / min p(not_lock)", "%.3f / %.3f".format(Locale.US, r.pLock.maxOrNull() ?: 0f, 1f - (r.pLock.maxOrNull() ?: 0f)))
            StatusRow("Lock events", if (r.events.isEmpty()) "none (would end at the timeout as 'not detected')" else r.events.joinToString { "%.1f s".format(Locale.US, it.decisionSec) })
            val (outcome, tone) = when {
                first == null && e.binary == AudioConfig.LOCK -> "MISSED (no lock event)" to Tone.Error
                first == null -> "correct: no lock event" to Tone.Success
                e.binary != AudioConfig.LOCK -> "FALSE lock event at %.1f s".format(Locale.US, first.decisionSec) to Tone.Error
                e.melody == null -> "lock event at %.1f s (melody not annotated: delay unknown)".format(Locale.US, first.decisionSec) to Tone.Info
                first.decisionSec < e.melody.first -> "FALSE EARLY event at %.1f s (before the melody)".format(Locale.US, first.decisionSec) to Tone.Warning
                else -> "detected; delay %.2f s after the melody start".format(Locale.US, first.decisionSec - e.melody.first) to Tone.Success
            }
            Row { BodyNote("Outcome  "); StatusPill(outcome, tone) }
            BodyNote("Recordings used for training/evaluation give optimistic results here; held-out results are in section D.")
        }
    }
}
