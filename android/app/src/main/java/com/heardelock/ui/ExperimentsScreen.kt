package com.heardelock.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.WavIO
import com.heardelock.data.EffectiveClip
import com.heardelock.experiment.DeviceBenchmark
import com.heardelock.experiment.ExperimentAssets
import com.heardelock.experiment.ExperimentBenchmark
import com.heardelock.experiment.SessionReplay
import com.heardelock.ml.ModelStatus
import com.heardelock.sensors.CombinedCrossingDetector
import com.heardelock.sensors.DoorSensorEventType
import com.heardelock.sensors.SensorHub
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

private val NotMeasured = Color.Gray

/** Experiments / model evaluation: sensor, audio and classification visualisations, evaluation and FP32 vs INT8. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ExperimentsScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val scope = rememberCoroutineScope()
    val results = remember { ExperimentAssets.results(ctx) }
    var bench by remember { mutableStateOf(ExperimentBenchmark.load(ctx)) }
    var benchRunning by remember { mutableStateOf(false) }
    var benchMsg by remember { mutableStateOf<String?>(null) }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Experiments & model evaluation", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Every number below comes from the actual evaluation files or from measurements on this phone. " +
            "The evaluation models here are EXPERIMENTAL and are not used for normal monitoring.", style = MaterialTheme.typography.bodySmall)
        if (results == null) Text("No experiment results are packaged in this build (run ml export_experiment.py and rebuild). " +
            "Metrics: not yet available.", color = Color(0xFFC62828))

        SensorDemoCard()
        AudioCards(results?.threshold)

        SectionCard("D. Model evaluation (held-out test set)") {
            if (results == null) Text("not yet available", color = NotMeasured) else {
                StatusRow("Run / model", "${results.run} · ${results.selectedModel}")
                StatusRow("Split", results.splitType)
                StatusRow("Test recordings", results.testRecordings)
                StatusRow("Decision rule", "p(lock) ≥ %.2f in %d consecutive window(s)".format(Locale.US, results.threshold, results.consecutive))
                Text("Model selection (cross-validation, grouped by recording):", style = MaterialTheme.typography.bodySmall)
                results.cv.forEach { (k, p, f) -> StatusRow("  $k ($p params)", "CV macro-F1 %.3f".format(Locale.US, f)) }
                val w = results.window.getValue("fp32")
                Text("FP32, window level (${w.nLock} lock / ${w.nNotLock} not_lock windows):", fontWeight = FontWeight.SemiBold)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    listOf("accuracy" to w.accuracy, "precision" to w.precision, "recall" to w.recall, "F1" to w.f1, "macro-F1" to w.macroF1)
                        .forEach { (k, v) -> Text("$k ${fmtNum(v)}") }
                }
                ConfusionMatrixView(w.cm)
                StatusRow("False positives / negatives", "${w.falsePositives} / ${w.falseNegatives}")
                if (w.bySubtype.isNotEmpty()) StatusRow("FP by negative source", w.bySubtype.entries.joinToString(" · ") { "${it.key} ${it.value.second}/${it.value.first}" })
                val s = results.session.getValue("fp32")
                Text("FP32, complete sessions (stop after lock, 180 s timeout):", fontWeight = FontWeight.SemiBold)
                StatusRow("Lock recordings detected", "${s.detected}/${s.positives} (missed ${s.missed}, false early ${s.falseEarly})")
                StatusRow("Detection delay (median / max)", "${fmtNum(s.delayMedianS)} / ${fmtNum(s.delayMaxS)} s from melody start")
                StatusRow("Negative recordings with a false event", "${s.negativesWithFalseEvent}/${s.negatives}")
                StatusRow("False alarms per hour", (s.falseAlarmsPerHour?.let { fmtNum(it) } ?: "–") + (s.falseAlarmNote?.let { " ($it)" } ?: ""))
            }
        }

        SectionCard("E. Optimisation: FP32 vs INT8 (post-training quantisation)") {
            if (results == null) Text("not yet available", color = NotMeasured) else {
                val f = results.window.getValue("fp32"); val i = results.window.getValue("int8")
                CompareBars("Model size (KiB)", results.sizeBytes["fp32"]!! / 1024.0, results.sizeBytes["int8"]!! / 1024.0, " KiB", higherIsBetter = false)
                results.sizeReductionPercent?.let { Text("Size reduction: %.1f %%".format(Locale.US, it), style = MaterialTheme.typography.labelSmall) }
                CompareBars("Accuracy (held-out windows)", f.accuracy, i.accuracy)
                CompareBars("Precision (lock)", f.precision, i.precision)
                CompareBars("Recall (lock)", f.recall, i.recall)
                CompareBars("F1 (lock)", f.f1, i.f1)
                Text("Confusion matrices — FP32:", style = MaterialTheme.typography.bodySmall); ConfusionMatrixView(f.cm)
                Text("INT8:", style = MaterialTheme.typography.bodySmall); ConfusionMatrixView(i.cm)
                val b = bench
                CompareBars("Pixel inference latency, median (ms)", b?.models?.get("fp32")?.inference?.medianMs, b?.models?.get("int8")?.inference?.medianMs, " ms", false)
                CompareBars("Pixel inference latency, p95 (ms)", b?.models?.get("fp32")?.inference?.p95Ms, b?.models?.get("int8")?.inference?.p95Ms, " ms", false)
                CompareBars("Pixel preprocessing + inference, median (ms)", b?.models?.get("fp32")?.total?.medianMs, b?.models?.get("int8")?.total?.medianMs, " ms", false)
                CompareBars("Desktop (host) model latency, median (ms) — NOT phone", results.host["fp32"]?.modelMedianMs, results.host["int8"]?.modelMedianMs, " ms", false)
                Text(b?.let { "On-device benchmark: ${it.device}, ${it.timestamp}, ${it.threads} threads, ${it.warmup} warm-up runs, " +
                    "${it.models.values.first().inference.runs} timed runs per model on ${it.models.values.first().windows} identical test windows; " +
                    "max |p(lock) − Python| FP32 ${fmtNum(it.models["fp32"]?.maxAbsDiffVsPython)}, INT8 ${fmtNum(it.models["int8"]?.maxAbsDiffVsPython)}" }
                    ?: "Pixel latency: not yet measured on this phone — run the benchmark.", style = MaterialTheme.typography.labelSmall)
                Button(enabled = !benchRunning, onClick = {
                    benchRunning = true; benchMsg = "Benchmark running (FP32 and INT8)…"
                    scope.launch {
                        val r = withContext(Dispatchers.Default) { ExperimentBenchmark.run(ctx) }
                        if (r != null) { val f2 = withContext(Dispatchers.IO) { ExperimentBenchmark.save(ctx, r) }; bench = r; benchMsg = "Saved ${f2.name} (exports folder)" }
                        else benchMsg = "Benchmark unavailable: experiment models or test windows are missing in this build"
                        benchRunning = false
                    }
                }) { Text(if (benchRunning) "Running…" else "Run on-device benchmark (FP32 vs INT8)") }
                benchMsg?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

/** A. Live magnetometer demonstration: |B| and the decisions of both crossing detectors (no microphone). */
@Composable
private fun SensorDemoCard() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    var running by remember { mutableStateOf(false) }
    val points = remember { mutableStateListOf<Pair<Double, Double>>() }
    val events = remember { mutableStateListOf<Triple<Double, String, Color>>() }
    SectionCard("A. Sensor: magnetic field and crossing decisions (live)") {
        Text("Starts the magnetometer only (no microphone) and runs the production crossing detector " +
            "(dip detector + level-change detector, current thresholds) on live data.", style = MaterialTheme.typography.bodySmall)
        if (running) DisposableEffect(Unit) {
            val hub = SensorHub(ctx, "experiments")
            val det = CombinedCrossingDetector(settings.frame)
            var t0 = 0L
            hub.register(hub.magnetic, SensorHub.PERIOD_20HZ_US) { e ->
                if (t0 == 0L) t0 = e.timestamp
                val t = (e.timestamp - t0) / 1e9
                val m = Math.sqrt((e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble())
                points += t to m
                while (points.size > 1200) points.removeAt(0)
                for (ev in det.onSample(e.timestamp, e.values)) {
                    val src = if (ev.detail.startsWith("level")) "level-change" else "dip"
                    val label = when (ev.type) {
                        DoorSensorEventType.POSSIBLE_DOOR_OPENING -> "$src: onset"
                        DoorSensorEventType.DOOR_OPENING_CONFIRMED -> "$src: crossing ${ev.direction ?: "?"}"
                        DoorSensorEventType.DOOR_OPENING_CANCELLED -> "$src: not a crossing"
                        else -> "$src: ${ev.type}"
                    }
                    events += Triple(t, label, if (ev.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED) Color(0xFF2E7D32) else Color(0xFFEF6C00))
                    while (events.size > 30) events.removeAt(0)
                }
            }
            onDispose { hub.stop() }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { if (!running) { points.clear(); events.clear() }; running = !running }) { Text(if (running) "Stop" else "Start live demo") }
        }
        if (points.size > 2) {
            val tMin = points.first().first; val tMax = points.last().first
            val vMin = points.minOf { it.second } - 1; val vMax = points.maxOf { it.second } + 1
            val line = MaterialTheme.colorScheme.primary
            Canvas(Modifier.fillMaxWidth().height(140.dp).background(MaterialTheme.colorScheme.surfaceVariant)) {
                fun x(t: Double) = ((t - tMin) / (tMax - tMin).coerceAtLeast(1e-3) * size.width).toFloat()
                fun y(v: Double) = (size.height * (1 - (v - vMin) / (vMax - vMin))).toFloat()
                for (i in 1 until points.size) drawLine(line, Offset(x(points[i - 1].first), y(points[i - 1].second)), Offset(x(points[i].first), y(points[i].second)), strokeWidth = 2f)
                events.filter { it.first >= tMin }.forEach { (t, _, c) -> drawLine(c, Offset(x(t), 0f), Offset(x(t), size.height), strokeWidth = 3f) }
            }
            Text("|B| %.1f–%.1f µT over the last %.0f s · orange: onset · green: confirmed crossing".format(Locale.US, vMin + 1, vMax - 1, tMax - tMin), style = MaterialTheme.typography.labelSmall)
        }
        events.reversed().take(8).forEach { (t, l, _) -> Text("%.1f s  %s".format(Locale.US, t, l), style = MaterialTheme.typography.bodySmall) }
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

    SectionCard("B. Audio: waveform and log-mel spectrogram") {
        if (list.isEmpty()) Text("No recordings on this phone yet (Collect tab).", color = NotMeasured)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            list.take(24).forEach { e ->
                FilterChip(selected?.meta?.id == e.meta.id, onClick = {
                    selected = e; replay = null; replayMsg = null
                    scope.launch { samples = withContext(Dispatchers.IO) { WavIO.read(app.dataset.fileOf(e.meta)).samples } }
                }, label = { Text("${e.binary} %.0fs %s".format(Locale.US, e.meta.durationS, fmtTime(e.meta.timestampMs).substring(11, 16))) })
            }
        }
        val s = samples; val e = selected
        if (s != null && e != null) {
            StatusRow("Expected label", "${e.binary}" + (e.subtype?.let { " ($it)" } ?: "") + " · original '${e.meta.label}'" +
                (e.melody?.let { " · melody %.2f–%.2f s".format(Locale.US, it.first, it.second) } ?: ""))
            WaveformView(s, highlight = e.melody)
            SpectrogramView(s)
        }
    }
    SectionCard("C. Binary classification: lock vs not_lock over time") {
        val s = samples; val e = selected
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            ExperimentAssets.VARIANTS.forEach { v -> FilterChip(variant == v, { variant = v; replay = null }, { Text(v.uppercase()) }) }
            OutlinedButton(enabled = s != null, onClick = {
                replayMsg = "Classifying…"
                scope.launch {
                    val clf = withContext(Dispatchers.IO) { ExperimentAssets.classifier(ctx, variant) }
                    if (clf.status !is ModelStatus.Loaded) { replay = null; replayMsg = "UNAVAILABLE: no ${variant.uppercase()} experiment model in this build (${clf.status.text})"; return@launch }
                    val r = withContext(Dispatchers.Default) { SessionReplay.run(s!!, clf) }
                    replay = r
                    replayMsg = if (r == null) "UNAVAILABLE: classification failed" else null
                }
            }) { Text("Classify selected recording") }
        }
        replayMsg?.let { Text(it, color = if (it.startsWith("UNAVAILABLE")) Color(0xFFC62828) else Color.Unspecified) }
        val r = replay
        if (r != null && s != null && e != null) {
            val dur = s.size.toDouble() / AudioConfig.SAMPLE_RATE
            val th = threshold ?: 0.5f
            ProbabilityTimeline(r.starts, r.pLock, th, dur, e.melody, r.events.map { it.decisionSec })
            val first = r.events.firstOrNull()
            StatusRow("Windows", "${r.starts.size} × 1 s every 0.5 s · mean inference %.2f ms".format(Locale.US, r.inferenceMs / r.starts.size.coerceAtLeast(1)))
            StatusRow("max p(lock) / min p(not_lock)", "%.3f / %.3f".format(Locale.US, r.pLock.maxOrNull() ?: 0f, 1f - (r.pLock.maxOrNull() ?: 0f)))
            StatusRow("Lock events", if (r.events.isEmpty()) "none (would end at the timeout as 'not detected')" else r.events.joinToString { "%.1f s".format(Locale.US, it.decisionSec) })
            StatusRow("Outcome", when {
                first == null && e.binary == AudioConfig.LOCK -> "MISSED (no lock event)"
                first == null -> "correct: no lock event"
                e.binary != AudioConfig.LOCK -> "FALSE lock event at %.1f s".format(Locale.US, first.decisionSec)
                e.melody == null -> "lock event at %.1f s (melody not annotated: delay unknown)".format(Locale.US, first.decisionSec)
                first.decisionSec < e.melody.first -> "FALSE EARLY event at %.1f s (before the melody)".format(Locale.US, first.decisionSec)
                else -> "detected; delay %.2f s after the melody start".format(Locale.US, first.decisionSec - e.melody.first)
            })
            Text("Recordings used for training/evaluation give optimistic results here; held-out results are in section D.", style = MaterialTheme.typography.labelSmall)
        }
    }
}
