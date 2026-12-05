package com.heardelock.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.sensors.FeasibilityExperiment.Phase
import com.heardelock.sensors.Markers
import java.io.File

/** Screen 2: barometer feasibility experiment + magnetometer fallback calibration + recommendation. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DoorSensorScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val exp = app.experiment
    val ui by exp.ui.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val status by app.statusStore.status.collectAsStateWithLifecycle()
    val pSeries by exp.pressureSeries.data.collectAsStateWithLifecycle()
    val mSeries by exp.magneticSeries.data.collectAsStateWithLifecycle()
    var traces by remember { mutableStateOf(exp.listTraces()) }
    val avail = remember { exp.availability() }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Door Sensor Feasibility Test", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Records barometer (primary) and magnetometer (fallback) traces with your markers. The microphone is never used here.",
            style = MaterialTheme.typography.bodySmall)
        SectionCard("Sensor availability") {
            StatusRow("Barometer", if (avail.barometer) "available" else "NOT available")
            StatusRow("Magnetometer", if (avail.magnetometer) "available" else "NOT available")
            StatusRow("Step detector", if (!avail.stepDetector) "not available" else if (avail.stepPermission) "available" else "needs Physical-activity permission")
            StatusRow("Current strategy", settings.strategy.label)
            settings.feasibilitySummary?.let { StatusRow("Calibration", it) }
            if (status.armed) Text("Stop monitoring before running the experiment to avoid duplicate sensor listeners.", color = Color(0xFFC62828))
        }

        if (!ui.running) {
            Button(onClick = { exp.start(guided = true) }, enabled = !status.armed) { Text("Start guided experiment") }
            OutlinedButton(onClick = { exp.start(guided = false) }, enabled = !status.armed) { Text("Start free recording (magnetometer calibration / extra trials)") }
        } else {
            SectionCard("Phase: ${ui.phase.label}" + (ui.phaseRemainingSec?.let { " — $it s left" } ?: "")) {
                Text(ui.phase.instruction)
                Spacer(Modifier.height(6.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    FilledTonalButton(onClick = { exp.mark(Markers.ENTRANCE_OPEN) }) { Text("Mark Entrance Opening (${ui.markerCounts[Markers.ENTRANCE_OPEN] ?: 0})") }
                    FilledTonalButton(onClick = { exp.mark(Markers.ENTRANCE_CLOSE) }) { Text("Mark Entrance Closing (${ui.markerCounts[Markers.ENTRANCE_CLOSE] ?: 0})") }
                    FilledTonalButton(onClick = { exp.mark(Markers.NORMAL_ACTIVITY) }) { Text("Mark Normal Activity") }
                    OutlinedButton(onClick = { exp.mark(Markers.INTERIOR_OPEN) }) { Text("Interior door open (${ui.markerCounts[Markers.INTERIOR_OPEN] ?: 0})") }
                    OutlinedButton(onClick = { exp.mark(Markers.INTERIOR_CLOSE) }) { Text("Interior door close") }
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (ui.phase != Phase.FREE && !ui.phase.name.startsWith("MAG_")) Button(onClick = { exp.nextPhase() }) { Text("Next phase") }
                    Button(onClick = { exp.stopAndAnalyze(); traces = exp.listTraces() }) { Text("Stop & analyse") }
                }
            }
            SectionCard("Magnetometer calibration segments (optional)") {
                Text("Record ≈5 cycles: closed → opening → open → closing, plus one 'away' segment.", style = MaterialTheme.typography.bodySmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(Phase.MAG_CLOSED, Phase.MAG_OPENING, Phase.MAG_OPEN, Phase.MAG_CLOSING, Phase.MAG_AWAY).forEach { p ->
                        OutlinedButton(onClick = { exp.startSegment(p) }, enabled = avail.magnetometer) { Text(p.label.removePrefix("Mag: ")) }
                    }
                    if (ui.phase.name.startsWith("MAG_")) Button(onClick = { exp.stopSegment() }) { Text("Stop segment") }
                }
            }
            SectionCard("Live barometer") {
                val f = ui.features
                StatusRow("Pressure", f?.let { "%.3f hPa".format(it.pressure) } ?: "—")
                StatusRow("Change vs baseline", f?.let { "%+.3f hPa".format(it.delta) } ?: "—")
                StatusRow("Rate of change", f?.let { "%+.3f hPa/s".format(it.rate) } ?: "—")
                StatusRow("Rolling std (3 s)", f?.let { "%.4f hPa".format(it.windowStd) } ?: "—")
                StatusRow("Mean crossings", f?.meanCrossings?.toString() ?: "—")
                StatusRow("Actual sample rate", "%.1f Hz (requested 20 Hz)".format(ui.pressureHz))
                StatusRow("Elapsed", "%.0f s".format(ui.elapsedSec))
                StatusRow("Steps / Wi-Fi", "${ui.steps} steps · ${ui.wifi?.let { if (it.connected) "connected ${it.ssid ?: "(name hidden)"}" else "disconnected" } ?: "—"}")
                LineChart(pSeries.takeLast(600), unit = "hPa")
            }
            if (avail.magnetometer) SectionCard("Live magnetometer |B|") {
                StatusRow("|B|", ui.magneticUt?.let { "%.1f µT".format(it) } ?: "—")
                StatusRow("Actual sample rate", "%.1f Hz".format(ui.magneticHz))
                LineChart(mSeries.takeLast(600), unit = "µT", color = Color(0xFF8E24AA))
            }
        }
        ui.message?.let { Text(it, color = MaterialTheme.colorScheme.primary) }

        ui.reportMarkdown?.let { md ->
            SectionCard("Feasibility report") {
                Mono(md, 11)
                Spacer(Modifier.height(6.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Button(onClick = { exp.applyRecommendation() }) { Text("Apply recommended configuration") }
                    ui.savedTrace?.let { f ->
                        OutlinedButton(onClick = { shareFile(ctx, f, "text/csv") }) { Text("Export trace CSV") }
                        OutlinedButton(onClick = { shareFile(ctx, File(f.parentFile, f.nameWithoutExtension + "_report.md"), "text/markdown") }) { Text("Export report") }
                    }
                }
            }
        }
        SectionCard("Saved traces (${traces.size})") {
            Text("Location: Android/data/com.heardelock/files/traces/", style = MaterialTheme.typography.bodySmall)
            traces.take(10).forEach { f ->
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(f.name, Modifier.fillMaxWidth(0.55f), style = MaterialTheme.typography.bodySmall)
                    OutlinedButton(onClick = { Thread { exp.analyze(f) }.start() }) { Text("Analyse") }
                    OutlinedButton(onClick = { shareFile(ctx, f, "text/csv") }) { Text("Share") }
                }
            }
            OutlinedButton(onClick = { traces = exp.listTraces() }) { Text("Refresh") }
            OutlinedButton(onClick = { app.settings.resetCalibration() }) { Text("Reset calibration (recalibrate)") }
        }
        Spacer(Modifier.height(24.dp))
    }
}
