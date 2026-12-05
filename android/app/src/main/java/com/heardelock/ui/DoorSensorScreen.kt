package com.heardelock.ui

import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.service.ExperimentService
import com.heardelock.sensors.FeasibilityExperiment.Stage
import java.io.File

/** Screen 2: automatic (marker-free) door-sensor feasibility experiment and recommendation. */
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
    var sessions by remember { mutableStateOf(exp.sessions()) }
    var consent by remember { mutableStateOf(false) }
    var showConsent by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf<File?>(null) }
    val avail = remember { exp.availability() }
    val red = Color(0xFFC62828)
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }
    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) Thread {
            runCatching { ctx.contentResolver.openInputStream(uri)!!.use { exp.importZip(it) } }
            sessions = exp.sessions()
        }.start()
    }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Door Sensor Feasibility Test", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Fully automatic: keep the phone in your pocket. No buttons, no markers. Vibration cues tell you what to do; " +
            "door events are located afterwards from calibration audio (acoustic-proxy references).", style = MaterialTheme.typography.bodySmall)

        if (ui.running) {
            Row(Modifier.fillMaxWidth().background(red).padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("● RECORDING calibration audio + sensors (local only)", color = Color.White, fontWeight = FontWeight.Bold)
            }
            val st = ui.stage
            SectionCard("Stage: ${st?.label ?: "-"}" + (if (st != null && st.cycles > 0) " — cycle ${ui.cycle}/${st.cycles}" else "") + " · ${ui.stageRemainingSec} s left") {
                Text(st?.instruction ?: "")
                Spacer(Modifier.height(6.dp))
                LinearProgressIndicator(progress = { (ui.elapsedSec / ui.totalSec).toFloat().coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                Text("Total %.0f / %d s".format(ui.elapsedSec, ui.totalSec), style = MaterialTheme.typography.bodySmall)
                Spacer(Modifier.height(6.dp))
                OutlinedButton(onClick = { ExperimentService.stop(ctx) }) { Text("Stop experiment early (analyse what was recorded)") }
            }
            SectionCard("Live data") {
                val f = ui.features
                StatusRow("Pressure", f?.let { "%.3f hPa · Δ %+.3f · rate %+.3f hPa/s".format(it.pressure, it.delta, it.rate) } ?: "—")
                StatusRow("Std / crossings", f?.let { "%.4f hPa · %d".format(it.windowStd, it.meanCrossings) } ?: "—")
                StatusRow("Sample rates", "pressure %.1f Hz · magnetic %.1f Hz".format(ui.pressureHz, ui.magneticHz))
                StatusRow("|B| / |a|", "${ui.magneticUt?.let { "%.1f µT".format(it) } ?: "—"} · ${ui.accel?.let { "%.2f m/s²".format(it) } ?: "—"}")
                StatusRow("Steps", "${ui.steps}")
                StatusRow("Wi-Fi", ui.wifi?.let { if (it.connected) "connected (${it.ssid ?: "name hidden"}, ${it.rssi ?: "?"} dBm)" else "disconnected" } ?: "—")
                StatusRow("Audio", "%.0f s recorded · level %s · onsets %d".format(ui.audioSeconds, ui.audioDb?.let { "%.0f dBFS".format(it) } ?: "—", ui.audioOnsets))
                StatusRow("Audio clock sync", when (ui.clockOk) { true -> "AudioRecord timestamps (boottime)"; false -> "FALLBACK (read-completion time)"; null -> "—" })
                LineChart(pSeries.takeLast(600), unit = "hPa")
                if (mSeries.isNotEmpty()) LineChart(mSeries.takeLast(600), unit = "µT", color = Color(0xFF8E24AA))
            }
        } else {
            SectionCard("Sensors") {
                StatusRow("Barometer", if (avail.barometer) "available" else "NOT available")
                StatusRow("Magnetometer", if (avail.magnetometer) "available" else "NOT available")
                StatusRow("Step detector", if (!avail.stepDetector) "not available" else if (avail.stepPermission) "available" else "needs Physical-activity permission")
                StatusRow("Current strategy", settings.strategy.label + if (settings.magMotionGate) " + motion gate" else "")
                settings.feasibilitySummary?.let { StatusRow("Calibration", it) }
            }
            SectionCard("Protocol (≈ ${ui.totalSec / 60.0} min, phone in pocket)".replace(".0 min", " min")) {
                Stage.entries.forEach { s -> Text("• ${s.label} (${s.durationSec} s): ${s.instruction}", style = MaterialTheme.typography.bodySmall) }
                Text("Vibration: 1 long buzz = new stage · 2 short buzzes = do one door cycle now · 3 buzzes = finished.", style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
            }
            SectionCard("Calibration audio — privacy") {
                Text("During this experiment ONLY, the microphone records continuously so door sounds can be located automatically. " +
                    "Audio is processed on the phone, stored in private app storage, never uploaded, never added to the CNN training dataset, " +
                    "and can be deleted after the analysis. Normal monitoring is unchanged (microphone off until a trigger).", style = MaterialTheme.typography.bodySmall)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(consent, { consent = it }); Text("I understand that calibration audio will be recorded", style = MaterialTheme.typography.bodySmall)
                }
            }
            if (status.armed) Text("Stop monitoring first — the experiment needs the microphone.", color = red)
            Button(enabled = consent && !status.armed && !ui.analysing, onClick = {
                val missing = listOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS, Manifest.permission.ACTIVITY_RECOGNITION,
                    Manifest.permission.ACCESS_FINE_LOCATION).filterNot { Perms.granted(ctx, it) }
                if (!Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) permLauncher.launch(missing.toTypedArray())
                else { if (missing.isNotEmpty()) permLauncher.launch(missing.toTypedArray()); showConsent = true }
            }) { Text("Start automatic experiment") }
        }

        if (ui.analysing) { Text("Analysing… (acoustic detection + sensor replay)"); LinearProgressIndicator(Modifier.fillMaxWidth()) }
        ui.message?.let { Text(it, color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold) }

        ui.result?.let { r ->
            SectionCard("Recommendation: ${r.recommendation.label}") {
                r.reasons.forEach { Text("• $it", style = MaterialTheme.typography.bodySmall) }
                Spacer(Modifier.height(6.dp))
                Button(onClick = { exp.applyRecommendation() }) { Text("Apply Recommended Configuration") }
            }
        }
        ui.reportMarkdown?.let { md -> SectionCard("Report (${ui.session?.name})") { Mono(md, 10) } }

        SectionCard("Analysis options") {
            var excl by remember { mutableStateOf(exp.excludeInterior) }
            var alt by remember { mutableStateOf(exp.alternatingOverride == true) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(excl, { excl = it; exp.excludeInterior = it }); Text("Exclude the interior-door stage", style = MaterialTheme.typography.bodySmall)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(alt, { alt = it; exp.alternatingOverride = if (it) true else null })
                Text("Entrance cycles alternated out/in (automatic for new sessions)", style = MaterialTheme.typography.bodySmall)
            }
            Text("Then tap Analyse on a session.", style = MaterialTheme.typography.bodySmall)
        }
        SectionCard("Sessions (${sessions.size}) — private app storage") {
            sessions.take(8).forEach { d ->
                val hasAudio = File(d, "audio.wav").exists()
                Text("${d.name}${if (hasAudio) " · audio %.1f MB".format(File(d, "audio.wav").length() / 1e6) else " · audio deleted"}", style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    TextButton(onClick = { exp.open(d) }) { Text("Open") }
                    TextButton(enabled = !ui.running && !ui.analysing, onClick = { Thread { exp.analyze(d) }.start() }) { Text("Analyse") }
                    TextButton(onClick = { shareFile(ctx, exp.export(d, includeAudio = false), "application/zip") }) { Text("Export (no audio)") }
                    if (hasAudio) TextButton(onClick = { shareFile(ctx, exp.export(d, includeAudio = true), "application/zip") }) { Text("Export + audio") }
                    if (hasAudio) TextButton(onClick = { exp.deleteAudio(d); sessions = exp.sessions() }) { Text("Delete audio") }
                    TextButton(onClick = { confirmDelete = d }) { Text("Delete session") }
                }
            }
            Text("Exports go to Android/data/com.heardelock/files/exports/ (and the share sheet).", style = MaterialTheme.typography.bodySmall)
            OutlinedButton(onClick = { sessions = exp.sessions() }) { Text("Refresh") }
            OutlinedButton(onClick = { importLauncher.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) }) { Text("Import exported session (ZIP)") }
        }
        Spacer(Modifier.height(24.dp))
    }

    if (showConsent) AlertDialog(
        onDismissRequest = { showConsent = false },
        title = { Text("Start the %.1f-minute experiment?".format(ui.totalSec / 60.0)) },
        text = { Text("Calibration audio and sensors will be recorded until the end (3 buzzes). Put the phone in your pocket when the screen says so; you can stop from the notification.") },
        confirmButton = { TextButton(onClick = { showConsent = false; ExperimentService.start(ctx); sessions = exp.sessions() }) { Text("Start recording") } },
        dismissButton = { TextButton(onClick = { showConsent = false }) { Text("Cancel") } },
    )
    confirmDelete?.let { d ->
        AlertDialog(onDismissRequest = { confirmDelete = null }, title = { Text("Delete ${d.name}?") },
            text = { Text("Deletes the trace, report and calibration audio of this session.") },
            confirmButton = { TextButton(onClick = { exp.deleteSession(d); sessions = exp.sessions(); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } })
    }
}
