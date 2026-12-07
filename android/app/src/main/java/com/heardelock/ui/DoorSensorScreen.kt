package com.heardelock.ui

import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.sensors.AutoFeasibilityAnalyzer
import com.heardelock.sensors.CombinedCrossingDetector
import com.heardelock.service.ExperimentService
import com.heardelock.sensors.FeasibilityExperiment.Stage
import java.io.File
import java.util.Locale

/**
 * Door sensor: the combined magnetic doorway-crossing detector (magnetometer only). Live magnetic field with IN/OUT
 * crossings, the production settings (calibrated dip detector, fixed level-change detector), the automatic calibration
 * experiment and its result (applied only on Apply), saved calibration sessions, and — under "Advanced sensor testing" —
 * the experimental shadow comparison with its own settings.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DoorSensorScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val exp = app.experiment
    val ui by exp.ui.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val status by app.statusStore.status.collectAsStateWithLifecycle()
    val mSeries by exp.magneticSeries.data.collectAsStateWithLifecycle()
    var sessions by remember { mutableStateOf(exp.sessions()) }
    var consent by remember { mutableStateOf(false) }
    var showConsent by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf<File?>(null) }
    val avail = remember { exp.availability() }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }
    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) Thread {
            runCatching { ctx.contentResolver.openInputStream(uri)!!.use { exp.importZip(it) } }
            sessions = exp.sessions()
        }.start()
    }
    val f = CombinedCrossingDetector.FROZEN_STEP_PARAMS

    ScreenColumn {
        if (ui.running) {
            // ---- calibration experiment running ----------------------------------------------------------------
            InfoNote("Recording calibration audio and magnetic data — stored on this phone only.", Tone.Error, AppIcons.Record)
            val st = ui.stage
            SectionCard(st?.label ?: "Calibration", subtitle = (if (st != null && st.cycles > 0) "Door cycle ${ui.cycle} of ${st.cycles} · " else "") +
                "${ui.stageRemainingSec} s left in this step", icon = AppIcons.Door) {
                Text(st?.instruction ?: "", style = MaterialTheme.typography.bodyLarge)
                LinearProgressIndicator(progress = { (ui.elapsedSec / ui.totalSec).toFloat().coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                BodyNote("Total %.0f of %d s".format(Locale.US, ui.elapsedSec, ui.totalSec))
                SecondaryButton("Stop early and analyse what was recorded", onClick = { ExperimentService.stop(ctx) }, Modifier.fillMaxWidth(), icon = AppIcons.Stop)
            }
            SectionCard("Live measurements", icon = AppIcons.Sensor) {
                if (mSeries.isNotEmpty()) LineChart(mSeries.takeLast(600), unit = "µT")
                StatusRow("Magnetic field", ui.magneticUt?.let { "%.1f µT".format(Locale.US, it) } ?: "—")
                StatusRow("Measurements per second", "%.1f".format(Locale.US, ui.magneticHz))
                StatusRow("Steps (walking context)", if (ui.availability?.stepContext == true) "${ui.steps}" else "no step context")
                StatusRow("Wi-Fi", ui.wifi?.let { if (it.connected) "connected (${it.ssid ?: "name hidden"}, ${it.rssi ?: "?"} dBm)" else "disconnected" } ?: "—")
                StatusRow("Audio", "%.0f s recorded · level %s · sound onsets %d".format(Locale.US, ui.audioSeconds, ui.audioDb?.let { "%.0f dBFS".format(Locale.US, it) } ?: "—", ui.audioOnsets))
                StatusRow("Audio timing", when (ui.clockOk) { true -> "synchronised (AudioRecord timestamps)"; false -> "fallback (read-completion time)"; null -> "—" })
            }
        } else {
            // ---- live view ---------------------------------------------------------------------------------------
            SectionCard("Live doorway view", subtitle = "Walk through the doorway to see crossings and their direction", icon = AppIcons.Sensor) {
                if (!avail.magnetometer) InfoNote("This phone has no doorway magnetic sensor.", Tone.Error, Icons.Filled.Warning)
                else LiveCrossingView(technical = false)
            }

            // ---- production settings ----------------------------------------------------------------------------
            SectionCard("Detector settings", subtitle = settings.strategy.label, icon = AppIcons.Door,
                trailing = { StatusPill(if (settings.frameCalibrated) "Calibrated" else "Default", if (settings.frameCalibrated) Tone.Success else Tone.Warning) }) {
                SubHeading("Magnetic dip — calibratable for your door")
                StatusRow("Magnetic dip sensitivity", "%.1f µT".format(Locale.US, settings.frame.dipThresholdUt))
                StatusRow("Direction threshold", "%+.2f µT (± %.1f µT uncertain)".format(Locale.US, settings.frame.directionThresholdUt, settings.frame.directionMarginUt))
                StatusRow("Status", if (settings.frameCalibrated) "calibrated" else "default settings (not calibrated)",
                    if (settings.frameCalibrated) toneColor(Tone.Success) else toneColor(Tone.Warning))
                settings.frameCalibrationSummary?.let { StatusRow("Last applied", Wording.legacy(it)) }
                CardDivider()
                SubHeading("Lasting magnetic field change — fixed settings")
                StatusRow("Magnetic dip", "≥ %.0f µT".format(Locale.US, f.dipMinUt))
                StatusRow("Lasting change", "≥ %.0f µT".format(Locale.US, f.stepMinUt))
                StatusRow("Magnetic field recovery", "≥ %.0f µT".format(Locale.US, f.reboundMinUt))
                StatusRow("Direction margin", "%.1f µT".format(Locale.US, f.directionMarginUt))
                StatusRow("Status", "fixed — the same on every phone, never changed by calibration")
                CardDivider()
                StatusRow("Doorway magnetic sensor", if (avail.magnetometer) "available" else "not available")
                StatusRow("Step sensor", (if (!avail.stepDetector) "not available" else if (avail.stepPermission) "available" else "needs Physical activity permission") +
                    " — walking context only")
            }

            // ---- calibration ------------------------------------------------------------------------------------
            SectionCard("Calibrate for your door", subtitle = "About %.1f minutes · phone in your pocket".format(Locale.US, ui.totalSec / 60.0), icon = Icons.Filled.CheckCircle) {
                BodyNote("Fully automatic: vibrations tell you what to do. Afterwards the app finds each lock melody in the recording and suggests a " +
                    "magnetic dip sensitivity for your door. Nothing changes until you press Apply.")
                ExpandableSteps()
                InfoNote("During calibration only, the microphone records continuously so door sounds can be found. The audio stays on this phone, " +
                    "is never uploaded or added to the recording collection, and can be deleted afterwards. Normal monitoring is unchanged.", Tone.Info, Icons.Filled.Info)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(consent, { consent = it })
                    Text("I understand that calibration audio will be recorded", style = MaterialTheme.typography.bodyMedium)
                }
                if (status.armed) InfoNote("Stop monitoring first — calibration needs the microphone.", Tone.Warning, Icons.Filled.Warning)
                PrimaryButton("Start calibration", enabled = consent && !status.armed && !ui.analysing, icon = AppIcons.Door, onClick = {
                    val missing = listOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS, Manifest.permission.ACTIVITY_RECOGNITION,
                        Manifest.permission.ACCESS_FINE_LOCATION).filterNot { Perms.granted(ctx, it) }
                    if (!Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) permLauncher.launch(missing.toTypedArray())
                    else { if (missing.isNotEmpty()) permLauncher.launch(missing.toTypedArray()); showConsent = true }
                })
            }
        }

        if (ui.analysing) AppCard { Text("Analysing… (finding lock sounds and replaying the magnetic data)"); LinearProgressIndicator(Modifier.fillMaxWidth()) }
        ui.message?.let { InfoNote(it, Tone.Info, Icons.Filled.Info) }

        // ---- calibration result ---------------------------------------------------------------------------------
        ui.result?.let { r ->
            val canApply = r.recommendation == AutoFeasibilityAnalyzer.Recommendation.DIP_CALIBRATION
            SectionCard("Calibration result", subtitle = r.recommendation.label, icon = if (canApply) Icons.Filled.CheckCircle else Icons.Filled.Warning,
                trailing = { StatusPill(if (canApply) "Recommended" else "Not reliable", if (canApply) Tone.Success else Tone.Warning) }) {
                BodyNote("\"Current\" = this phone's saved settings (${if (settings.frameCalibrated) "calibrated" else "defaults"}); \"suggested\" = this analysis.")
                SubHeading("Magnetic dip (calibratable)")
                StatusRow("Magnetic dip sensitivity", "%.1f → %.1f µT".format(Locale.US, r.currentFrame.dipThresholdUt, r.tunedFrame.dipThresholdUt))
                StatusRow("Direction threshold", "%+.2f → %+.2f µT".format(Locale.US, r.currentFrame.directionThresholdUt, r.tunedFrame.directionThresholdUt))
                SubHeading("Lasting magnetic field change (fixed)")
                r.levelChangeParams.let { p -> StatusRow("Settings", "%.0f / %.0f / %.0f / %.1f µT — never changed by Apply".format(Locale.US, p.dipMinUt, p.stepMinUt, p.reboundMinUt, p.directionMarginUt)) }
                SubHeading("How each part would have performed (suggested settings)")
                r.tunedScores.forEach { sc ->
                    StatusRow(sc.label, if (!sc.available) "n/a" else "%d/%d crossings, %d incorrect%s".format(sc.detected, sc.strictEvents, sc.falseActivations,
                        sc.directionTotal?.let { ", direction ${sc.directionCorrect}/$it" } ?: ""))
                }
                ExpandableText("Analysis details", r.reasons)
                PrimaryButton(if (canApply) "Apply suggested dip settings (%.1f µT, %+.2f µT)".format(Locale.US, r.tunedFrame.dipThresholdUt, r.tunedFrame.directionThresholdUt)
                    else "Nothing to apply", onClick = { exp.applyRecommendation() }, enabled = canApply)
                BodyNote(if (canApply) "Nothing changes until you press Apply. Apply changes ONLY the magnetic dip settings; the lasting-change settings stay fixed at 3 / 3 / 11 / 0.5 µT."
                    else "This result does not meet the acceptance criteria, so it cannot be applied. The current settings stay in use.")
            }
        }
        ui.reportMarkdown?.let { md ->
            ExpandableCard(if (ui.historicalReport) "Historical report — research data" else "Calibration report", ui.session?.name, initiallyExpanded = ui.historicalReport) {
                if (ui.historicalReport) InfoNote("Written by an older app version. Its barometer and legacy magnetometer comparisons are historical research data, " +
                    "not current production measurements; the app now uses only the combined magnetic doorway-crossing detector. Tap Analyse on this session " +
                    "to re-analyse it with the current analysis.", Tone.Warning, Icons.Filled.Warning)
                MonoPanel(md)
            }
        }

        // ---- saved sessions ------------------------------------------------------------------------------------
        ExpandableCard("Calibration sessions", "${sessions.size} saved on this phone") {
            SubHeading("Analysis options")
            var excl by remember { mutableStateOf(exp.excludeInterior) }
            var alt by remember { mutableStateOf(exp.alternatingOverride == true) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(excl, { excl = it; exp.excludeInterior = it }); Text("Leave out the interior-door step", style = MaterialTheme.typography.bodyMedium)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(alt, { alt = it; exp.alternatingOverride = if (it) true else null })
                Text("Door cycles alternated out / in (automatic for new sessions)", style = MaterialTheme.typography.bodyMedium)
            }
            BodyNote("Then tap Analyse on a session.")
            CardDivider()
            sessions.take(8).forEach { d ->
                val hasAudio = File(d, "audio.wav").exists()
                ListRow(d.name, if (hasAudio) "audio %.1f MB".format(Locale.US, File(d, "audio.wav").length() / 1e6) else "audio deleted", AppIcons.Door, Tone.Neutral)
                FlowRow(Modifier.padding(start = 44.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    QuietButton("Open", onClick = { exp.open(d) })
                    QuietButton("Analyse", enabled = !ui.running && !ui.analysing, onClick = { Thread { exp.analyze(d) }.start() })
                    QuietButton("Export (no audio)", onClick = { shareFile(ctx, exp.export(d, includeAudio = false), "application/zip") })
                    if (hasAudio) QuietButton("Export + audio", onClick = { shareFile(ctx, exp.export(d, includeAudio = true), "application/zip") })
                    if (hasAudio) QuietButton("Delete audio", onClick = { exp.deleteAudio(d); sessions = exp.sessions() })
                    QuietButton("Delete session", onClick = { confirmDelete = d }, color = toneColor(Tone.Error))
                }
            }
            BodyNote("Exports go to Android/data/com.heardelock/files/exports/ (and the share sheet).")
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SecondaryButton("Refresh", onClick = { sessions = exp.sessions() })
                SecondaryButton("Import session (ZIP)", onClick = { importLauncher.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) })
            }
        }

        // ---- advanced: experimental shadow comparison -----------------------------------------------------------
        ExpandableCard("Advanced sensor testing", "Experimental — compare sensor settings without affecting monitoring") {
            ShadowModeContent()
        }
    }

    if (showConsent) AlertDialog(
        onDismissRequest = { showConsent = false },
        title = { Text("Start the %.1f-minute calibration?".format(Locale.US, ui.totalSec / 60.0)) },
        text = { Text("Calibration audio and magnetic data will be recorded until the end (3 buzzes). Put the phone in your pocket when the screen says so; you can stop from the notification.") },
        confirmButton = { TextButton(onClick = { showConsent = false; ExperimentService.start(ctx); sessions = exp.sessions() }) { Text("Start recording") } },
        dismissButton = { TextButton(onClick = { showConsent = false }) { Text("Cancel") } },
    )
    confirmDelete?.let { d ->
        AlertDialog(onDismissRequest = { confirmDelete = null }, title = { Text("Delete ${d.name}?") },
            text = { Text("Deletes the magnetic data, report and calibration audio of this session.") },
            confirmButton = { TextButton(onClick = { exp.deleteSession(d); sessions = exp.sessions(); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } })
    }
}

/** The calibration steps (collapsed list). */
@Composable
private fun ExpandableSteps() {
    var open by remember { mutableStateOf(false) }
    QuietButton(if (open) "Hide the steps" else "Show the ${Stage.entries.size} steps", onClick = { open = !open })
    if (open) {
        Stage.entries.forEachIndexed { i, s ->
            Text("${i + 1}. ${s.label} · ${s.durationSec} s", style = MaterialTheme.typography.labelLarge)
            BodyNote(s.instruction)
        }
        BodyNote("Vibration: 1 long buzz = next step · 2 short buzzes = do one door cycle now · 3 buzzes = finished.")
    }
}

/** A list of explanation lines behind a toggle. */
@Composable
private fun ExpandableText(title: String, lines: List<String>) {
    var open by remember { mutableStateOf(false) }
    QuietButton(if (open) "Hide $title" else "Show $title", onClick = { open = !open })
    if (open) lines.forEach { BodyNote("• $it") }
}
