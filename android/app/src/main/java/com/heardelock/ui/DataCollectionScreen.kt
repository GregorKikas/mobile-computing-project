package com.heardelock.ui

import android.Manifest
import android.media.MediaPlayer
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RangeSlider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.CaptureIntegrity
import com.heardelock.audio.LockMelodyLocator
import com.heardelock.audio.WavIO
import com.heardelock.collect.CollectRequest
import com.heardelock.collect.CollectState
import com.heardelock.data.ClipAnnotation
import com.heardelock.data.ClipMeta
import com.heardelock.data.EffectiveClip
import com.heardelock.sensors.SensorHub
import com.heardelock.service.CollectRecordingService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.util.Locale

/** A recording waiting for review: new (not saved yet) or an existing clip being annotated. */
private class Review(val samples: ShortArray, val label: String, val existing: ClipMeta?, val proposal: LockMelodyLocator.Proposal?,
                     /** New recordings only: Android silencing / digital-silence check. Not ok → cannot be saved. */
                     val integrity: CaptureIntegrity? = null) {
    val durationS = samples.size.toDouble() / AudioConfig.SAMPLE_RATE
}

/** Everyday names of the two classes (the stored labels stay lock / not_lock). */
private fun className(label: String?) = when (label) { AudioConfig.LOCK -> "Lock sound"; AudioConfig.NOT_LOCK -> "Other sound"; else -> label ?: "?" }
private fun sourceName(s: String) = s.replace('_', ' ')

/** Collect: lock / not_lock recordings (1-180 s, 16 kHz mono PCM16 WAV) with melody annotation, review, statistics and export. */
@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3Api::class)
@Composable
fun DataCollectionScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val clips by app.dataset.clips.collectAsStateWithLifecycle()
    val annotations by app.dataset.annotations.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val status by app.statusStore.status.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    var label by remember { mutableStateOf(AudioConfig.LOCK) }
    var subtype by remember { mutableStateOf<String?>(null) }
    var doorId by remember { mutableStateOf(settings.doorId) }
    var delaySec by remember { mutableIntStateOf(1) }
    // Recording state lives in app.collect (the capture runs in CollectRecordingService, not in this screen).
    val cs by app.collect.state.collectAsStateWithLifecycle()
    val recording = cs is CollectState.Countdown || cs is CollectState.Recording
    val expRunning = app.experiment.ui.collectAsStateWithLifecycle().value.running
    var msg by remember { mutableStateOf<String?>(null) }
    var player by remember { mutableStateOf<MediaPlayer?>(null) }
    var review by remember { mutableStateOf<Review?>(null) }
    var range by remember { mutableStateOf(0f..1f) }
    var confirmDelete by remember { mutableStateOf<ClipMeta?>(null) }
    val latest = remember { mutableStateOf(JSONObject()) }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}

    // Low-rate sensor snapshot attached to each clip's metadata.
    DisposableEffect(Unit) {
        val hub = SensorHub(ctx, "collect")
        hub.register(hub.magnetic, 200_000) { e ->
            val m = Math.sqrt((e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble())
            latest.value = JSONObject(latest.value.toString()).put("mag_ut", m)
        }
        onDispose { hub.stop(); player?.release() }
    }

    fun openReview(samples: ShortArray, lab: String, existing: ClipMeta?, integrity: CaptureIntegrity? = null) {
        val p = if (lab == AudioConfig.LOCK) LockMelodyLocator.propose(samples) else null
        val dur = samples.size.toFloat() / AudioConfig.SAMPLE_RATE
        val eff = existing?.let { EffectiveClip.of(it, annotations[it.filename]) }
        val cur = eff?.melody ?: p?.let { it.startSec to it.endSec }
        range = cur?.let { it.first.toFloat().coerceIn(0f, dur)..it.second.toFloat().coerceIn(0f, dur) } ?: 0f..minOf(1f, dur)
        review = Review(samples, lab, existing, p, integrity)
    }

    // Results of the service-run capture (also delivered if the screen was off or this screen was recreated).
    LaunchedEffect(cs) {
        when (val st = cs) {
            is CollectState.Finished -> {
                openReview(st.samples, st.label, null, st.integrity)
                if (!st.integrity.ok) app.statusStore.log("Collect: capture NOT continuous — ${st.integrity.summary()}")
                app.collect.consume()
            }
            is CollectState.Failed -> { msg = st.message; app.collect.consume() }
            else -> Unit
        }
    }

    val stats = remember(clips, annotations) { app.dataset.stats() }
    ScreenColumn {
        // ---- what to record --------------------------------------------------------------------------------------
        SectionCard("New recording", subtitle = "16 kHz mono WAV, 1–${AudioConfig.MAX_RECORDING_SECONDS} s. Audio is only stored when you press Record.", icon = AppIcons.Mic) {
            SubHeading("Sound")
            ChoiceChips(listOf(AudioConfig.LOCK to "Lock sound  ${stats.positives}/${AudioConfig.COLLECTION_TARGETS[AudioConfig.LOCK]}",
                AudioConfig.NOT_LOCK to "Other sound  ${stats.negatives}/${AudioConfig.COLLECTION_TARGETS[AudioConfig.NOT_LOCK]}"),
                label, { label = it; if (it == AudioConfig.LOCK) subtype = null }, enabled = !recording)
            if (label == AudioConfig.NOT_LOCK) {
                SubHeading("Source (optional)")
                ChoiceChips(listOf("" to "Unspecified") + AudioConfig.NEGATIVE_SUBTYPES.map { s ->
                    s to "${sourceName(s)} ${stats.subtypes[s] ?: 0}" + (AudioConfig.SUBTYPE_TARGETS[s]?.let { "/$it" } ?: "") },
                    subtype ?: "", { subtype = it.ifEmpty { null } }, enabled = !recording)
                BodyNote("Keypad tones and unlock melodies count as other sounds: record them clearly audible, in hand and in the pocket.")
            } else BodyNote("Record the door locking so the melody is inside the recording; you confirm the melody before saving.")
            if (status.micRecording) InfoNote("Monitoring is using the microphone — stop monitoring to make recordings.", Tone.Warning, Icons.Filled.Warning)
            if (expRunning) InfoNote("The door-sensor calibration is using the microphone.", Tone.Warning, Icons.Filled.Warning)
            when (val st = cs) {
                is CollectState.Countdown -> Text("Starting in ${st.secondsLeft}…", Modifier.fillMaxWidth(), style = MaterialTheme.typography.headlineSmall, textAlign = TextAlign.Center)
                is CollectState.Recording -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        StatusPill("Recording", Tone.Error)
                        Text("  %.1f s".format(Locale.US, st.samples.toDouble() / AudioConfig.SAMPLE_RATE), style = MetricTextStyle.copy(fontSize = 28.sp))
                        Text("  / ${AudioConfig.MAX_RECORDING_SECONDS} s", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    LinearProgressIndicator(progress = { st.samples.toFloat() / AudioConfig.MAX_RECORDING_SAMPLES }, modifier = Modifier.fillMaxWidth())
                    BodyNote("Keeps recording with the screen off (the recording runs in a foreground service).")
                    if (st.silencedNow) InfoNote("Android is silencing the microphone right now — this recording cannot be saved.", Tone.Error, Icons.Filled.Warning)
                }
                else -> BodyNote(if (review != null) "Review the recording below before making a new one." else "Recording keeps working with the screen off or the phone locked.")
            }
            if (!recording) PrimaryButton("Record ${className(label).lowercase()}", icon = AppIcons.Record,
                enabled = !status.micRecording && !expRunning && review == null, onClick = {
                    if (!Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) { permLauncher.launch(Manifest.permission.RECORD_AUDIO); return@PrimaryButton }
                    msg = null
                    // Start the microphone foreground service NOW, while the app is visible and before the countdown, so the
                    // capture keeps real audio when the screen is turned off or the phone is locked.
                    val err = app.collect.request(CollectRequest(label, delaySec))
                    if (err != null) msg = err
                    else runCatching { CollectRecordingService.start(ctx) }.onFailure {
                        app.collect.fail("Could not start the recording service: ${it.message}")
                    }
                })
            else PrimaryButton(if (cs is CollectState.Countdown) "Cancel" else "Stop recording", onClick = { app.collect.requestStop() }, icon = AppIcons.Stop, destructive = true)
            msg?.let { InfoNote(it, Tone.Info, Icons.Filled.Info) }
        }

        // ---- review ----------------------------------------------------------------------------------------------
        review?.let { r ->
            SectionCard(if (r.existing == null) "Review the new recording" else "Mark the melody",
                subtitle = if (r.existing == null) className(r.label) + " · %.1f s".format(Locale.US, r.durationS) else r.existing.filename.substringAfterLast('/'),
                icon = Icons.Filled.CheckCircle) {
                val mel = if (r.label == AudioConfig.LOCK) range.start.toDouble() to range.endInclusive.toDouble() else null
                r.integrity?.let { ig -> InfoNote(ig.summary(), if (ig.ok) Tone.Success else Tone.Error, if (ig.ok) Icons.Filled.CheckCircle else Icons.Filled.Warning) }
                WaveformView(r.samples, highlight = mel)
                SpectrogramView(r.samples)
                if (r.label == AudioConfig.LOCK) {
                    BodyNote(r.proposal?.let { "Suggested locking melody: %.2f–%.2f s (%s). Confirm or adjust:".format(Locale.US, it.startSec, it.endSec, it.description) }
                        ?: "No locking melody was found automatically. Mark it by hand only if you can hear it; otherwise discard or save without marking.")
                    RangeSlider(value = range, onValueChange = { range = it }, valueRange = 0f..r.durationS.toFloat())
                    StatusRow("Melody", "%.2f – %.2f s".format(Locale.US, range.start, range.endInclusive))
                }
                val saveable = r.integrity?.ok != false
                if (r.existing == null) {
                    PrimaryButton(if (r.label == AudioConfig.LOCK) "Confirm melody & save" else "Save", enabled = saveable, onClick = {
                        scope.launch {
                            val sensors = JSONObject(latest.value.toString()).apply {
                                val w = app.wifi.state.value
                                put("wifi_connected", w.connected); put("wifi_ssid", w.ssid ?: JSONObject.NULL); put("wifi_rssi", w.rssi ?: JSONObject.NULL)
                            }
                            msg = runCatching {
                                val m = withContext(Dispatchers.IO) {
                                    app.dataset.save(r.label, r.samples, settings.doorId, settings.phonePosition, sensors,
                                        if (r.label == AudioConfig.NOT_LOCK) subtype else null, mel,
                                        if (mel != null) (if (r.proposal != null && mel == (r.proposal.startSec to r.proposal.endSec)) "app_confirmed" else "manual") else null)
                                }
                                "Saved ${m.filename.substringAfterLast('/')} (%.1f s)".format(Locale.US, m.durationS)
                            }.getOrElse { "Not saved: ${it.message}" }
                            review = null
                        }
                    })
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (r.label == AudioConfig.LOCK) SecondaryButton("Save without marking", enabled = saveable, onClick = {
                            scope.launch {
                                msg = runCatching {
                                    val m = withContext(Dispatchers.IO) { app.dataset.save(r.label, r.samples, settings.doorId, settings.phonePosition, JSONObject(latest.value.toString())) }
                                    "Saved ${m.filename.substringAfterLast('/')} WITHOUT melody (mark it before training)"
                                }.getOrElse { "Not saved: ${it.message}" }
                                review = null
                            }
                        })
                        QuietButton("Discard", onClick = { review = null; msg = "Recording discarded (nothing stored)" }, color = toneColor(Tone.Error))
                    }
                } else {
                    if (mel != null) PrimaryButton("Save melody", onClick = {
                        app.dataset.annotate(r.existing, ClipAnnotation(mel.first, mel.second, "manual",
                            note = "annotated in the app (original metadata unchanged)"))
                        msg = "Melody saved (annotations.json; original metadata unchanged)"; review = null
                    })
                    QuietButton("Cancel", onClick = { review = null })
                }
            }
        }

        SectionCard("Recording options", icon = Icons.Filled.Settings) {
            SubHeading("Phone position")
            ChoiceChips(com.heardelock.data.PhonePosition.SELECTABLE.map { it to it.replaceFirstChar { c -> c.uppercase() } }, settings.phonePosition,
                { app.settings.setPhonePosition(it) }, enabled = !recording)
            SubHeading("Start delay")
            ChoiceChips(listOf(0, 1, 3).map { "$it" to "$it s" }, "$delaySec", { delaySec = it.toInt() }, enabled = !recording)
            OutlinedTextField(doorId, { doorId = it; app.settings.setDoorId(it) }, Modifier.fillMaxWidth(), label = { Text("Door ID") }, singleLine = true,
                enabled = !recording, shape = MaterialTheme.shapes.small)
            BodyNote("Session: ${app.dataset.sessionId(settings.doorId, settings.phonePosition)}")
        }

        // ---- statistics + export ---------------------------------------------------------------------------------
        SectionCard("Recording collection", subtitle = "Preliminary targets — not a complete research dataset", icon = AppIcons.Chart) {
            MetricRow(Triple("Lock sounds", "${stats.positives}", "of ${AudioConfig.COLLECTION_TARGETS[AudioConfig.LOCK]} · %.0f s".format(Locale.US, stats.positiveSeconds)),
                Triple("Other sounds", "${stats.negatives}", "of ${AudioConfig.COLLECTION_TARGETS[AudioConfig.NOT_LOCK]} · %.0f s".format(Locale.US, stats.negativeSeconds)))
            StatusRow("Melodies marked", "${stats.positivesAnnotated} of ${stats.positives}")
            StatusRow("Other-sound sources", stats.subtypes.entries.sortedBy { it.key }.joinToString(" · ") { "${sourceName(it.key)} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Phone positions", stats.positions.entries.sortedBy { it.key }.joinToString(" · ") { "${it.key} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Original labels", stats.originalLabels.entries.joinToString(" · ") { "${it.key} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Total", "${stats.recordings} recordings, ${stats.sessions} sessions, longest %.0f s".format(Locale.US, stats.longestSeconds))
            if (stats.unknownLabel > 0) StatusRow("Unknown labels", "${stats.unknownLabel} — kept and exported unchanged, not used")
            BodyNote("Older labels are mapped at training time and never rewritten: lock → lock sound; door_open, door_close, other → other sound.")
            SecondaryButton("Export recordings (ZIP)", icon = AppIcons.Export, enabled = clips.isNotEmpty(), modifier = Modifier.fillMaxWidth(), onClick = {
                scope.launch {
                    val zip = withContext(Dispatchers.IO) { app.dataset.exportZip() }
                    msg = "Exported ${zip.name} (also in Android/data/com.heardelock/files/exports)"
                    shareFile(ctx, zip, "application/zip")
                }
            })
        }

        // ---- recordings list -------------------------------------------------------------------------------------
        SectionCard("Recordings", subtitle = "Newest first" + if (clips.size > 60) " · latest 60 of ${clips.size}" else "", icon = AppIcons.History) {
            if (clips.isEmpty()) BodyNote("No recordings yet.")
            clips.sortedByDescending { it.timestampMs }.take(60).forEachIndexed { i, c ->
                val e = EffectiveClip.of(c, annotations[c.filename])
                if (i > 0) CardDivider()
                Column {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(className(e.binary) + if (c.label != e.binary) " (${c.label})" else "", Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
                        when {
                            e.binary == AudioConfig.LOCK && e.melody != null -> StatusPill("Melody marked", Tone.Success)
                            e.binary == AudioConfig.LOCK -> StatusPill("Needs marking", Tone.Warning)
                            else -> e.subtype?.let { StatusPill(sourceName(it), Tone.Neutral) }
                        }
                    }
                    BodyNote("%.1f s · ${c.phonePosition} · ${fmtFriendly(c.timestampMs)}".format(Locale.US, c.durationS) +
                        (e.melody?.let { " · melody %.2f–%.2f s (%s)".format(Locale.US, it.first, it.second, e.melodySource ?: "?") } ?: ""))
                    Row(Modifier.padding(top = 2.dp)) {
                        QuietButton("Play", onClick = {
                            player?.release()
                            player = MediaPlayer().apply { setDataSource(app.dataset.fileOf(c).absolutePath); prepare(); start() }
                        })
                        if (e.binary == AudioConfig.LOCK) QuietButton("Mark melody", enabled = review == null && !recording, onClick = {
                            scope.launch {
                                val s = withContext(Dispatchers.IO) { WavIO.read(app.dataset.fileOf(c)).samples }
                                openReview(s, AudioConfig.LOCK, c)
                            }
                        })
                        QuietButton("Delete", onClick = { confirmDelete = c }, color = toneColor(Tone.Error))
                    }
                }
            }
        }
    }
    confirmDelete?.let { c ->
        AlertDialog(onDismissRequest = { confirmDelete = null }, title = { Text("Delete this recording?") },
            text = { Text("${c.filename.substringAfterLast('/')} will be removed from the phone. Export the recordings first if you need them.") },
            confirmButton = { TextButton(onClick = { app.dataset.delete(c); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } })
    }
}
