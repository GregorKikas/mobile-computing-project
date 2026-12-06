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
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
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

/** Screen 3: binary lock / not_lock collection (1-180 s, 16 kHz mono PCM16 WAV) with melody annotation. */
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
        hub.register(hub.pressure, 200_000) { e -> latest.value = JSONObject(latest.value.toString()).put("pressure_hpa", e.values[0].toDouble()) }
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
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Data Collection", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Binary task: does the audio contain the electronic LOCKING melody? Recordings 1–${AudioConfig.MAX_RECORDING_SECONDS} s, " +
            "16 kHz mono 16-bit PCM WAV. Only this screen stores audio, and only when you press Record.", style = MaterialTheme.typography.bodySmall)

        SectionCard("Class") {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                FilterChip(label == AudioConfig.LOCK, { label = AudioConfig.LOCK; subtype = null }, { Text("lock (melody)  ${stats.positives}/${AudioConfig.COLLECTION_TARGETS[AudioConfig.LOCK]}") })
                FilterChip(label == AudioConfig.NOT_LOCK, { label = AudioConfig.NOT_LOCK }, { Text("not_lock  ${stats.negatives}/${AudioConfig.COLLECTION_TARGETS[AudioConfig.NOT_LOCK]}") })
            }
            if (label == AudioConfig.NOT_LOCK) {
                Text("Negative source (optional metadata, not a model class)", style = MaterialTheme.typography.bodySmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    FilterChip(subtype == null, { subtype = null }, { Text("unspecified") })
                    AudioConfig.NEGATIVE_SUBTYPES.forEach { s ->
                        FilterChip(subtype == s, { subtype = s }, { Text("$s ${stats.subtypes[s] ?: 0}" + (AudioConfig.SUBTYPE_TARGETS[s]?.let { "/$it" } ?: "")) })
                    }
                }
                Text("Keypad tones and unlock melodies are negatives: record them clearly audible, in hand and in the pocket.", style = MaterialTheme.typography.bodySmall)
            } else Text("Record the door locking so the melody is inside the recording; you will confirm the melody interval before saving.",
                style = MaterialTheme.typography.bodySmall)
        }
        SectionCard("Recording context") {
            OutlinedTextField(doorId, { doorId = it; app.settings.setDoorId(it) }, label = { Text("Door ID") }, singleLine = true)
            Text("Phone position", style = MaterialTheme.typography.bodySmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("hand", "pocket", "bag").forEach { p -> FilterChip(settings.phonePosition == p, { app.settings.setPhonePosition(p) }, { Text(p) }) }
            }
            Text("Start delay", style = MaterialTheme.typography.bodySmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf(0, 1, 3).forEach { d -> FilterChip(delaySec == d, { delaySec = d }, { Text("$d s") }) }
            }
            Text("Session: ${app.dataset.sessionId(settings.doorId, settings.phonePosition)}", style = MaterialTheme.typography.bodySmall)
        }
        if (status.micRecording) Text("Monitoring is using the microphone — stop monitoring to collect recordings.", color = Color(0xFFC62828))
        if (expRunning) Text("The feasibility experiment is using the microphone.", color = Color(0xFFC62828))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button(enabled = !recording && !status.micRecording && !expRunning && review == null, onClick = {
                if (!Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) { permLauncher.launch(Manifest.permission.RECORD_AUDIO); return@Button }
                msg = null
                // Start the microphone foreground service NOW, while the app is visible and before the countdown, so the
                // capture keeps real audio when the screen is turned off or the phone is locked.
                val err = app.collect.request(CollectRequest(label, delaySec))
                if (err != null) msg = err
                else runCatching { CollectRecordingService.start(ctx) }.onFailure {
                    app.collect.fail("Could not start the recording service: ${it.message}")
                }
            }) {
                Text(when (val st = cs) {
                    is CollectState.Countdown -> "Starting in ${st.secondsLeft}…"
                    is CollectState.Recording -> "Recording…"
                    else -> "Record '$label'"
                })
            }
            OutlinedButton(enabled = recording, onClick = { app.collect.requestStop() }) {
                Text(if (cs is CollectState.Countdown) "Cancel" else "Stop")
            }
        }
        (cs as? CollectState.Recording)?.let { st ->
            LinearProgressIndicator(progress = { st.samples.toFloat() / AudioConfig.MAX_RECORDING_SAMPLES }, modifier = Modifier.fillMaxWidth())
            Text("%.1f s of max %d s · keeps recording with the screen off (foreground service)".format(Locale.US,
                st.samples.toDouble() / AudioConfig.SAMPLE_RATE, AudioConfig.MAX_RECORDING_SECONDS), style = MaterialTheme.typography.bodySmall)
            if (st.silencedNow) Text("Android is SILENCING the microphone right now — this recording will not be saveable.",
                color = Color(0xFFC62828), fontWeight = FontWeight.Bold)
        }
        msg?.let { Text(it) }

        review?.let { r ->
            SectionCard(if (r.existing == null) "Review the new '${r.label}' recording" else "Annotate ${r.existing.filename.substringAfterLast('/')}") {
                val mel = if (r.label == AudioConfig.LOCK) range.start.toDouble() to range.endInclusive.toDouble() else null
                r.integrity?.let { ig ->
                    Text(ig.summary(), color = if (ig.ok) Color(0xFF2E7D32) else Color(0xFFC62828),
                        fontWeight = if (ig.ok) FontWeight.Normal else FontWeight.Bold, style = MaterialTheme.typography.bodySmall)
                }
                WaveformView(r.samples, highlight = mel)
                SpectrogramView(r.samples)
                if (r.label == AudioConfig.LOCK) {
                    Text(r.proposal?.let { "Proposed locking melody: %.2f–%.2f s (%s). Confirm or adjust the interval:".format(Locale.US, it.startSec, it.endSec, it.description) }
                        ?: "No locking melody was found automatically. Set the interval by hand only if you can hear the melody; otherwise discard or save without interval.",
                        style = MaterialTheme.typography.bodySmall)
                    RangeSlider(value = range, onValueChange = { range = it }, valueRange = 0f..r.durationS.toFloat())
                    Text("Melody interval: %.2f–%.2f s".format(Locale.US, range.start, range.endInclusive), style = MaterialTheme.typography.bodySmall)
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    val saveable = r.integrity?.ok != false
                    if (r.existing == null) {
                        Button(enabled = saveable, onClick = {
                            scope.launch {
                                val sensors = JSONObject(latest.value.toString()).apply {
                                    val w = app.wifi.state.value
                                    put("wifi_connected", w.connected); put("wifi_ssid", w.ssid ?: JSONObject.NULL); put("wifi_rssi", w.rssi ?: JSONObject.NULL)
                                    put("walking", status.walking ?: JSONObject.NULL)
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
                        }) { Text(if (r.label == AudioConfig.LOCK) "Confirm melody & save" else "Save") }
                        if (r.label == AudioConfig.LOCK) OutlinedButton(enabled = saveable, onClick = {
                            scope.launch {
                                msg = runCatching {
                                    val m = withContext(Dispatchers.IO) { app.dataset.save(r.label, r.samples, settings.doorId, settings.phonePosition, JSONObject(latest.value.toString())) }
                                    "Saved ${m.filename.substringAfterLast('/')} WITHOUT melody interval (needs annotation before training)"
                                }.getOrElse { "Not saved: ${it.message}" }
                                review = null
                            }
                        }) { Text("Save without interval") }
                    } else if (mel != null) {
                        Button(onClick = {
                            app.dataset.annotate(r.existing, ClipAnnotation(mel.first, mel.second, "manual",
                                note = "annotated in the app (original metadata unchanged)"))
                            msg = "Annotation saved (annotations.json; original metadata unchanged)"; review = null
                        }) { Text("Save annotation") }
                    }
                    TextButton(onClick = { review = null; msg = if (r.existing == null) "Recording discarded (nothing stored)" else null }) { Text(if (r.existing == null) "Discard" else "Cancel") }
                }
            }
        }

        SectionCard("Dataset (preliminary targets — not a sufficient research dataset)") {
            StatusRow("lock recordings", "${stats.positives} / ${AudioConfig.COLLECTION_TARGETS[AudioConfig.LOCK]} · %.0f s · melody annotated ${stats.positivesAnnotated}".format(Locale.US, stats.positiveSeconds))
            StatusRow("not_lock recordings", "${stats.negatives} / ${AudioConfig.COLLECTION_TARGETS[AudioConfig.NOT_LOCK]} · %.0f s".format(Locale.US, stats.negativeSeconds))
            StatusRow("Negative sources", stats.subtypes.entries.sortedBy { it.key }.joinToString(" · ") { "${it.key} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Original labels", stats.originalLabels.entries.joinToString(" · ") { "${it.key} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Positions", stats.positions.entries.sortedBy { it.key }.joinToString(" · ") { "${it.key} ${it.value}" }.ifEmpty { "–" })
            StatusRow("Total", "${stats.recordings} recordings, ${stats.sessions} sessions, longest %.0f s".format(Locale.US, stats.longestSeconds))
            if (stats.unknownLabel > 0) StatusRow("Unknown labels", "${stats.unknownLabel} — kept and exported unchanged, not used")
            Text("Older labels are mapped at training time and never rewritten: lock → lock; door_open, door_close, other → not_lock.",
                style = MaterialTheme.typography.bodySmall)
            Button(onClick = {
                scope.launch {
                    val zip = withContext(Dispatchers.IO) { app.dataset.exportZip() }
                    msg = "Exported ${zip.name} (also in Android/data/com.heardelock/files/exports)"
                    shareFile(ctx, zip, "application/zip")
                }
            }, enabled = clips.isNotEmpty()) { Text("Export ZIP + metadata + annotations") }
        }
        SectionCard("Recordings (newest first)") {
            clips.sortedByDescending { it.timestampMs }.take(60).forEach { c ->
                val e = EffectiveClip.of(c, annotations[c.filename])
                val ann = when {
                    e.binary == AudioConfig.LOCK && e.melody != null -> " · melody %.2f–%.2f s (%s)".format(Locale.US, e.melody.first, e.melody.second, e.melodySource ?: "?")
                    e.binary == AudioConfig.LOCK -> " · NEEDS ANNOTATION"
                    else -> e.subtype?.let { " · $it" } ?: ""
                }
                Column {
                    Text("${c.label}${if (c.label != e.binary) " → ${e.binary}" else ""} · %.1f s · ${c.phonePosition} · ${fmtTime(c.timestampMs).substring(11)}$ann"
                        .format(Locale.US, c.durationS), style = MaterialTheme.typography.bodySmall)
                    Row {
                        TextButton(onClick = {
                            player?.release()
                            player = MediaPlayer().apply { setDataSource(app.dataset.fileOf(c).absolutePath); prepare(); start() }
                        }) { Text("Play") }
                        if (e.binary == AudioConfig.LOCK) TextButton(enabled = review == null && !recording, onClick = {
                            scope.launch {
                                val s = withContext(Dispatchers.IO) { WavIO.read(app.dataset.fileOf(c)).samples }
                                openReview(s, AudioConfig.LOCK, c)
                            }
                        }) { Text("Annotate") }
                        TextButton(onClick = { confirmDelete = c }) { Text("Delete") }
                    }
                }
            }
        }
        Spacer(Modifier.height(24.dp))
    }
    confirmDelete?.let { c ->
        AlertDialog(onDismissRequest = { confirmDelete = null }, title = { Text("Delete this recording?") },
            text = { Text("${c.filename.substringAfterLast('/')} will be removed from the phone. Export the dataset first if you need it.") },
            confirmButton = { TextButton(onClick = { app.dataset.delete(c); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } })
    }
}
