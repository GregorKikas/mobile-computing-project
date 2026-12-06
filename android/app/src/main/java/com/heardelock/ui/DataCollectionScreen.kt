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
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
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
import com.heardelock.audio.ClipRecorder
import com.heardelock.sensors.SensorHub
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.json.JSONObject

private val targets = AudioConfig.DEMO_TARGETS

/** Screen 3: labelled 3 s / 16 kHz / mono / PCM16 WAV collection with sensor metadata. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DataCollectionScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val clips by app.dataset.clips.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val status by app.statusStore.status.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    var label by remember { mutableStateOf("lock") }
    var doorId by remember { mutableStateOf(settings.doorId) }
    var delaySec by remember { mutableStateOf(1) }
    var progress by remember { mutableFloatStateOf(0f) }
    var recording by remember { mutableStateOf(false) }
    var countdown by remember { mutableStateOf<Int?>(null) }
    var msg by remember { mutableStateOf<String?>(null) }
    var player by remember { mutableStateOf<MediaPlayer?>(null) }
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

    val counts = AudioConfig.CLASS_LABELS.associateWith { l -> clips.count { it.label == l } }
    val legacy = com.heardelock.data.DatasetRepository.legacyCounts(clips.map { it.label })
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Data Collection", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Each clip: exactly 3 s, 16 kHz, mono, 16-bit PCM WAV. Only this screen stores audio.", style = MaterialTheme.typography.bodySmall)

        SectionCard("Class") {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                AudioConfig.CLASS_LABELS.forEach { l ->
                    FilterChip(selected = label == l, onClick = { label = l }, label = { Text("$l ${counts[l]}/${targets[l]}") })
                }
            }
            if (label == "other") Text("Negatives: include unlock melodies and keypad tones here (there is no unlock class), plus " +
                "household sounds, ringtones, TV, footsteps, keys and neighbours' doors.", style = MaterialTheme.typography.bodySmall)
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
        if (status.micRecording) Text("Monitoring is using the microphone — stop monitoring to collect clips.", color = Color(0xFFC62828))
        Button(enabled = !recording && !status.micRecording, onClick = {
            if (!Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) { permLauncher.launch(Manifest.permission.RECORD_AUDIO); return@Button }
            scope.launch {
                recording = true; msg = null; progress = 0f
                try {
                    for (i in delaySec downTo 1) { countdown = i; delay(1000) }
                    countdown = null
                    val samples = ClipRecorder.record { progress = it }
                    val sensors = JSONObject(latest.value.toString()).apply {
                        val w = app.wifi.state.value
                        put("wifi_connected", w.connected); put("wifi_ssid", w.ssid ?: JSONObject.NULL); put("wifi_rssi", w.rssi ?: JSONObject.NULL)
                        put("walking", status.walking ?: JSONObject.NULL)
                    }
                    val meta = app.dataset.save(label, samples, settings.doorId, settings.phonePosition, sensors)
                    msg = "Saved ${meta.filename.substringAfterLast('/')}"
                } catch (e: Exception) {
                    msg = "Recording failed: ${e.message}"
                } finally { recording = false; countdown = null }
            }
        }) { Text(if (recording) (countdown?.let { "Starting in $it…" } ?: "Recording…") else "Record 3 s '$label' clip") }
        LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
        msg?.let { Text(it) }

        SectionCard("Progress (preliminary demo targets — not a sufficient research dataset)") {
            AudioConfig.CLASS_LABELS.forEach { l -> StatusRow(l, "${counts[l]} / ${targets[l]}" + if ((counts[l] ?: 0) >= (targets[l] ?: 0)) "  ✓" else "") }
            legacy.forEach { (l, n) -> StatusRow("$l (legacy)", "$n — kept and exported unchanged; not a current class, excluded from training") }
            StatusRow("Total", "${clips.size} clips, ${clips.map { it.sessionId }.distinct().size} sessions, ${clips.map { it.doorId }.distinct().size} doors")
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(onClick = {
                    scope.launch {
                        val zip = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { app.dataset.exportZip() }
                        msg = "Exported ${zip.name} (also in Android/data/com.heardelock/files/exports)"
                        shareFile(ctx, zip, "application/zip")
                    }
                }, enabled = clips.isNotEmpty()) { Text("Export ZIP + metadata") }
            }
        }
        SectionCard("Clips (newest first)") {
            clips.sortedByDescending { it.timestampMs }.take(40).forEach { c ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("${c.label} · ${c.doorId} · ${c.phonePosition} · ${fmtTime(c.timestampMs).substring(11)}", Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
                    TextButton(onClick = {
                        player?.release()
                        player = MediaPlayer().apply { setDataSource(app.dataset.fileOf(c).absolutePath); prepare(); start() }
                    }) { Text("Play") }
                    TextButton(onClick = { app.dataset.delete(c) }) { Text("Delete") }
                }
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}
