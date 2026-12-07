package com.heardelock.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.data.EventEntity
import com.heardelock.events.LoggedEventType
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private data class EventStyle(val tone: Tone, val icon: ImageVector, val outcome: String)

private fun styleOf(type: LoggedEventType?): EventStyle = when (type) {
    LoggedEventType.LOCK_SOUND_DETECTED -> EventStyle(Tone.Success, Icons.Filled.CheckCircle, "Lock sound heard")
    LoggedEventType.LOCK_NOT_DETECTED, LoggedEventType.DOOR_CLOSED_NO_LOCK_SOUND -> EventStyle(Tone.Error, Icons.Filled.Warning, "No lock sound heard")
    LoggedEventType.VERIFICATION_UNAVAILABLE -> EventStyle(Tone.Warning, Icons.Filled.Info, "Could not be checked")
    LoggedEventType.DEPARTURE_NOT_VERIFIED, LoggedEventType.ARRIVAL_NOT_VERIFIED -> EventStyle(Tone.Warning, Icons.Filled.Info, "Not verified")
    else -> EventStyle(Tone.Neutral, AppIcons.Door, "Door activity")
}

private val dayFmt get() = SimpleDateFormat("EEEE d MMMM yyyy", Locale.getDefault())
private val timeFmt get() = SimpleDateFormat("HH:mm:ss", Locale.getDefault())

/** History: timeline of logged monitoring events (Room), newest first, grouped by day. */
@Composable
fun HistoryScreen() {
    val app = HearDeLockApp.instance
    val events by app.database.events().observeAll().collectAsState(initial = emptyList())
    val scope = rememberCoroutineScope()
    var expanded by remember { mutableStateOf<Long?>(null) }
    var confirmClear by remember { mutableStateOf(false) }
    val byDay = remember(events) { events.groupBy { dayFmt.format(Date(it.timestampMs)) } }

    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(if (events.size == 1) "1 event" else "${events.size} events", style = MaterialTheme.typography.titleMedium)
                    BodyNote("\"Lock sound heard\" means the locking melody was heard — not proof that the bolt engaged.")
                }
                QuietButton("Clear", enabled = events.isNotEmpty(), onClick = { confirmClear = true }, color = toneColor(Tone.Error))
            }
        }
        if (events.isEmpty()) item { AppCard { BodyNote("No events yet. They appear here after monitoring has checked a doorway crossing.") } }
        byDay.forEach { (day, list) ->
            item(key = "day_$day") { Text(day, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp)) }
            items(list, key = { it.id }) { e -> EventCard(e, expanded == e.id) { expanded = if (expanded == e.id) null else e.id } }
        }
    }
    if (confirmClear) AlertDialog(onDismissRequest = { confirmClear = false }, title = { Text("Clear all history?") },
        text = { Text("Deletes all ${events.size} logged events from this phone. Recordings and settings are not affected.") },
        confirmButton = { TextButton(onClick = { scope.launch { app.database.events().clear() }; confirmClear = false }) { Text("Clear") } },
        dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } })
}

@Composable
private fun EventCard(e: EventEntity, open: Boolean, onToggle: () -> Unit) {
    val type = runCatching { LoggedEventType.valueOf(e.type) }.getOrNull()
    val st = styleOf(type)
    AppCard(Modifier.clickable(onClick = onToggle)) {
        Row(verticalAlignment = Alignment.Top) {
            IconBadge(st.icon, st.tone, 40.dp)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(e.title, style = MaterialTheme.typography.titleMedium, color = if (st.tone == Tone.Neutral) MaterialTheme.colorScheme.onSurface else toneColor(st.tone))
                BodyNote(timeFmt.format(Date(e.timestampMs)) + (e.confidence?.let { " · lock-sound confidence %.0f %%".format(Locale.US, it * 100) } ?: ""))
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 2.dp)) {
                    when (e.episodeKind) { "DEPARTURE" -> StatusPill("Leaving home", Tone.Info); "ARRIVAL" -> StatusPill("Arriving home", Tone.Info) }
                    StatusPill(st.outcome, st.tone)
                }
            }
        }
        if (type == LoggedEventType.VERIFICATION_UNAVAILABLE)
            InfoNote("The lock sound could not be checked (no model, microphone problem or silenced audio). This is neither a positive nor a negative result.", Tone.Warning)
        BodyNote(Wording.legacy(e.detail))   // stored text unchanged
        if (open) {
            CardDivider()
            e.probabilitiesJson?.let { p ->
                SubHeading("Sound classification")
                val o = JSONObject(p)
                ProbabilityBars(o.keys().asSequence().associate { k -> (if (k == AudioConfig.LOCK) "Lock sound" else if (k == AudioConfig.NOT_LOCK) "Other sound" else k) to o.getDouble(k).toFloat() })
            }
            e.contextJson?.let { c ->
                val o = runCatching { JSONObject(c) }.getOrNull()
                if (o != null) {
                    SubHeading("Context")
                    fun opt(k: String) = if (o.has(k) && !o.isNull(k)) o.get(k).toString() else null
                    opt("wifi_home")?.let { StatusRow("Home Wi-Fi", if (it == "true") "connected" else "not connected") }
                    opt("wifi_ssid")?.let { StatusRow("Network", it) }
                    opt("walking_context")?.let { StatusRow("Walking", if (it == "true") "walking" else "standing still") }
                    opt("magnetic_ut")?.let { v -> StatusRow("Magnetic field", "%.1f µT".format(Locale.US, v.toDoubleOrNull() ?: 0.0)) }
                    opt("mic_reason")?.let { StatusRow("Microphone", it) }
                    opt("model")?.let { StatusRow("Model", it) }
                    SubHeading("Technical record")
                    MonoPanel(o.toString(2))
                }
            }
        } else BodyNote("Tap for details")
    }
}
