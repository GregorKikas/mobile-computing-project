package com.heardelock.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.heardelock.HearDeLockApp
import com.heardelock.events.LoggedEventType
import kotlinx.coroutines.launch
import org.json.JSONObject

/** Screen 4: event history (Room). */
@Composable
fun HistoryScreen() {
    val app = HearDeLockApp.instance
    val events by app.database.events().observeAll().collectAsState(initial = emptyList())
    val scope = rememberCoroutineScope()
    var expanded by remember { mutableStateOf<Long?>(null) }
    Column(Modifier.fillMaxSize()) {
        Spacer(Modifier.height(8.dp))
        Row {
            Text("Event History (${events.size})", Modifier.padding(top = 8.dp), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        }
        Text("“Lock sound detected” means the locking melody was heard — not proof that the bolt engaged.", style = MaterialTheme.typography.bodySmall)
        OutlinedButton(onClick = { scope.launch { app.database.events().clear() } }, enabled = events.isNotEmpty()) { Text("Clear history") }
        LazyColumn(Modifier.fillMaxSize()) {
            items(events, key = { it.id }) { e ->
                val type = runCatching { LoggedEventType.valueOf(e.type) }.getOrNull()
                val color = when (type) {
                    LoggedEventType.LOCK_SOUND_DETECTED -> Color(0xFF2E7D32)
                    LoggedEventType.DOOR_CLOSED_NO_LOCK_SOUND -> Color(0xFFC62828)
                    LoggedEventType.DEPARTURE_NOT_VERIFIED, LoggedEventType.ARRIVAL_NOT_VERIFIED -> Color(0xFFEF6C00)
                    else -> MaterialTheme.colorScheme.onSurface
                }
                Card(onClick = { expanded = if (expanded == e.id) null else e.id }, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                    Column(Modifier.padding(10.dp)) {
                        Text(e.title, color = color, fontWeight = FontWeight.Bold)
                        Text("${fmtTime(e.timestampMs)} · ${e.episodeKind ?: "—"}" + (e.confidence?.let { " · confidence %.2f".format(it) } ?: ""), style = MaterialTheme.typography.bodySmall)
                        Text(e.detail, style = MaterialTheme.typography.bodySmall)
                        if (expanded == e.id) {
                            e.probabilitiesJson?.let { p ->
                                val o = JSONObject(p); ProbabilityBars(o.keys().asSequence().associateWith { o.getDouble(it).toFloat() })
                            }
                            e.contextJson?.let { Mono(JSONObject(it).toString(2), 10) }
                        }
                    }
                }
            }
        }
    }
}
