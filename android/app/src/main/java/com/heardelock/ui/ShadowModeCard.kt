package com.heardelock.ui

import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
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
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import java.util.Locale

/** Orange banner shown at the top of Home whenever experimental shadow logging is enabled. */
@Composable
fun ShadowBanner() {
    val app = HearDeLockApp.instance
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    if (!settings.shadowEnabled) return
    Row(Modifier.fillMaxWidth().background(Color(0xFFE65100)).padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("EXPERIMENTAL SHADOW LOGGING ON — log only; it never starts the microphone or changes events.",
            Modifier.weight(1f), color = Color.White, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.bodySmall)
        TextButton(onClick = { app.settings.setShadowEnabled(false) }) { Text("STOP", color = Color.White, fontWeight = FontWeight.Bold) }
    }
}

/** Controls for the experimental step-crossing shadow test (shadow-only settings; the production trigger is untouched). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ShadowModeCard() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val s by app.statusStore.status.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val written by app.shadowLog.rowsWritten.collectAsStateWithLifecycle()
    val p = settings.shadow
    var dip by remember(p) { mutableStateOf(fmt(p.dipMinUt)) }
    var step by remember(p) { mutableStateOf(fmt(p.stepMinUt)) }
    var rebound by remember(p) { mutableStateOf(fmt(p.reboundMinUt)) }
    var margin by remember(p) { mutableStateOf(fmt(p.directionMarginUt)) }
    var msg by remember { mutableStateOf<String?>(null) }
    var report by remember { mutableStateOf<String?>(null) }
    var confirmClear by remember { mutableStateOf(false) }
    val orange = Color(0xFFE65100)

    SectionCard("Shadow mode (experimental)") {
        Text("Since 2026-12-06 the level-change detector is PART of the production trigger (dip detector + level-change detector, " +
            "frozen thresholds). Shadow logging remains available for comparisons: it runs a second copy with the shadow thresholds below and only " +
            "LOGS; it never starts the microphone, never changes events or alerts, and never changes the production settings. " +
            "Lock-melody times come only from audio the current trigger already captured (analysed in memory, never stored).",
            style = MaterialTheme.typography.bodySmall)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Switch(checked = settings.shadowEnabled, onCheckedChange = { app.settings.setShadowEnabled(it) })
            Text("  Shadow logging", fontWeight = FontWeight.SemiBold)
        }
        StatusRow("Status", when {
            !settings.shadowEnabled -> "off"
            !s.armed -> "enabled — starts when monitoring is armed"
            s.shadowActive -> "LOGGING (experimental)"
            else -> "starting…"
        }, if (s.shadowActive) orange else null)
        StatusRow("Production trigger", settings.strategy.label)
        s.shadowCounts?.takeIf { s.shadowActive }?.let { c ->
            StatusRow("Existing activations", "${c.existing}")
            StatusRow("Shadow crossings", "OUT ${c.out} · IN ${c.inward} · UNCERTAIN ${c.uncertain} (candidates ${c.candidates})")
            StatusRow("Hypothetical extra", "${c.extra} activation(s) the existing trigger did not make")
            StatusRow("Lock melodies heard", "${c.melodies} (only in captured audio)")
            c.lastEvent?.let { StatusRow("Last", it) }
        }
        if (s.shadowActive) {
            val on = s.shadowOrdinary
            Button(onClick = {
                app.shadowLog.active?.setOrdinary(SystemClock.elapsedRealtimeNanos(), !on)
                app.statusStore.update { it.copy(shadowOrdinary = !on) }
            }) { Text(if (on) "End ordinary-activity period" else "Start ordinary-activity period (no door crossings)") }
            if (on) Text("Ordinary-activity period running: every shadow or existing activation now counts as FALSE.", color = orange, style = MaterialTheme.typography.bodySmall)
            Text("Optional, after a real crossing:", style = MaterialTheme.typography.bodySmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedButton(onClick = { app.shadowLog.active?.manualCrossing(SystemClock.elapsedRealtimeNanos(), "OUT"); msg = "Noted: went OUT" }) { Text("I just went OUT") }
                OutlinedButton(onClick = { app.shadowLog.active?.manualCrossing(SystemClock.elapsedRealtimeNanos(), "IN"); msg = "Noted: came IN" }) { Text("I just came IN") }
            }
        }

        Text("Shadow thresholds (shadow only; never applied to the production trigger)", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodySmall)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(Triple("Dip gate µT", dip) { v: String -> dip = v }, Triple("Step ≥ µT", step) { v: String -> step = v },
                Triple("Rebound ≥ µT", rebound) { v: String -> rebound = v }, Triple("Dir. margin µT", margin) { v: String -> margin = v }).forEach { (label, value, set) ->
                OutlinedTextField(value, set, Modifier.width(120.dp), label = { Text(label) }, singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
            }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(onClick = {
                val v = listOf(dip, step, rebound, margin).map { it.replace(',', '.').toDoubleOrNull() }
                msg = if (v.any { it == null || it < 0 || it > 50 } || v[0]!! < 1.0) "Invalid threshold (numbers 0–50 µT, dip gate ≥ 1)"
                else { app.settings.setShadowThresholds(v[0]!!, v[1]!!, v[2]!!, v[3]!!); "Shadow thresholds saved (shadow restarts with them)" }
            }) { Text("Save shadow thresholds") }
            TextButton(onClick = { app.settings.resetShadowThresholds(); msg = "Shadow thresholds reset to provisional 3 / 3 / 11 / 0.5 µT" }) { Text("Reset to provisional") }
        }

        val f = app.shadowLog.file
        StatusRow("Log (local)", if (f.exists()) "%.1f kB · private app storage".format(f.length() / 1024.0) + if (written > 0) " · $written new rows" else "" else "empty")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(onClick = { report = app.shadowLog.report() }) { Text("View report") }
            OutlinedButton(onClick = { shareFile(ctx, app.shadowLog.export(), "application/zip") }) { Text("Export log") }
            TextButton(onClick = { confirmClear = true }) { Text("Clear log") }
        }
        msg?.let { Text(it, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.bodySmall) }
        report?.let { Mono(it, 10) }
    }
    if (confirmClear) AlertDialog(onDismissRequest = { confirmClear = false }, title = { Text("Clear the shadow log?") },
        text = { Text("Deletes the local shadow log (export it first if you need it). Production settings and history are not affected.") },
        confirmButton = { TextButton(onClick = { app.shadowLog.clear(); report = null; confirmClear = false; msg = "Shadow log cleared" }) { Text("Clear") } },
        dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } })
}

private fun fmt(x: Double) = "%.1f".format(Locale.US, x)
