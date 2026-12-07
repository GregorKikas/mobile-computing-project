package com.heardelock.ui

import android.os.SystemClock
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import java.util.Locale

/** Notice on Home whenever the experimental sensor comparison (shadow logging) is enabled. */
@Composable
fun ShadowBanner() {
    val app = HearDeLockApp.instance
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    if (!settings.shadowEnabled) return
    InfoNote("Sensor comparison is on (experimental). It only writes a log — it never starts the microphone or changes alerts.",
        Tone.Warning, Icons.Filled.Info) { QuietButton("Turn off", onClick = { app.settings.setShadowEnabled(false) }, color = toneColor(Tone.Warning)) }
}

/**
 * "Compare sensor settings" = the experimental shadow logging of the level-change detector with its own, editable
 * thresholds. Shadow-only settings: the production trigger is never touched. Content of the Door sensor tab's
 * "Advanced sensor testing" section.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ColumnScope.ShadowModeContent() {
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

    SubHeading("Compare sensor settings (shadow logging)")
    BodyNote("Runs a second copy of the level-change detector with the experimental settings below, next to the real one, and only " +
        "writes a log. It never starts the microphone, never changes events or alerts, and never changes the production settings. " +
        "Lock-melody times come only from audio that monitoring already captured (analysed in memory, never stored).")
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Compare sensor settings", Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
        Switch(checked = settings.shadowEnabled, onCheckedChange = { app.settings.setShadowEnabled(it) })
    }
    StatusRow("Status", when {
        !settings.shadowEnabled -> "off"
        !s.armed -> "on — starts when monitoring is on"
        s.shadowActive -> "logging (experimental)"
        else -> "starting…"
    }, if (s.shadowActive) toneColor(Tone.Warning) else null)
    StatusRow("Production detector", settings.strategy.label)
    s.shadowCounts?.takeIf { s.shadowActive }?.let { c ->
        StatusRow("Production activations", "${c.existing}")
        StatusRow("Experimental crossings", "OUT ${c.out} · IN ${c.inward} · uncertain ${c.uncertain} (candidates ${c.candidates})")
        StatusRow("Extra activations", "${c.extra} the production detector did not make")
        StatusRow("Lock melodies heard", "${c.melodies} (only in captured audio)")
        c.lastEvent?.let { StatusRow("Last", it) }
    }
    if (s.shadowActive) {
        val on = s.shadowOrdinary
        SecondaryButton(if (on) "End ordinary-activity period" else "Start ordinary-activity period (no door crossings)", onClick = {
            app.shadowLog.active?.setOrdinary(SystemClock.elapsedRealtimeNanos(), !on)
            app.statusStore.update { it.copy(shadowOrdinary = !on) }
        }, Modifier.fillMaxWidth())
        if (on) InfoNote("Ordinary-activity period running: every activation now counts as an incorrect one.", Tone.Warning, Icons.Filled.Warning)
        BodyNote("Optional, right after a real crossing:")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SecondaryButton("I just went OUT", onClick = { app.shadowLog.active?.manualCrossing(SystemClock.elapsedRealtimeNanos(), "OUT"); msg = "Noted: went OUT" })
            SecondaryButton("I just came IN", onClick = { app.shadowLog.active?.manualCrossing(SystemClock.elapsedRealtimeNanos(), "IN"); msg = "Noted: came IN" })
        }
    }

    CardDivider()
    SubHeading("Experimental settings (comparison only — never used by monitoring)")
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        listOf(Triple("Dip gate µT", dip) { v: String -> dip = v }, Triple("Change ≥ µT", step) { v: String -> step = v },
            Triple("Recovery ≥ µT", rebound) { v: String -> rebound = v }, Triple("Direction margin µT", margin) { v: String -> margin = v }).forEach { (label, value, set) ->
            OutlinedTextField(value, set, Modifier.width(150.dp), label = { Text(label) }, singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), shape = MaterialTheme.shapes.small)
        }
    }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SecondaryButton("Save experimental settings", onClick = {
            val v = listOf(dip, step, rebound, margin).map { it.replace(',', '.').toDoubleOrNull() }
            msg = if (v.any { it == null || it < 0 || it > 50 } || v[0]!! < 1.0) "Invalid value (numbers 0–50 µT, dip gate ≥ 1)"
            else { app.settings.setShadowThresholds(v[0]!!, v[1]!!, v[2]!!, v[3]!!); "Experimental settings saved (the comparison restarts with them)" }
        })
        QuietButton("Reset to 3 / 3 / 11 / 0.5", onClick = { app.settings.resetShadowThresholds(); msg = "Experimental settings reset to 3 / 3 / 11 / 0.5 µT" })
    }

    CardDivider()
    val f = app.shadowLog.file
    StatusRow("Comparison log", if (f.exists()) "%.1f kB · stored on this phone".format(f.length() / 1024.0) + if (written > 0) " · $written new rows" else "" else "empty")
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SecondaryButton("View report", onClick = { report = app.shadowLog.report() })
        SecondaryButton("Export log", onClick = { shareFile(ctx, app.shadowLog.export(), "application/zip") }, icon = AppIcons.Export)
        QuietButton("Clear log", onClick = { confirmClear = true }, color = toneColor(Tone.Error))
    }
    msg?.let { InfoNote(it, Tone.Info) }
    report?.let { MonoPanel(it) }

    if (confirmClear) AlertDialog(onDismissRequest = { confirmClear = false }, title = { Text("Clear the comparison log?") },
        text = { Text("Deletes the local comparison log (export it first if you need it). Production settings and history are not affected.") },
        confirmButton = { TextButton(onClick = { app.shadowLog.clear(); report = null; confirmClear = false; msg = "Comparison log cleared" }) { Text("Clear") } },
        dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } })
}

private fun fmt(x: Double) = "%.1f".format(Locale.US, x)
