package com.heardelock.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.sensors.CombinedCrossingDetector
import com.heardelock.sensors.DoorSensorEventType
import com.heardelock.sensors.SensorHub
import java.util.Locale

/**
 * Live magnetic field with the production crossing detector's decisions (dip detector + level-change detector with the
 * phone's current settings). Starts the magnetometer only while switched on — never the microphone — and stops it when
 * switched off or when the screen is left. Used by the Door sensor tab and by Experiments A.
 * [technical] = Experiments wording (µT, |B|, detector names) instead of everyday wording.
 */
@Composable
fun LiveCrossingView(technical: Boolean) {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    var running by remember { mutableStateOf(false) }
    val points = remember { mutableStateListOf<Pair<Double, Double>>() }
    /** (time s, label, kind) kind: 0 onset, 1 confirmed crossing, 2 not a crossing */
    val events = remember { mutableStateListOf<Triple<Double, String, Int>>() }
    if (running) DisposableEffect(Unit) {
        val hub = SensorHub(ctx, "live")
        val det = CombinedCrossingDetector(settings.frame)
        var t0 = 0L
        hub.register(hub.magnetic, SensorHub.PERIOD_20HZ_US) { e ->
            if (t0 == 0L) t0 = e.timestamp
            val t = (e.timestamp - t0) / 1e9
            val m = Math.sqrt((e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble())
            points += t to m
            while (points.size > 1200) points.removeAt(0)
            for (ev in det.onSample(e.timestamp, e.values)) {
                val src = if (ev.detail.startsWith("level")) (if (technical) "level-change" else "lasting change") else (if (technical) "dip" else "magnetic dip")
                val (label, kind) = when (ev.type) {
                    DoorSensorEventType.POSSIBLE_DOOR_OPENING -> (if (technical) "$src: onset" else "Possible crossing ($src)") to 0
                    DoorSensorEventType.DOOR_OPENING_CONFIRMED -> (if (technical) "$src: crossing ${ev.direction ?: "?"}" else when (ev.direction) {
                        "OUT" -> "Crossing OUT — leaving"; "IN" -> "Crossing IN — arriving"; else -> "Crossing, direction uncertain" } + if (technical) "" else " ($src)") to 1
                    DoorSensorEventType.DOOR_OPENING_CANCELLED -> (if (technical) "$src: not a crossing" else "Not a crossing ($src)") to 2
                    else -> "$src: ${ev.type}" to 0
                }
                events += Triple(t, label, kind)
                while (events.size > 30) events.removeAt(0)
            }
        }
        onDispose { hub.stop() }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        if (running) SecondaryButton("Stop live view", onClick = { running = false }, icon = AppIcons.Stop)
        else SecondaryButton("Start live view", onClick = { points.clear(); events.clear(); running = true }, icon = AppIcons.Sensor)
        if (running) StatusPill("Live", Tone.Success)
    }
    val status = LocalStatusColors.current
    val line = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    if (points.size > 2) {
        val tMin = points.first().first; val tMax = points.last().first
        val vMin = points.minOf { it.second } - 1; val vMax = points.maxOf { it.second } + 1
        Canvas(Modifier.fillMaxWidth().height(170.dp).clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f))) {
            fun x(t: Double) = ((t - tMin) / (tMax - tMin).coerceAtLeast(1e-3) * size.width).toFloat()
            fun y(v: Double) = (size.height * (1 - (v - vMin) / (vMax - vMin))).toFloat()
            for (k in 1..3) { val gy = size.height * k / 4; drawLine(grid, Offset(0f, gy), Offset(size.width, gy), strokeWidth = 1f) }
            val area = Path().apply { moveTo(x(points[0].first), size.height) }
            val path = Path()
            points.forEachIndexed { i, (t, v) -> if (i == 0) path.moveTo(x(t), y(v)) else path.lineTo(x(t), y(v)); area.lineTo(x(t), y(v)) }
            area.lineTo(x(tMax), size.height); area.close()
            drawPath(area, line.copy(alpha = 0.10f)); drawPath(path, line, style = Stroke(2.5f))
            events.filter { it.first >= tMin }.forEach { (t, _, k) ->
                drawLine(when (k) { 1 -> status.success; 2 -> status.neutral; else -> status.warning }, Offset(x(t), 0f), Offset(x(t), size.height), strokeWidth = 3f)
            }
        }
        Text((if (technical) "|B| %.1f–%.1f µT over the last %.0f s · orange: onset · green: confirmed crossing · grey: not a crossing"
              else "Magnetic field %.1f–%.1f µT over the last %.0f s · green line: doorway crossing · orange: possible crossing")
            .format(Locale.US, vMin + 1, vMax - 1, tMax - tMin), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    } else if (running) BodyNote("Waiting for the first measurements…")
    if (events.isNotEmpty()) Column(Modifier.padding(top = 4.dp)) {
        events.reversed().take(8).forEach { (t, l, k) ->
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 2.dp)) {
                StatusPill("%.1f s".format(Locale.US, t), when (k) { 1 -> Tone.Success; 2 -> Tone.Neutral; else -> Tone.Warning })
                Text("  $l", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}
