package com.heardelock.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun SectionCard(title: String, modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Card(modifier.fillMaxWidth().padding(vertical = 6.dp), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
        Column(Modifier.padding(12.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(6.dp))
            content()
        }
    }
}

@Composable
fun StatusRow(label: String, value: String, highlight: Color? = null) {
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), verticalAlignment = Alignment.Top) {
        Text(label, Modifier.width(150.dp), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.bodyMedium, fontWeight = if (highlight != null) FontWeight.Bold else FontWeight.Normal,
            color = highlight ?: MaterialTheme.colorScheme.onSurface)
    }
}

@Composable
fun Mono(text: String, size: Int = 12) = Text(text, fontFamily = FontFamily.Monospace, fontSize = size.sp)

/** Simple auto-scaling line chart of (x, y) points. */
@Composable
fun LineChart(points: List<Pair<Double, Double>>, modifier: Modifier = Modifier, height: Dp = 140.dp, color: Color = MaterialTheme.colorScheme.primary, unit: String = "") {
    val axis = MaterialTheme.colorScheme.outline
    Column(modifier) {
        if (points.size < 2) { Text("No samples yet", style = MaterialTheme.typography.bodySmall); return@Column }
        val minY = points.minOf { it.second }; val maxY = points.maxOf { it.second }
        val span = (maxY - minY).takeIf { it > 1e-9 } ?: 1e-3
        val minX = points.first().first; val maxX = points.last().first
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("max %.3f $unit".format(maxY), style = MaterialTheme.typography.labelSmall)
            Text("span %.3f $unit / %.0f s".format(maxY - minY, maxX - minX), style = MaterialTheme.typography.labelSmall)
        }
        Canvas(Modifier.fillMaxWidth().height(height)) {
            val w = size.width; val h = size.height
            drawRect(axis, style = Stroke(1f))
            val path = Path()
            points.forEachIndexed { i, (x, y) ->
                val px = ((x - minX) / (maxX - minX).coerceAtLeast(1e-6) * w).toFloat()
                val py = (h - (y - minY) / span * h).toFloat()
                if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
            }
            drawPath(path, color, style = Stroke(2f))
            drawLine(axis, Offset(0f, h / 2), Offset(w, h / 2), strokeWidth = 0.5f)
        }
        Text("min %.3f $unit".format(minY), style = MaterialTheme.typography.labelSmall)
    }
}

/** Horizontal probability bars for the five classes. */
@Composable
fun ProbabilityBars(probs: Map<String, Float>) {
    val bar = MaterialTheme.colorScheme.primary
    val track = MaterialTheme.colorScheme.outlineVariant
    probs.forEach { (k, v) ->
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(k, Modifier.width(90.dp), style = MaterialTheme.typography.bodySmall)
            Canvas(Modifier.width(160.dp).height(12.dp)) {
                drawRect(track); drawRect(bar, size = size.copy(width = size.width * v.coerceIn(0f, 1f)))
            }
            Text(" %.2f".format(v), style = MaterialTheme.typography.bodySmall)
        }
    }
}

fun fmtTime(ms: Long?): String = ms?.let { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date(it)) } ?: "—"

fun shareFile(context: Context, file: File, mime: String) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
    val intent = Intent(Intent.ACTION_SEND).setType(mime).putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(intent, "Export ${file.name}"))
}

object Perms {
    /** Requested at runtime. Location only for the home Wi-Fi SSID; activity recognition only for the step detector. */
    val all = arrayOf(
        Manifest.permission.RECORD_AUDIO,
        Manifest.permission.POST_NOTIFICATIONS,
        Manifest.permission.ACCESS_FINE_LOCATION,
        Manifest.permission.ACCESS_COARSE_LOCATION,
        Manifest.permission.ACTIVITY_RECOGNITION,
    )
    val descriptions = mapOf(
        Manifest.permission.RECORD_AUDIO to "Microphone (required: triggered listening & data collection)",
        Manifest.permission.POST_NOTIFICATIONS to "Notifications (alerts and the monitoring notification)",
        Manifest.permission.ACCESS_FINE_LOCATION to "Precise location (only to read the home Wi-Fi name)",
        Manifest.permission.ACCESS_COARSE_LOCATION to "Approximate location (requested with precise location)",
        Manifest.permission.ACTIVITY_RECOGNITION to "Physical activity (optional step detector)",
    )
    fun granted(ctx: Context, p: String) = ctx.checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED
}
