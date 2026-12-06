package com.heardelock.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.AudioViz
import java.util.Locale

private val LockColor = Color(0xFF2E7D32)
private val AlertColor = Color(0xFFC62828)

/** Waveform envelope of [samples]; [highlight] (seconds) is shaded, e.g. the annotated locking melody. */
@Composable
fun WaveformView(samples: ShortArray, highlight: Pair<Double, Double>? = null, height: Dp = 90.dp, markers: List<Double> = emptyList()) {
    val env = remember(samples) { AudioViz.envelope(samples, 400) }
    val dur = samples.size.toDouble() / AudioConfig.SAMPLE_RATE
    val line = MaterialTheme.colorScheme.primary
    Canvas(Modifier.fillMaxWidth().height(height).background(MaterialTheme.colorScheme.surfaceVariant)) {
        val (lo, hi) = env
        highlight?.let { (s, e) ->
            drawRect(LockColor.copy(alpha = 0.25f), Offset((s / dur * size.width).toFloat(), 0f),
                Size(((e - s) / dur * size.width).toFloat().coerceAtLeast(2f), size.height))
        }
        val mid = size.height / 2
        for (i in lo.indices) {
            val x = i * size.width / lo.size
            drawLine(line, Offset(x, mid - hi[i] * mid), Offset(x, mid - lo[i] * mid), strokeWidth = 1.5f)
        }
        markers.forEach { t -> val x = (t / dur * size.width).toFloat(); drawLine(AlertColor, Offset(x, 0f), Offset(x, size.height), strokeWidth = 3f) }
    }
    Text("0 s … %.1f s".format(Locale.US, dur) + (highlight?.let { "  ·  shaded: %.2f–%.2f s".format(Locale.US, it.first, it.second) } ?: ""),
        style = MaterialTheme.typography.labelSmall)
}

/** Log-mel spectrogram (64 mel bands, low frequencies at the bottom) of [samples], rendered once into a bitmap. */
@Composable
fun SpectrogramView(samples: ShortArray, height: Dp = 120.dp) {
    val bmp = remember(samples) {
        val (cols, data) = AudioViz.logMelSpectrogram(samples)
        if (cols == 0) null else {
            val finite = data.filter { it.isFinite() }
            val lo = finite.minOrNull() ?: -14f; val hi = finite.maxOrNull() ?: 0f
            val px = IntArray(cols * AudioConfig.N_MELS)
            for (c in 0 until cols) for (m in 0 until AudioConfig.N_MELS) {
                val v = ((data[c * AudioConfig.N_MELS + m] - lo) / (hi - lo + 1e-6f)).coerceIn(0f, 1f)
                px[(AudioConfig.N_MELS - 1 - m) * cols + c] = viridis(v)
            }
            Bitmap.createBitmap(px, cols, AudioConfig.N_MELS, Bitmap.Config.ARGB_8888).asImageBitmap()
        }
    }
    if (bmp == null) Text("Recording too short for a spectrogram")
    else Image(bmp, "log-mel spectrogram", Modifier.fillMaxWidth().height(height), contentScale = ContentScale.FillBounds, filterQuality = FilterQuality.None)
    Text("log-mel spectrogram: 64 mel bands 0–8 kHz (bottom → top), the classifier's input features", style = MaterialTheme.typography.labelSmall)
}

private fun viridis(v: Float): Int {
    val stops = arrayOf(intArrayOf(68, 1, 84), intArrayOf(59, 82, 139), intArrayOf(33, 145, 140), intArrayOf(94, 201, 98), intArrayOf(253, 231, 37))
    val p = v * (stops.size - 1); val i = p.toInt().coerceAtMost(stops.size - 2); val f = p - i
    val c = IntArray(3) { (stops[i][it] + (stops[i + 1][it] - stops[i][it]) * f).toInt() }
    return (0xFF shl 24) or (c[0] shl 16) or (c[1] shl 8) or c[2]
}

/**
 * p(lock) per window over time (x = window end), the decision threshold (dashed), the annotated melody (shaded) and
 * confirmed lock events (red lines).
 */
@Composable
fun ProbabilityTimeline(windowStarts: List<Double>, pLock: List<Float>, threshold: Float, durationS: Double,
                        melody: Pair<Double, Double>? = null, events: List<Double> = emptyList(), height: Dp = 110.dp) {
    val line = MaterialTheme.colorScheme.primary
    Canvas(Modifier.fillMaxWidth().height(height).background(MaterialTheme.colorScheme.surfaceVariant)) {
        val dur = durationS.coerceAtLeast(1.0)
        fun x(t: Double) = (t / dur * size.width).toFloat()
        fun y(p: Float) = size.height * (1 - p)
        melody?.let { (s, e) -> drawRect(LockColor.copy(alpha = 0.25f), Offset(x(s), 0f), Size((x(e) - x(s)).coerceAtLeast(2f), size.height)) }
        drawLine(Color.Gray, Offset(0f, y(threshold)), Offset(size.width, y(threshold)), pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f)))
        for (i in pLock.indices) {
            val cx = x(windowStarts[i] + 1.0)
            drawCircle(if (pLock[i] >= threshold) LockColor else line, 4f, Offset(cx, y(pLock[i])))
            if (i > 0) drawLine(line, Offset(x(windowStarts[i - 1] + 1.0), y(pLock[i - 1])), Offset(cx, y(pLock[i])), strokeWidth = 1.5f)
        }
        events.forEach { t -> drawLine(AlertColor, Offset(x(t), 0f), Offset(x(t), size.height), strokeWidth = 3f) }
    }
    Text("p(lock) per 1 s window (point at window end) · dashed: threshold %.2f · red: confirmed lock event · shaded: annotated melody".format(Locale.US, threshold),
        style = MaterialTheme.typography.labelSmall)
}

/** 2x2 confusion matrix: rows = true (lock, not_lock), columns = predicted. */
@Composable
fun ConfusionMatrixView(cm: List<List<Int>>, labels: List<String> = AudioConfig.CLASS_LABELS) {
    val max = cm.flatten().maxOrNull()?.coerceAtLeast(1) ?: 1
    Column {
        Row { Box(Modifier.width(80.dp)); labels.forEach { Text("pred. $it", Modifier.width(90.dp), style = MaterialTheme.typography.labelSmall) } }
        cm.forEachIndexed { i, row ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("true ${labels[i]}", Modifier.width(80.dp), style = MaterialTheme.typography.labelSmall)
                row.forEachIndexed { j, v ->
                    val good = i == j
                    Box(Modifier.width(90.dp).height(40.dp).padding(2.dp)
                        .background((if (good) LockColor else AlertColor).copy(alpha = 0.15f + 0.6f * v / max)), contentAlignment = Alignment.Center) {
                        Text("$v", fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

/** Horizontal bars comparing FP32 and INT8 for one metric; null = not measured. */
@Composable
fun CompareBars(label: String, fp32: Double?, int8: Double?, unit: String = "", higherIsBetter: Boolean = true) {
    val max = listOfNotNull(fp32, int8).maxOrNull()?.takeIf { it > 0 } ?: 1.0
    Text(label, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
    listOf("FP32" to fp32, "INT8" to int8).forEach { (name, v) ->
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(name, Modifier.width(44.dp), style = MaterialTheme.typography.labelSmall)
            if (v == null) Text("not yet measured", style = MaterialTheme.typography.labelSmall, color = Color.Gray)
            else {
                Box(Modifier.weight(1f)) {
                    Box(Modifier.fillMaxWidth((v / max).toFloat().coerceIn(0.02f, 1f)).height(14.dp)
                        .background(if (name == "INT8") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.primary))
                }
                Text(" " + fmtNum(v) + unit, Modifier.width(96.dp), style = MaterialTheme.typography.labelSmall)
            }
        }
    }
    if (fp32 != null && int8 != null && fp32 != 0.0) {
        val pct = 100 * (int8 / fp32 - 1)
        val better = if (higherIsBetter) pct >= 0 else pct <= 0
        Text("INT8 vs FP32: %+.1f %%".format(Locale.US, pct), style = MaterialTheme.typography.labelSmall, color = if (better) LockColor else AlertColor)
    }
}

fun fmtNum(v: Double?): String = when {
    v == null -> "–"
    v >= 100 -> "%.0f".format(Locale.US, v)
    v >= 10 -> "%.1f".format(Locale.US, v)
    else -> "%.3f".format(Locale.US, v)
}
