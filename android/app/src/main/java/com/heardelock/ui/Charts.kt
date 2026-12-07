package com.heardelock.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.AudioViz
import java.util.Locale

/** Caption under a chart. */
@Composable
private fun ChartCaption(text: String) = Text(text, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
    modifier = Modifier.padding(top = 4.dp))

/** Waveform envelope of [samples]; [highlight] (seconds) is shaded, e.g. the annotated locking melody. */
@Composable
fun WaveformView(samples: ShortArray, highlight: Pair<Double, Double>? = null, height: Dp = 96.dp, markers: List<Double> = emptyList()) {
    val env = remember(samples) { AudioViz.envelope(samples, 400) }
    val dur = samples.size.toDouble() / AudioConfig.SAMPLE_RATE
    val line = MaterialTheme.colorScheme.primary
    val ok = LocalStatusColors.current.success; val alert = LocalStatusColors.current.error
    Canvas(Modifier.fillMaxWidth().height(height).clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant)) {
        val (lo, hi) = env
        highlight?.let { (s, e) ->
            drawRect(ok.copy(alpha = 0.22f), Offset((s / dur * size.width).toFloat(), 0f),
                Size(((e - s) / dur * size.width).toFloat().coerceAtLeast(2f), size.height))
        }
        val mid = size.height / 2
        for (i in lo.indices) {
            val x = i * size.width / lo.size
            drawLine(line, Offset(x, mid - hi[i] * mid), Offset(x, mid - lo[i] * mid), strokeWidth = 1.5f)
        }
        markers.forEach { t -> val x = (t / dur * size.width).toFloat(); drawLine(alert, Offset(x, 0f), Offset(x, size.height), strokeWidth = 3f) }
    }
    ChartCaption("0 – %.1f s".format(Locale.US, dur) + (highlight?.let { "  ·  highlighted melody %.2f–%.2f s".format(Locale.US, it.first, it.second) } ?: ""))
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
    if (bmp == null) BodyNote("Recording too short for a spectrogram")
    else Image(bmp, "log-mel spectrogram", Modifier.fillMaxWidth().height(height).clip(RoundedCornerShape(12.dp)),
        contentScale = ContentScale.FillBounds, filterQuality = FilterQuality.None)
    ChartCaption("Log-mel spectrogram: 64 mel bands, 0–8 kHz (low → high), the classifier's input")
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
                        melody: Pair<Double, Double>? = null, events: List<Double> = emptyList(), height: Dp = 120.dp) {
    val line = MaterialTheme.colorScheme.primary
    val ok = LocalStatusColors.current.success; val alert = LocalStatusColors.current.error
    val dash = MaterialTheme.colorScheme.outline
    Canvas(Modifier.fillMaxWidth().height(height).clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant)) {
        val dur = durationS.coerceAtLeast(1.0)
        fun x(t: Double) = (t / dur * size.width).toFloat()
        fun y(p: Float) = size.height * (1 - p)
        melody?.let { (s, e) -> drawRect(ok.copy(alpha = 0.22f), Offset(x(s), 0f), Size((x(e) - x(s)).coerceAtLeast(2f), size.height)) }
        drawLine(dash, Offset(0f, y(threshold)), Offset(size.width, y(threshold)), strokeWidth = 2f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f)))
        for (i in pLock.indices) {
            val cx = x(windowStarts[i] + 1.0)
            if (i > 0) drawLine(line, Offset(x(windowStarts[i - 1] + 1.0), y(pLock[i - 1])), Offset(cx, y(pLock[i])), strokeWidth = 2f)
            drawCircle(if (pLock[i] >= threshold) ok else line, 4.5f, Offset(cx, y(pLock[i])))
        }
        events.forEach { t -> drawLine(alert, Offset(x(t), 0f), Offset(x(t), size.height), strokeWidth = 3f) }
    }
    ChartCaption("p(lock) per 1 s window · dashed: threshold %.2f · red line: confirmed lock event · green band: annotated melody".format(Locale.US, threshold))
}

/** 2x2 confusion matrix: rows = true class, columns = predicted class; correct cells green, errors red. */
@Composable
fun ConfusionMatrixView(cm: List<List<Int>>, labels: List<String> = AudioConfig.CLASS_LABELS) {
    val max = cm.flatten().maxOrNull()?.coerceAtLeast(1) ?: 1
    val ok = LocalStatusColors.current.success; val alert = LocalStatusColors.current.error
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row { Spacer(Modifier.width(84.dp)); labels.forEach { Text("predicted\n$it", Modifier.weight(1f), style = MaterialTheme.typography.labelSmall,
            textAlign = TextAlign.Center, color = MaterialTheme.colorScheme.onSurfaceVariant) } }
        cm.forEachIndexed { i, row ->
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("true\n${labels[i]}", Modifier.width(80.dp), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                row.forEachIndexed { j, v ->
                    val c = if (i == j) ok else alert
                    Box(Modifier.weight(1f).height(48.dp).clip(RoundedCornerShape(10.dp)).background(c.copy(alpha = if (v == 0) 0.06f else 0.18f + 0.42f * kotlin.math.sqrt(v.toFloat() / max))),
                        contentAlignment = Alignment.Center) {
                        Text("$v", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurface)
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
    val track = MaterialTheme.colorScheme.surfaceVariant
    val status = LocalStatusColors.current
    Column(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label, style = MaterialTheme.typography.labelLarge)
        listOf(Triple("FP32", fp32, MaterialTheme.colorScheme.tertiary), Triple("INT8", int8, MaterialTheme.colorScheme.primary)).forEach { (name, v, color) ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(name, Modifier.width(44.dp), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                if (v == null) Text("not yet measured", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                else {
                    Canvas(Modifier.weight(1f).height(14.dp)) {
                        val r = CornerRadius(size.height / 2, size.height / 2)
                        drawRoundRect(track, cornerRadius = r)
                        drawRoundRect(color, size = size.copy(width = size.width * (v / max).toFloat().coerceIn(0.02f, 1f)), cornerRadius = r)
                    }
                    Text(fmtNum(v) + unit, Modifier.width(88.dp), style = MaterialTheme.typography.labelMedium, textAlign = TextAlign.End)
                }
            }
        }
        if (fp32 != null && int8 != null && fp32 != 0.0) {
            val pct = 100 * (int8 / fp32 - 1)
            val better = if (higherIsBetter) pct >= 0 else pct <= 0
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(6.dp).clip(CircleShape).background(if (better) status.success else status.error))
                Spacer(Modifier.width(6.dp))
                Text("INT8 vs FP32: %+.1f %%".format(Locale.US, pct), style = MaterialTheme.typography.labelSmall, color = if (better) status.success else status.error)
            }
        }
    }
}

fun fmtNum(v: Double?): String = when {
    v == null -> "–"
    v >= 100 -> "%.0f".format(Locale.US, v)
    v >= 10 -> "%.1f".format(Locale.US, v)
    else -> "%.3f".format(Locale.US, v)
}
