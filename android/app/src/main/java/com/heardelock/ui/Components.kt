package com.heardelock.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/* ------------------------------------------------------------------------------------------------------------------
 * Shared UI components of the HearDeLock design system (see Theme.kt). Every screen is built from these, so spacing,
 * card style, status colours and button sizes are the same everywhere.
 * ---------------------------------------------------------------------------------------------------------------- */

/** Semantic tone for pills, notes and highlights. */
enum class Tone { Neutral, Info, Success, Warning, Error }

@Composable
fun toneColor(t: Tone): Color = LocalStatusColors.current.let { c ->
    when (t) { Tone.Neutral -> c.neutral; Tone.Info -> c.info; Tone.Success -> c.success; Tone.Warning -> c.warning; Tone.Error -> c.error }
}

/** Standard scrollable screen body: 16 dp side margins, 12 dp between cards. */
@Composable
fun ScreenColumn(content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp), content = { content(); Spacer(Modifier.height(12.dp)) })
}

/** Screen title block. */
@Composable
fun ScreenHeader(title: String, subtitle: String? = null) {
    Column(Modifier.fillMaxWidth().padding(top = 4.dp, bottom = 2.dp)) {
        Text(title, style = MaterialTheme.typography.headlineSmall, color = MaterialTheme.colorScheme.onBackground)
        subtitle?.let { Spacer(Modifier.height(4.dp)); Text(it, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
}

/** White card with a subtle border and rounded corners (the app's only card style). */
@Composable
fun AppCard(modifier: Modifier = Modifier, contentPadding: PaddingValues = PaddingValues(16.dp), content: @Composable ColumnScope.() -> Unit) {
    Card(modifier.fillMaxWidth(), shape = MaterialTheme.shapes.medium,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp)) {
        Column(Modifier.padding(contentPadding), verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
    }
}

/** Titled card. [icon] and [trailing] are optional. */
@Composable
fun SectionCard(title: String, modifier: Modifier = Modifier, subtitle: String? = null, icon: ImageVector? = null,
                trailing: (@Composable () -> Unit)? = null, content: @Composable ColumnScope.() -> Unit) {
    AppCard(modifier.padding(vertical = 2.dp)) {
        CardTitle(title, subtitle, icon, trailing)
        content()
    }
}

@Composable
private fun CardTitle(title: String, subtitle: String?, icon: ImageVector?, trailing: (@Composable () -> Unit)?) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        icon?.let { IconBadge(it); Spacer(Modifier.width(12.dp)) }
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurface)
            subtitle?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        trailing?.invoke()
    }
}

/** Icon in a soft tinted circle. */
@Composable
fun IconBadge(icon: ImageVector, tone: Tone = Tone.Info, size: Dp = 36.dp) {
    val c = toneColor(tone)
    Box(Modifier.size(size).clip(CircleShape).background(c.copy(alpha = 0.12f)), contentAlignment = Alignment.Center) {
        Icon(icon, null, Modifier.size(size * 0.55f), tint = c)
    }
}

/** Card whose body opens and closes (secondary / advanced content). */
@Composable
fun ExpandableCard(title: String, subtitle: String? = null, icon: ImageVector? = null, initiallyExpanded: Boolean = false,
                   content: @Composable ColumnScope.() -> Unit) {
    var open by rememberSaveable(title) { mutableStateOf(initiallyExpanded) }
    AppCard(Modifier.padding(vertical = 2.dp), contentPadding = PaddingValues(0.dp)) {
        Row(Modifier.fillMaxWidth().clickable { open = !open }.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            icon?.let { IconBadge(it, Tone.Neutral); Spacer(Modifier.width(12.dp)) }
            Column(Modifier.weight(1f)) {
                Text(title, style = MaterialTheme.typography.titleMedium)
                subtitle?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            }
            Icon(if (open) Icons.Filled.KeyboardArrowUp else Icons.Filled.KeyboardArrowDown, if (open) "Collapse" else "Expand",
                tint = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        AnimatedVisibility(open) {
            Column(Modifier.padding(start = 16.dp, end = 16.dp, bottom = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
        }
    }
}

/** Label / value row. Short values sit on the right; long values are stacked under the label (easier to read). */
@Composable
fun StatusRow(label: String, value: String, highlight: Color? = null) {
    if (value.length > 30) {
        Column(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value, style = MaterialTheme.typography.bodyMedium, fontWeight = if (highlight != null) FontWeight.SemiBold else FontWeight.Medium,
                color = highlight ?: MaterialTheme.colorScheme.onSurface)
        }
        return
    }
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), verticalAlignment = Alignment.Top, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(label, Modifier.weight(0.42f), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, Modifier.weight(0.58f), style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.End,
            fontWeight = if (highlight != null) FontWeight.SemiBold else FontWeight.Medium, color = highlight ?: MaterialTheme.colorScheme.onSurface)
    }
}

/** Thin divider between groups inside a card. */
@Composable
fun CardDivider() = HorizontalDivider(Modifier.padding(vertical = 4.dp), color = MaterialTheme.colorScheme.outlineVariant)

/** Small heading inside a card. */
@Composable
fun SubHeading(text: String) = Text(text, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
    modifier = Modifier.padding(top = 4.dp))

/** Secondary explanatory text. */
@Composable
fun BodyNote(text: String) = Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)

/** Rounded status pill with a coloured dot. */
@Composable
fun StatusPill(text: String, tone: Tone = Tone.Neutral) {
    val c = toneColor(tone)
    Surface(shape = CircleShape, color = c.copy(alpha = 0.12f)) {
        Row(Modifier.padding(horizontal = 10.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).clip(CircleShape).background(c))
            Spacer(Modifier.width(6.dp))
            Text(text, style = MaterialTheme.typography.labelMedium, color = c, fontWeight = FontWeight.SemiBold)
        }
    }
}

/** Tinted note box for important information (warnings, confirmations, explanations). */
@Composable
fun InfoNote(text: String, tone: Tone = Tone.Info, icon: ImageVector? = null, action: (@Composable RowScope.() -> Unit)? = null) {
    val c = toneColor(tone)
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(c.copy(alpha = 0.10f)).padding(12.dp),
        verticalAlignment = Alignment.CenterVertically) {
        icon?.let { Icon(it, null, Modifier.size(20.dp), tint = c); Spacer(Modifier.width(10.dp)) }
        Text(text, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurface)
        action?.invoke(this)
    }
}

/** One key figure: label above a large value, optional caption. */
@Composable
fun MetricTile(label: String, value: String, modifier: Modifier = Modifier, caption: String? = null, tone: Tone? = null) {
    Column(modifier.clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(12.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(2.dp))
        Text(value, style = MetricTextStyle, color = tone?.let { toneColor(it) } ?: MaterialTheme.colorScheme.onSurface)
        caption?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
}

/** Two metric tiles side by side. */
@Composable
fun MetricRow(vararg tiles: Triple<String, String, String?>) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        tiles.forEach { (l, v, c) -> MetricTile(l, v, Modifier.weight(1f), c) }
    }
}

/** Full-width primary action (56 dp). */
@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null,
                  destructive: Boolean = false) {
    Button(onClick, modifier.fillMaxWidth().heightIn(min = 56.dp), enabled = enabled, shape = RoundedCornerShape(16.dp),
        colors = if (destructive) ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error, contentColor = MaterialTheme.colorScheme.onError)
                 else ButtonDefaults.buttonColors()) {
        icon?.let { Icon(it, null, Modifier.size(20.dp)); Spacer(Modifier.width(8.dp)) }
        Text(text, style = MaterialTheme.typography.labelLarge, fontSize = 16.sp)
    }
}

/** Secondary action (outlined, 48 dp). */
@Composable
fun SecondaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null) {
    OutlinedButton(onClick, modifier.heightIn(min = 48.dp), enabled = enabled, shape = RoundedCornerShape(14.dp),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)) {
        icon?.let { Icon(it, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)) }
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

/** Low-emphasis action. */
@Composable
fun QuietButton(text: String, onClick: () -> Unit, enabled: Boolean = true, color: Color? = null) {
    TextButton(onClick, enabled = enabled) { Text(text, style = MaterialTheme.typography.labelLarge, color = color ?: Color.Unspecified) }
}

/** Single-choice chips (e.g. Hand / Pocket). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ChoiceChips(options: List<Pair<String, String>>, selected: String?, onSelect: (String) -> Unit, enabled: Boolean = true) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        options.forEach { (key, label) ->
            FilterChip(selected == key, { onSelect(key) }, { Text(label) }, enabled = enabled,
                leadingIcon = if (selected == key) ({ Icon(Icons.Filled.Check, null, Modifier.size(16.dp)) }) else null,
                shape = RoundedCornerShape(10.dp),
                colors = FilterChipDefaults.filterChipColors(selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                    selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer, selectedLeadingIconColor = MaterialTheme.colorScheme.onPrimaryContainer))
        }
    }
}

/** Settings-style row: icon, title, subtitle and an optional trailing element; clickable when [onClick] is set. */
@Composable
fun ListRow(title: String, subtitle: String? = null, icon: ImageVector? = null, tone: Tone = Tone.Info, onClick: (() -> Unit)? = null,
            trailing: (@Composable () -> Unit)? = null) {
    Row(Modifier.fillMaxWidth().let { if (onClick != null) it.clickable(onClick = onClick) else it }.padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically) {
        icon?.let { IconBadge(it, tone, 32.dp); Spacer(Modifier.width(12.dp)) }
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            subtitle?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        trailing?.invoke()
    }
}

/** Monospaced text for reports and logs. */
@Composable
fun Mono(text: String, size: Int = 12) = Text(text, fontFamily = FontFamily.Monospace, fontSize = size.sp, lineHeight = (size * 1.35).sp,
    color = MaterialTheme.colorScheme.onSurface)

/** Report / log panel: monospaced text on a tinted background. */
@Composable
fun MonoPanel(text: String, size: Int = 10) {
    Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(12.dp)) { Mono(text, size) }
}

/** Auto-scaling line chart of (x, y) points with a soft area fill and light grid. */
@Composable
fun LineChart(points: List<Pair<Double, Double>>, modifier: Modifier = Modifier, height: Dp = 160.dp, color: Color = MaterialTheme.colorScheme.primary, unit: String = "") {
    val grid = MaterialTheme.colorScheme.outlineVariant
    val bg = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f)
    Column(modifier.fillMaxWidth()) {
        if (points.size < 2) {
            Box(Modifier.fillMaxWidth().height(height).clip(RoundedCornerShape(12.dp)).background(bg), contentAlignment = Alignment.Center) {
                Text("Waiting for measurements…", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            return@Column
        }
        val minY = points.minOf { it.second }; val maxY = points.maxOf { it.second }
        val span = (maxY - minY).takeIf { it > 1e-9 } ?: 1e-3
        val minX = points.first().first; val maxX = points.last().first
        Row(Modifier.fillMaxWidth().padding(bottom = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Now %.1f $unit".format(Locale.US, points.last().second), style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold, color = color)
            Text("range %.1f–%.1f $unit · last %.0f s".format(Locale.US, minY, maxY, maxX - minX), style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Canvas(Modifier.fillMaxWidth().height(height).clip(RoundedCornerShape(12.dp)).background(bg)) {
            val w = size.width; val h = size.height; val pad = 8f
            for (k in 1..3) { val y = h * k / 4; drawLine(grid, Offset(0f, y), Offset(w, y), strokeWidth = 1f) }
            fun px(x: Double) = ((x - minX) / (maxX - minX).coerceAtLeast(1e-6) * w).toFloat()
            fun py(y: Double) = (pad + (h - 2 * pad) * (1 - (y - minY) / span)).toFloat()
            val line = Path(); val area = Path()
            points.forEachIndexed { i, (x, y) ->
                if (i == 0) { line.moveTo(px(x), py(y)); area.moveTo(px(x), h); area.lineTo(px(x), py(y)) }
                else { line.lineTo(px(x), py(y)); area.lineTo(px(x), py(y)) }
            }
            area.lineTo(px(maxX), h); area.close()
            drawPath(area, color.copy(alpha = 0.10f))
            drawPath(line, color, style = Stroke(width = 2.5f))
        }
    }
}

/** Horizontal probability bars (one per class). */
@Composable
fun ProbabilityBars(probs: Map<String, Float>) {
    val bar = MaterialTheme.colorScheme.primary
    val track = MaterialTheme.colorScheme.surfaceVariant
    probs.forEach { (k, v) ->
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 2.dp)) {
            Text(k, Modifier.width(80.dp), style = MaterialTheme.typography.bodySmall)
            Canvas(Modifier.weight(1f).height(10.dp)) {
                val r = CornerRadius(size.height / 2, size.height / 2)
                drawRoundRect(track, cornerRadius = r)
                drawRoundRect(bar, size = size.copy(width = size.width * v.coerceIn(0f, 1f)), cornerRadius = r)
            }
            Text(" %.2f".format(Locale.US, v), Modifier.width(48.dp), style = MaterialTheme.typography.bodySmall, textAlign = TextAlign.End)
        }
    }
}

fun fmtTime(ms: Long?): String = ms?.let { SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date(it)) } ?: "—"

/** Readable date and time, e.g. "Mon 7 Dec · 15:47". */
fun fmtFriendly(ms: Long?): String = ms?.let { SimpleDateFormat("EEE d MMM · HH:mm", Locale.getDefault()).format(Date(it)) } ?: "—"

fun shareFile(context: Context, file: File, mime: String) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
    val intent = Intent(Intent.ACTION_SEND).setType(mime).putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(intent, "Export ${file.name}"))
}

object Perms {
    /**
     * Requested at runtime. Location only for the home Wi-Fi SSID. ACTIVITY_RECOGNITION is OPTIONAL: it only enables the
     * step detector's walking context; monitoring starts and works the same when it is denied (only RECORD_AUDIO is required).
     */
    val all = arrayOf(
        Manifest.permission.RECORD_AUDIO,
        Manifest.permission.POST_NOTIFICATIONS,
        Manifest.permission.ACCESS_FINE_LOCATION,
        Manifest.permission.ACCESS_COARSE_LOCATION,
        Manifest.permission.ACTIVITY_RECOGNITION,
    )
    val descriptions = mapOf(
        Manifest.permission.RECORD_AUDIO to "Microphone — listens briefly after a doorway crossing, and records in Collect",
        Manifest.permission.POST_NOTIFICATIONS to "Notifications — alerts and the monitoring notification",
        Manifest.permission.ACCESS_FINE_LOCATION to "Precise location — only used to read your home Wi-Fi name",
        Manifest.permission.ACCESS_COARSE_LOCATION to "Approximate location — requested together with precise location",
        Manifest.permission.ACTIVITY_RECOGNITION to "Physical activity (optional: walking context only)",
    )
    /** Short titles for the Settings list. */
    val titles = mapOf(
        Manifest.permission.RECORD_AUDIO to "Microphone",
        Manifest.permission.POST_NOTIFICATIONS to "Notifications",
        Manifest.permission.ACCESS_FINE_LOCATION to "Precise location",
        Manifest.permission.ACCESS_COARSE_LOCATION to "Approximate location",
        Manifest.permission.ACTIVITY_RECOGNITION to "Physical activity",
    )
    fun granted(ctx: Context, p: String) = ctx.checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED
}
