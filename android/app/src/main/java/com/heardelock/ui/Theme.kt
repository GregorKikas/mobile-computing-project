package com.heardelock.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/*
 * HearDeLock design system: deep teal primary, very light neutral backgrounds, white cards with a subtle border,
 * restrained status colours, Material 3 typography. Light and dark schemes are defined explicitly (no dynamic colour)
 * so the product looks the same on every phone.
 */

private val Teal = Color(0xFF0B6E6B)

private val LightColors = lightColorScheme(
    primary = Teal, onPrimary = Color.White,
    primaryContainer = Color(0xFFCDEBE7), onPrimaryContainer = Color(0xFF00201E),
    secondary = Color(0xFF4A6360), onSecondary = Color.White,
    secondaryContainer = Color(0xFFD9E7E4), onSecondaryContainer = Color(0xFF06201D),
    tertiary = Color(0xFF3F5F7A), onTertiary = Color.White,
    background = Color(0xFFF4F7F6), onBackground = Color(0xFF161D1C),
    surface = Color.White, onSurface = Color(0xFF161D1C),
    surfaceVariant = Color(0xFFEDF2F1), onSurfaceVariant = Color(0xFF4F5B59),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFF8FAF9), surfaceContainer = Color(0xFFF1F5F4),
    surfaceContainerHigh = Color(0xFFEBF0EF), surfaceContainerHighest = Color(0xFFE4EAE9),
    outline = Color(0xFF8A9795), outlineVariant = Color(0xFFDDE5E3),
    error = Color(0xFFB3261E), onError = Color.White, errorContainer = Color(0xFFF9DEDC), onErrorContainer = Color(0xFF410E0B),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFF7DD3CC), onPrimary = Color(0xFF003734),
    primaryContainer = Color(0xFF00504C), onPrimaryContainer = Color(0xFFA9EFE8),
    secondary = Color(0xFFB1CCC8), onSecondary = Color(0xFF1C3532),
    secondaryContainer = Color(0xFF334B48), onSecondaryContainer = Color(0xFFCDE8E4),
    tertiary = Color(0xFFA7C8E7), onTertiary = Color(0xFF0C3148),
    background = Color(0xFF0E1413), onBackground = Color(0xFFDDE4E2),
    surface = Color(0xFF161D1C), onSurface = Color(0xFFDDE4E2),
    surfaceVariant = Color(0xFF222B2A), onSurfaceVariant = Color(0xFFB4C0BE),
    surfaceContainerLowest = Color(0xFF0A0F0E), surfaceContainerLow = Color(0xFF141B1A), surfaceContainer = Color(0xFF19211F),
    surfaceContainerHigh = Color(0xFF1F2826), surfaceContainerHighest = Color(0xFF283130),
    outline = Color(0xFF7E8B89), outlineVariant = Color(0xFF2E3937),
    error = Color(0xFFF2B8B5), onError = Color(0xFF601410), errorContainer = Color(0xFF8C1D18), onErrorContainer = Color(0xFFF9DEDC),
)

/** Semantic status colours (used sparingly: pills, notes, chart highlights). */
@Immutable
data class StatusColors(val success: Color, val warning: Color, val error: Color, val info: Color, val neutral: Color)

private val LightStatus = StatusColors(success = Color(0xFF2E7D4F), warning = Color(0xFFA85F00), error = Color(0xFFB3261E), info = Teal, neutral = Color(0xFF5E6B69))
private val DarkStatus = StatusColors(success = Color(0xFF86D3A3), warning = Color(0xFFF5B85C), error = Color(0xFFF2B8B5), info = Color(0xFF7DD3CC), neutral = Color(0xFFA7B3B1))

val LocalStatusColors = staticCompositionLocalOf { LightStatus }

private val AppTypography = Typography().let { t ->
    t.copy(
        headlineSmall = t.headlineSmall.copy(fontWeight = FontWeight.SemiBold, fontSize = 24.sp, lineHeight = 30.sp),
        titleLarge = t.titleLarge.copy(fontWeight = FontWeight.SemiBold, fontSize = 20.sp),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.SemiBold, fontSize = 16.sp),
        titleSmall = t.titleSmall.copy(fontWeight = FontWeight.SemiBold),
        labelLarge = t.labelLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = 0.2.sp),
        bodyMedium = t.bodyMedium.copy(lineHeight = 20.sp),
        bodySmall = t.bodySmall.copy(lineHeight = 17.sp),
    )
}

private val AppShapes = Shapes(
    extraSmall = RoundedCornerShape(6.dp), small = RoundedCornerShape(10.dp), medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(20.dp), extraLarge = RoundedCornerShape(28.dp),
)

/** Large numeric style for key figures (status tiles, metrics). */
val MetricTextStyle = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 26.sp)

@Composable
fun HearDeLockTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalStatusColors provides if (dark) DarkStatus else LightStatus) {
        MaterialTheme(colorScheme = if (dark) DarkColors else LightColors, typography = AppTypography, shapes = AppShapes, content = content)
    }
}
