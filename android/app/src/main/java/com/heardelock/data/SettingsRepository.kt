package com.heardelock.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Door-sensor strategy used by monitoring. The only production option is [MAGNETIC_FRAME], the combined magnetic
 * doorway-crossing detector (dip detector + level-change detector, evaluated and accepted on 2026-12-06); it is the
 * default on a fresh installation. [WIFI_ONLY] is never selectable: monitoring falls back to it only on a phone without
 * a magnetometer. The barometer and |B|-deviation strategies were removed from the app on 2026-12-07; a stored value
 * from older builds ("BAROMETER", "MAGNETOMETER", ...) is never rewritten and simply maps to [DEFAULT].
 */
enum class SensorStrategy(val label: String, val production: Boolean = false) {
    MAGNETIC_FRAME("Combined magnetic doorway-crossing detector (dip + level change)", production = true),
    WIFI_ONLY("Wi-Fi context only (no magnetometer on this phone)");

    companion object {
        val DEFAULT = MAGNETIC_FRAME
        /** Production strategies (shown in Settings). */
        val SELECTABLE: List<SensorStrategy> get() = entries.filter { it.production }
        /**
         * The strategy monitoring uses for a stored preference value. A missing (fresh installation), unknown or
         * non-production value maps to [DEFAULT]. The stored value itself is never rewritten.
         */
        fun forMonitoring(stored: String?): SensorStrategy = entries.firstOrNull { it.name == stored && it.production } ?: DEFAULT
    }
}

/**
 * Phone position recorded with each Collect recording. New recordings offer Hand and Pocket only (Bag was removed on
 * 2026-12-07). Existing recordings keep whatever their metadata says (including "bag"): their metadata is never rewritten.
 */
object PhonePosition {
    val SELECTABLE = listOf("hand", "pocket")
    const val DEFAULT = "pocket"
    /** Position used for new recordings: a stored value that is no longer offered (e.g. "bag") maps to [DEFAULT]. */
    fun forNewRecordings(stored: String?): String = stored?.takeIf { it in SELECTABLE } ?: DEFAULT
}

data class Settings(
    val homeSsid: String?,
    val phonePosition: String,
    val doorId: String,
    val strategy: SensorStrategy,
    /** Summary of the last applied dip-detector calibration (pref key "magSummary"). */
    val frameCalibrationSummary: String?,
    val measuredMicStartMs: Double?,
    /** Dip-detector thresholds (calibrated per door on the Door sensor tab, or the defaults 8.0 / +1.8 µT). */
    val frame: com.heardelock.sensors.MagneticFrameDetector.Params,
    val frameCalibrated: Boolean,
    /** EXPERIMENTAL shadow logging (never a production trigger; separate keys, never applied automatically). */
    val shadowEnabled: Boolean,
    val shadow: com.heardelock.sensors.MagneticStepCrossingDetector.Params,
)

class SettingsRepository(context: Context) {
    private val prefs = context.getSharedPreferences("heardelock", Context.MODE_PRIVATE)
    private val _settings = MutableStateFlow(load())
    val settings: StateFlow<Settings> = _settings
    val current get() = _settings.value

    private fun load(): Settings {
        return Settings(
            homeSsid = prefs.getString("homeSsid", null),
            phonePosition = PhonePosition.forNewRecordings(prefs.getString("phonePosition", null)),
            doorId = prefs.getString("doorId", "door_A")!!,
            strategy = SensorStrategy.forMonitoring(prefs.getString("strategy", null)),
            frameCalibrationSummary = prefs.getString("magSummary", null),
            measuredMicStartMs = prefs.getFloat("micStartMs", -1f).takeIf { it >= 0 }?.toDouble(),
            frame = com.heardelock.sensors.MagneticFrameDetector.Params().let { f -> f.copy(
                dipThresholdUt = prefs.getFloat("frameDip", f.dipThresholdUt.toFloat()).toDouble(),
                directionThresholdUt = prefs.getFloat("frameDir", f.directionThresholdUt.toFloat()).toDouble()) },
            frameCalibrated = prefs.getBoolean("frameCalibrated", false),
            shadowEnabled = prefs.getBoolean("shadowEnabled", false),
            shadow = com.heardelock.shadow.ShadowMonitor.PROVISIONAL.let { p -> p.copy(
                dipMinUt = prefs.getFloat("shadowDip", p.dipMinUt.toFloat()).toDouble(),
                stepMinUt = prefs.getFloat("shadowStep", p.stepMinUt.toFloat()).toDouble(),
                reboundMinUt = prefs.getFloat("shadowRebound", p.reboundMinUt.toFloat()).toDouble(),
                directionMarginUt = prefs.getFloat("shadowMargin", p.directionMarginUt.toFloat()).toDouble()) },
        )
    }

    private fun edit(block: android.content.SharedPreferences.Editor.() -> Unit) {
        prefs.edit().apply(block).apply()
        _settings.value = load()
    }

    fun setHomeSsid(ssid: String?) = edit { if (ssid.isNullOrBlank()) remove("homeSsid") else putString("homeSsid", ssid.trim()) }
    fun setPhonePosition(p: String) = edit { if (p in PhonePosition.SELECTABLE) putString("phonePosition", p) }
    fun setDoorId(id: String) = edit { putString("doorId", id.trim().ifEmpty { "door_A" }) }
    fun setFrameThresholds(dip: Double, dir: Double, summary: String) = edit {
        putFloat("frameDip", dip.toFloat()); putFloat("frameDir", dir.toFloat()); putBoolean("frameCalibrated", true); putString("magSummary", summary)
    }
    /** Shadow-mode settings only: these keys are never read by the production trigger. */
    fun setShadowEnabled(on: Boolean) = edit { putBoolean("shadowEnabled", on) }
    fun setShadowThresholds(dip: Double, step: Double, rebound: Double, margin: Double) = edit {
        putFloat("shadowDip", dip.toFloat()); putFloat("shadowStep", step.toFloat()); putFloat("shadowRebound", rebound.toFloat()); putFloat("shadowMargin", margin.toFloat())
    }
    fun resetShadowThresholds() = edit { listOf("shadowDip", "shadowStep", "shadowRebound", "shadowMargin").forEach { remove(it) } }
    fun setMeasuredMicStart(ms: Double) = edit { putFloat("micStartMs", ms.toFloat()) }
    /** Removes the dip-detector calibration (back to the defaults) and the keys of the removed legacy strategies. */
    fun resetCalibration() = edit {
        listOf("baroRate", "baroDelta", "baroStd", "baroCalibrated", "feasibilitySummary", "magThr", "magCalibrated", "magSummary", "magMotionGate", "frameDip", "frameDir", "frameCalibrated").forEach { remove(it) }
    }
}
