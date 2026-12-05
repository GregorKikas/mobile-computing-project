package com.heardelock.data

import android.content.Context
import com.heardelock.sensors.BarometerDoorDetector
import com.heardelock.sensors.MagneticDoorDetector
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

enum class SensorStrategy(val label: String) {
    BAROMETER("Barometer (primary)"),
    MAGNETOMETER("Magnetometer (fallback)"),
    WIFI_ONLY("Wi-Fi context only (no door sensor)"),
}

data class Settings(
    val homeSsid: String?,
    val phonePosition: String,
    val doorId: String,
    val strategy: SensorStrategy,
    val baro: BarometerDoorDetector.Params,
    val mag: MagneticDoorDetector.Params,
    val baroCalibrated: Boolean,
    val magCalibrated: Boolean,
    val feasibilitySummary: String?,
    val magCalibrationSummary: String?,
    val measuredMicStartMs: Double?,
)

class SettingsRepository(context: Context) {
    private val prefs = context.getSharedPreferences("heardelock", Context.MODE_PRIVATE)
    private val _settings = MutableStateFlow(load())
    val settings: StateFlow<Settings> = _settings
    val current get() = _settings.value

    private fun load(): Settings {
        val d = BarometerDoorDetector.Params()
        val m = MagneticDoorDetector.Params()
        return Settings(
            homeSsid = prefs.getString("homeSsid", null),
            phonePosition = prefs.getString("phonePosition", "pocket")!!,
            doorId = prefs.getString("doorId", "door_A")!!,
            strategy = runCatching { SensorStrategy.valueOf(prefs.getString("strategy", "BAROMETER")!!) }.getOrDefault(SensorStrategy.BAROMETER),
            baro = d.copy(
                onsetRateHpaPerS = prefs.getFloat("baroRate", d.onsetRateHpaPerS.toFloat()).toDouble(),
                onsetDeltaHpa = prefs.getFloat("baroDelta", d.onsetDeltaHpa.toFloat()).toDouble(),
                confirmStdHpa = prefs.getFloat("baroStd", d.confirmStdHpa.toFloat()).toDouble(),
            ),
            mag = m.copy(thresholdUt = prefs.getFloat("magThr", m.thresholdUt.toFloat()).toDouble()),
            baroCalibrated = prefs.getBoolean("baroCalibrated", false),
            magCalibrated = prefs.getBoolean("magCalibrated", false),
            feasibilitySummary = prefs.getString("feasibilitySummary", null),
            magCalibrationSummary = prefs.getString("magSummary", null),
            measuredMicStartMs = prefs.getFloat("micStartMs", -1f).takeIf { it >= 0 }?.toDouble(),
        )
    }

    private fun edit(block: android.content.SharedPreferences.Editor.() -> Unit) {
        prefs.edit().apply(block).apply()
        _settings.value = load()
    }

    fun setHomeSsid(ssid: String?) = edit { if (ssid.isNullOrBlank()) remove("homeSsid") else putString("homeSsid", ssid.trim()) }
    fun setPhonePosition(p: String) = edit { putString("phonePosition", p) }
    fun setDoorId(id: String) = edit { putString("doorId", id.trim().ifEmpty { "door_A" }) }
    fun setStrategy(s: SensorStrategy) = edit { putString("strategy", s.name) }
    fun setBarometerThresholds(rate: Double?, delta: Double?, std: Double?, summary: String) = edit {
        rate?.let { putFloat("baroRate", it.toFloat()) }
        delta?.let { putFloat("baroDelta", it.toFloat()) }
        std?.let { putFloat("baroStd", it.toFloat()) }
        putBoolean("baroCalibrated", true)
        putString("feasibilitySummary", summary)
    }
    fun setMagneticThreshold(thr: Double, summary: String) = edit {
        putFloat("magThr", thr.toFloat()); putBoolean("magCalibrated", true); putString("magSummary", summary)
    }
    fun setMeasuredMicStart(ms: Double) = edit { putFloat("micStartMs", ms.toFloat()) }
    fun resetCalibration() = edit {
        listOf("baroRate", "baroDelta", "baroStd", "baroCalibrated", "feasibilitySummary", "magThr", "magCalibrated", "magSummary").forEach { remove(it) }
    }
}
