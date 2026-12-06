package com.heardelock.data

import android.content.Context
import com.heardelock.sensors.BarometerDoorDetector
import com.heardelock.sensors.MagneticDoorDetector
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

enum class SensorStrategy(val label: String) {
    BAROMETER("Barometer (primary)"),
    MAGNETIC_FRAME("Magnetometer door-frame crossing (dip + level change)"),
    MAGNETOMETER("Magnetometer deviation (legacy)"),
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
    /** Configuration D: magnetic onsets count only with recent walking (step within 10 s). */
    val magMotionGate: Boolean,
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
            magMotionGate = prefs.getBoolean("magMotionGate", false),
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
    fun setFrameThresholds(dip: Double, dir: Double, summary: String) = edit {
        putFloat("frameDip", dip.toFloat()); putFloat("frameDir", dir.toFloat()); putBoolean("frameCalibrated", true); putString("magSummary", summary)
    }
    fun setMagneticMotionGate(on: Boolean) = edit { putBoolean("magMotionGate", on) }
    /** Shadow-mode settings only: these keys are never read by the production trigger. */
    fun setShadowEnabled(on: Boolean) = edit { putBoolean("shadowEnabled", on) }
    fun setShadowThresholds(dip: Double, step: Double, rebound: Double, margin: Double) = edit {
        putFloat("shadowDip", dip.toFloat()); putFloat("shadowStep", step.toFloat()); putFloat("shadowRebound", rebound.toFloat()); putFloat("shadowMargin", margin.toFloat())
    }
    fun resetShadowThresholds() = edit { listOf("shadowDip", "shadowStep", "shadowRebound", "shadowMargin").forEach { remove(it) } }
    fun setMeasuredMicStart(ms: Double) = edit { putFloat("micStartMs", ms.toFloat()) }
    fun resetCalibration() = edit {
        listOf("baroRate", "baroDelta", "baroStd", "baroCalibrated", "feasibilitySummary", "magThr", "magCalibrated", "magSummary", "magMotionGate", "frameDip", "frameDir", "frameCalibrated").forEach { remove(it) }
    }
}
