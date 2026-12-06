package com.heardelock.service

import com.heardelock.context.WifiSnapshot
import com.heardelock.data.SensorStrategy
import com.heardelock.events.DoorEventState
import com.heardelock.ml.Prediction
import com.heardelock.sensors.DetectorState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Everything the UI shows about monitoring. Keeps four things separate on purpose:
 * armed (user intent), service running (microphone-capable FGS), microphone recording (AudioRecord
 * actually capturing), classifier running (a model is loaded and windows are being classified).
 */
data class MonitoringStatus(
    val armed: Boolean = false,
    val serviceRunning: Boolean = false,
    val serviceTypes: String = "",
    val strategy: SensorStrategy = SensorStrategy.BAROMETER,
    val strategyNote: String = "",
    val barometerAvailable: Boolean? = null,
    val magnetometerAvailable: Boolean? = null,
    val stepAvailable: Boolean? = null,
    val pressureHpa: Double? = null,
    val pressureRateHz: Double = 0.0,
    val magneticUt: Double? = null,
    val magneticRateHz: Double = 0.0,
    val detectorState: DetectorState = DetectorState.IDLE,
    val detectorFeatures: String = "",
    val wifi: WifiSnapshot = WifiSnapshot(),
    val walking: Boolean? = null,
    val lastStepElapsedMs: Long? = null,
    val doorState: DoorEventState = DoorEventState.ARMED,
    val episode: String? = null,
    val micRecording: Boolean = false,
    val micReason: String? = null,
    val micSource: String? = null,
    val micStartLatencyMs: Double? = null,
    /** Android is currently silencing (zero-filling) the capture; should never happen from the microphone FGS. */
    val micSilenced: Boolean = false,
    val classifierRunning: Boolean = false,
    val modelStatus: String = "",
    val onsetCount: Int = 0,
    /** 1 s audio windows classified (or analysed without a model) since monitoring started. */
    val windowsAnalysed: Int = 0,
    val lastOnsetElapsedMs: Long? = null,
    val audioLevelDb: Double? = null,
    val audioFloorDb: Double? = null,
    val lastPrediction: Prediction? = null,
    val lastPredictionWallMs: Long? = null,
    val lastEventTitle: String? = null,
    val lastEventWallMs: Long? = null,
    /** EXPERIMENTAL shadow logging is running (logging only; it never starts the microphone). */
    val shadowActive: Boolean = false,
    val shadowCounts: com.heardelock.shadow.ShadowMonitor.Counts? = null,
    val shadowOrdinary: Boolean = false,
)

/** Process-wide live state shared by the service and the UI, plus a bounded diagnostic log. */
class MonitoringStatusStore {
    private val _status = MutableStateFlow(MonitoringStatus())
    val status: StateFlow<MonitoringStatus> = _status
    fun update(block: (MonitoringStatus) -> MonitoringStatus) = _status.update(block)

    private val _log = MutableStateFlow<List<String>>(emptyList())
    val log: StateFlow<List<String>> = _log
    private val fmt = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    fun log(msg: String) { val line = "${fmt.format(Date())}  $msg"; _log.update { (listOf(line) + it).take(300) } }

    /** Recent samples for live graphs (elapsed seconds, value). */
    val pressureSeries = SeriesBuffer(1200)
    val magneticSeries = SeriesBuffer(1200)
}

class SeriesBuffer(private val capacity: Int) {
    private val _data = MutableStateFlow<List<Pair<Double, Double>>>(emptyList())
    val data: StateFlow<List<Pair<Double, Double>>> = _data
    private val pending = ArrayList<Pair<Double, Double>>()
    private var lastPublish = 0L
    @Synchronized fun add(tSec: Double, v: Double) {
        pending += tSec to v
        val now = System.currentTimeMillis()
        if (now - lastPublish > 200) {
            lastPublish = now
            val merged = (_data.value + pending).takeLast(capacity)
            pending.clear(); _data.value = merged
        }
    }
    @Synchronized fun clear() { pending.clear(); _data.value = emptyList() }
}
