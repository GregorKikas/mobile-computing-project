package com.heardelock.sensors

import android.os.Build
import android.os.SystemClock
import com.heardelock.HearDeLockApp
import com.heardelock.context.WifiSnapshot
import com.heardelock.service.SeriesBuffer
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Guided door-sensor feasibility experiment (barometer first, magnetometer recorded alongside).
 * Records raw pressure, magnetic field, step events, Wi-Fi state, protocol phases and manual markers
 * into one trace file. Never touches the microphone.
 */
class FeasibilityExperiment(private val app: HearDeLockApp) {

    enum class Phase(val label: String, val durationSec: Int?, val instruction: String) {
        BASELINE("Baseline", 45, "Keep the phone in its normal carrying position and stay still near the entrance."),
        ENTRANCE_CYCLES("Entrance door ×5", null, "Open and close the ENTRANCE door 5 times. Tap 'Entrance opening' as you start opening and 'Entrance closing' as it shuts."),
        WALKING("Walking", 60, "Walk normally around the home for about one minute."),
        STANDING_SITTING("Standing & sitting", 60, "Stand, sit down, stand up again (normal activity)."),
        INTERIOR_DOORS("Interior doors ×2–3", null, "Open and close 2–3 interior doors, tapping the interior-door markers."),
        DONE("Done", null, "Experiment complete. Analysis below."),
        // Magnetometer fallback calibration segments (optional, any order).
        MAG_CLOSED("Mag: door closed", 10, "Stand at the closed entrance door, phone in normal position."),
        MAG_OPENING("Mag: opening", null, "Open the entrance door, then press Stop segment."),
        MAG_OPEN("Mag: door open", 10, "Stand in the open doorway."),
        MAG_CLOSING("Mag: closing", null, "Close the entrance door, then press Stop segment."),
        MAG_AWAY("Mag: away from door", 15, "Walk to the middle of the home."),
        FREE("Free recording", null, "Recording without a protocol phase."),
    }

    data class UiState(
        val running: Boolean = false,
        val phase: Phase = Phase.BASELINE,
        val phaseRemainingSec: Int? = null,
        val elapsedSec: Double = 0.0,
        val features: PressureFeatureSnapshot? = null,
        val magneticUt: Double? = null,
        val pressureHz: Double = 0.0,
        val magneticHz: Double = 0.0,
        val steps: Int = 0,
        val markerCounts: Map<String, Int> = emptyMap(),
        val availability: SensorAvailability? = null,
        val wifi: WifiSnapshot? = null,
        val savedTrace: File? = null,
        val reportMarkdown: String? = null,
        val baroReport: FeasibilityAnalyzer.Report? = null,
        val magReport: FeasibilityAnalyzer.Report? = null,
        val replay: List<ReplayEvaluator.ConfigResult>? = null,
        val message: String? = null,
    )

    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui
    val pressureSeries = SeriesBuffer(1200)
    val magneticSeries = SeriesBuffer(1200)

    private var hub: SensorHub? = null
    private var trace = SensorTrace()
    private val features = PressureFeatureExtractor()
    private val pRate = SensorHub.RateMeter()
    private val mRate = SensorHub.RateMeter()
    private var t0 = 0L
    private var phaseStart = 0L
    private val wifiListener: (WifiSnapshot) -> Unit = { s -> recordWifi(s) }
    private var magSegment = false

    val tracesDir: File get() = File(app.getExternalFilesDir(null) ?: app.filesDir, "traces").apply { mkdirs() }

    fun availability(): SensorAvailability {
        val h = SensorHub(app, "probe"); val a = h.availability(); h.stop(); return a
    }

    fun start(guided: Boolean = true) {
        if (_ui.value.running) return
        trace = SensorTrace()
        features.reset()
        pressureSeries.clear(); magneticSeries.clear()
        val h = SensorHub(app, "feasibility"); hub = h
        val avail = h.availability()
        t0 = SystemClock.elapsedRealtimeNanos()
        trace.metadata["created"] = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).format(Date())
        trace.metadata["device"] = "${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT})"
        trace.metadata["door_id"] = app.settings.current.doorId
        trace.metadata["phone_position"] = app.settings.current.phonePosition
        trace.metadata["requested_period_us"] = SensorHub.PERIOD_20HZ_US.toString()
        trace.metadata["barometer"] = h.pressure?.let { "${it.name} / ${it.vendor} res=${it.resolution}" } ?: "none"
        trace.metadata["magnetometer"] = h.magnetic?.let { "${it.name} / ${it.vendor}" } ?: "none"
        h.register(h.pressure, SensorHub.PERIOD_20HZ_US) { e ->
            val v = e.values[0].toDouble()
            add(TraceRow(e.timestamp, TraceKinds.PRESSURE, v))
            features.add(e.timestamp, v); pRate.add(e.timestamp)
            pressureSeries.add((e.timestamp - t0) / 1e9, v)
        }
        h.register(h.magnetic, SensorHub.PERIOD_20HZ_US) { e ->
            val (x, y, z) = Triple(e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
            val m = Math.sqrt(x * x + y * y + z * z)
            add(TraceRow(e.timestamp, TraceKinds.MAGNETIC, x, y, z, m)); mRate.add(e.timestamp)
            magneticSeries.add((e.timestamp - t0) / 1e9, m)
            _ui.update { it.copy(magneticUt = m) }
        }
        if (avail.stepPermission) h.register(h.step, 0) { e -> add(TraceRow(e.timestamp, TraceKinds.STEP, 1.0)); _ui.update { it.copy(steps = it.steps + 1) } }
        app.wifi.addListener(wifiListener)
        recordWifi(app.wifi.state.value)
        val first = if (guided) Phase.BASELINE else Phase.FREE
        _ui.value = UiState(running = true, availability = avail, phase = first, message = if (!avail.barometer) "No barometer on this device — use the magnetometer segments." else null)
        enterPhase(first)
        tick()
    }

    private fun add(r: TraceRow) = synchronized(trace) { trace.rows += r }

    private fun recordWifi(s: WifiSnapshot) {
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.WIFI, if (s.connected) 1.0 else 0.0,
            when (s.isHome) { true -> 1.0; false -> 0.0; null -> -1.0 }, (s.rssi ?: 0).toDouble(), label = s.ssid ?: ""))
        _ui.update { it.copy(wifi = s) }
    }

    private fun tick() {
        val h = hub ?: return
        h.postDelayed(250, object : Runnable {
            override fun run() {
                if (!_ui.value.running) return
                val now = SystemClock.elapsedRealtimeNanos()
                val st = _ui.value
                val remaining = st.phase.durationSec?.let { d -> (d - (now - phaseStart) / 1e9).toInt().coerceAtLeast(0) }
                _ui.update { it.copy(elapsedSec = (now - t0) / 1e9, features = features.snapshot, pressureHz = pRate.hz, magneticHz = mRate.hz, phaseRemainingSec = remaining) }
                if (remaining == 0) { if (st.phase.name.startsWith("MAG_")) stopSegment() else nextPhase() }
                hub?.postDelayed(250, this)
            }
        })
    }

    private fun enterPhase(p: Phase) {
        phaseStart = SystemClock.elapsedRealtimeNanos()
        add(TraceRow(phaseStart, TraceKinds.PHASE, label = p.name))
        _ui.update { it.copy(phase = p) }
    }

    fun nextPhase() {
        val order = listOf(Phase.BASELINE, Phase.ENTRANCE_CYCLES, Phase.WALKING, Phase.STANDING_SITTING, Phase.INTERIOR_DOORS, Phase.DONE)
        val cur = _ui.value.phase
        val idx = order.indexOf(cur)
        val next = if (idx in 0 until order.size - 1) order[idx + 1] else Phase.DONE
        if (next == Phase.DONE) stopAndAnalyze() else enterPhase(next)
    }

    /** Magnetometer calibration segments can be recorded inside the same trace. */
    fun startSegment(p: Phase) { magSegment = true; enterPhase(p) }
    fun stopSegment() { if (magSegment) { magSegment = false; enterPhase(Phase.FREE) } }

    fun mark(label: String) {
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.MARKER, label = label))
        _ui.update { it.copy(markerCounts = it.markerCounts + (label to ((it.markerCounts[label] ?: 0) + 1))) }
    }

    fun stopAndAnalyze() {
        if (!_ui.value.running) return
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.PHASE, label = Phase.DONE.name))
        app.wifi.removeListener(wifiListener)
        hub?.stop(); hub = null
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val file = File(tracesDir, "trace_${stamp}.csv")
        val snapshot = synchronized(trace) { SensorTrace(trace.metadata, ArrayList(trace.rows)) }
        snapshot.write(file)
        _ui.update { it.copy(running = false, phase = Phase.DONE, savedTrace = file, message = "Saved ${file.name}; analysing…") }
        Thread { analyze(file) }.start()
    }

    fun analyze(file: File) {
        val tr = SensorTrace.read(file)
        val s = app.settings.current
        val baro = FeasibilityAnalyzer.analyzeBarometer(tr, s.baro)
        val mag = FeasibilityAnalyzer.analyzeMagnetometer(tr)
        val replay = ReplayEvaluator.evaluate(tr, s.baro, s.mag, s.measuredMicStartMs)
        val magCal = MagneticCalibration.analyze(tr)
        val md = buildString {
            appendLine("# Door sensor feasibility — ${file.name}")
            appendLine("Duration %.0f s; device ${tr.metadata["device"]}; position ${tr.metadata["phone_position"]}.".format(tr.durationSec))
            appendLine()
            baro?.let { append(FeasibilityAnalyzer.toMarkdown(it)) } ?: appendLine("Barometer: no pressure data in trace.")
            appendLine()
            mag?.let { append(FeasibilityAnalyzer.toMarkdown(it)) } ?: appendLine("Magnetometer: no magnetic data in trace.")
            appendLine()
            magCal?.let { appendLine(it.summary) }
            appendLine()
            appendLine("### Configuration comparison (replay of this trace)")
            append(ReplayEvaluator.toMarkdown(replay))
            appendLine()
            appendLine("**Recommendation:** ${recommend(baro, mag, magCal)}")
        }
        File(file.parentFile, file.nameWithoutExtension + "_report.md").writeText(md)
        _ui.update { it.copy(reportMarkdown = md, baroReport = baro, magReport = mag, replay = replay, savedTrace = file) }
    }

    fun recommend(baro: FeasibilityAnalyzer.Report?, mag: FeasibilityAnalyzer.Report?, cal: MagneticCalibration.Result?): String = when {
        baro?.verdict == FeasibilityAnalyzer.Verdict.SUITABLE -> "Barometer (primary) — entrance pressure signature separated from the negative activities in this trace."
        mag?.verdict == FeasibilityAnalyzer.Verdict.SUITABLE || cal?.distinct == true -> "Magnetometer (fallback) — barometer not clearly separable; magnetic signature distinct in this trace."
        baro?.verdict == FeasibilityAnalyzer.Verdict.MARGINAL -> "Barometer (marginal) — usable only with care; expect false activations. Collect more cycles."
        baro == null && mag == null -> "No sensor data recorded."
        else -> "Neither sensor separated entrance events from ordinary activity in this trace. Use Wi-Fi context + manual arrival monitoring and report the limitation."
    }

    /** Persists thresholds recommended by the last analysis and selects the matching strategy. */
    fun applyRecommendation(): String {
        val st = _ui.value
        val baro = st.baroReport
        val mag = st.magReport
        val s = app.settings
        val file = st.savedTrace
        val cal = file?.let { MagneticCalibration.analyze(SensorTrace.read(it)) }
        return when {
            baro?.verdict == FeasibilityAnalyzer.Verdict.SUITABLE || baro?.verdict == FeasibilityAnalyzer.Verdict.MARGINAL -> {
                val rate = baro.features.firstOrNull { it.name == "|rate|" }?.recommendedThreshold
                val delta = baro.features.firstOrNull { it.name.startsWith("|Δ") }?.recommendedThreshold
                s.setBarometerThresholds(rate, delta, null, "${baro.verdict} on ${file?.name}")
                s.setStrategy(com.heardelock.data.SensorStrategy.BAROMETER)
                "Barometer selected (rate thr ${rate?.let { "%.3f".format(it) } ?: "default"}, Δ thr ${delta?.let { "%.3f".format(it) } ?: "default"})"
            }
            cal?.distinct == true || mag?.verdict == FeasibilityAnalyzer.Verdict.SUITABLE -> {
                val thr = cal?.threshold ?: mag!!.best!!.recommendedThreshold ?: 8.0
                s.setMagneticThreshold(thr, cal?.summary ?: "From marker analysis of ${file?.name}")
                s.setStrategy(com.heardelock.data.SensorStrategy.MAGNETOMETER)
                "Magnetometer selected (threshold %.1f µT)".format(thr)
            }
            else -> { s.setStrategy(com.heardelock.data.SensorStrategy.WIFI_ONLY); "No door sensor validated — Wi-Fi context only" }
        }.also { msg -> _ui.update { it.copy(message = msg) } }
    }

    fun listTraces(): List<File> = tracesDir.listFiles { f -> f.name.startsWith("trace_") && f.name.endsWith(".csv") }?.sortedDescending() ?: emptyList()
}
