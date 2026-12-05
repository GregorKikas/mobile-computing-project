package com.heardelock.sensors

import android.os.Build
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.VibratorManager
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.AudioRecorder
import com.heardelock.audio.OnsetGate
import com.heardelock.audio.WavIO
import com.heardelock.audio.WavStreamWriter
import com.heardelock.context.WifiSnapshot
import com.heardelock.data.SensorStrategy
import com.heardelock.service.SeriesBuffer
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * AUTOMATIC door-sensor feasibility experiment (no manual markers). Runs inside ExperimentService
 * (microphone foreground service, started by an explicit tap) so it keeps working with the phone in a pocket.
 *
 * Timed stages are announced by vibration cues (logged as CUE rows and masked out of the audio analysis):
 * stage start = 1 long buzz, each door cycle = 2 short buzzes, end = 3 buzzes.
 * Records pressure, magnetic field, accelerometer, step events, Wi-Fi state and — for this experiment only —
 * calibration audio to private app storage (filesDir/calibration), never to the CNN dataset.
 */
class FeasibilityExperiment(private val app: HearDeLockApp) {

    enum class Stage(val label: String, val durationSec: Int, val cycles: Int, val instruction: String) {
        GET_READY("Get ready", 15, 0, "Put the phone in your pocket now and walk to the entrance door. A long buzz starts the baseline."),
        BASELINE("Baseline", 45, 0, "Stand normally near the entrance. Do not touch the door."),
        ENTRANCE_CYCLES("Entrance door ×6 (out/in)", 150, 6, "At each DOUBLE buzz do one crossing, alternating: odd cycles step OUT and close the door (let it lock); even cycles come back IN (enter your code), close the door and let it lock. You finish inside."),
        WALKING("Walking", 120, 0, "Walk naturally around the home (away from the entrance door)."),
        STANDING_SITTING("Standing & sitting", 60, 0, "Stand, sit down, get up, move normally (no doors)."),
        INTERIOR_DOORS("Interior doors ×3", 60, 3, "At each DOUBLE buzz: open and close an interior door."),
    }

    data class UiState(
        val running: Boolean = false,
        val analysing: Boolean = false,
        val stage: Stage? = null,
        val stageRemainingSec: Int = 0,
        val cycle: Int = 0,
        val elapsedSec: Double = 0.0,
        val totalSec: Int = Stage.entries.sumOf { it.durationSec },
        val features: PressureFeatureSnapshot? = null,
        val magneticUt: Double? = null,
        val accel: Double? = null,
        val pressureHz: Double = 0.0,
        val magneticHz: Double = 0.0,
        val steps: Int = 0,
        val audioDb: Double? = null,
        val audioOnsets: Int = 0,
        val audioSeconds: Double = 0.0,
        val clockOk: Boolean? = null,
        val availability: SensorAvailability? = null,
        val wifi: WifiSnapshot? = null,
        val session: File? = null,
        val result: AutoFeasibilityAnalyzer.Result? = null,
        val reportMarkdown: String? = null,
        val message: String? = null,
    )

    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui
    val pressureSeries = SeriesBuffer(1200)
    val magneticSeries = SeriesBuffer(1200)
    /** Called when the experiment finishes or is stopped (ExperimentService stops itself). */
    var onFinished: (() -> Unit)? = null

    private var hub: SensorHub? = null
    private var trace = SensorTrace()
    private val features = PressureFeatureExtractor()
    private val pRate = SensorHub.RateMeter(); private val mRate = SensorHub.RateMeter()
    private var recorder: AudioRecorder? = null
    private var wav: WavStreamWriter? = null
    private val liveGate = OnsetGate()
    private val gateBuf = FloatArray(AudioConfig.ONSET_FRAME); private var gateFill = 0
    private var t0 = 0L
    private var stageIdx = 0; private var stageStart = 0L; private var nextCycle = 0
    private val wifiListener: (WifiSnapshot) -> Unit = { s -> recordWifi(s) }
    @Volatile private var lastClockRow = 0L

    val root: File get() = File(app.filesDir, "calibration").apply { mkdirs() }   // private app storage

    fun availability(): SensorAvailability { val h = SensorHub(app, "probe"); val a = h.availability(); h.stop(); return a }

    /** Must be called from ExperimentService after startForeground (microphone type). */
    fun start(): Boolean {
        if (_ui.value.running) return true
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = File(root, "session_$stamp").apply { mkdirs() }
        trace = SensorTrace(); features.reset(); liveGate.reset(); gateFill = 0
        pressureSeries.clear(); magneticSeries.clear()
        val h = SensorHub(app, "feasibility"); hub = h
        val avail = h.availability()
        t0 = SystemClock.elapsedRealtimeNanos()
        trace.metadata.apply {
            put("created", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).format(Date()))
            put("protocol", "automatic v3 (vibration cues, alternating out/in entrance cycles, lock-melody references, no manual markers)")
            put("device", "${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT})")
            put("door_id", app.settings.current.doorId); put("phone_position", app.settings.current.phonePosition)
            put("requested_period_us", SensorHub.PERIOD_20HZ_US.toString())
            put("barometer", h.pressure?.let { "${it.name} / ${it.vendor}" } ?: "none")
            put("magnetometer", h.magnetic?.let { "${it.name} / ${it.vendor}" } ?: "none")
            put("clock", "all t_ns on CLOCK_BOOTTIME (SensorEvent.timestamp / elapsedRealtimeNanos / AudioTimestamp.TIMEBASE_BOOTTIME)")
        }
        h.register(h.pressure, SensorHub.PERIOD_20HZ_US) { e ->
            val v = e.values[0].toDouble()
            add(TraceRow(e.timestamp, TraceKinds.PRESSURE, v)); features.add(e.timestamp, v); pRate.add(e.timestamp)
            pressureSeries.add((e.timestamp - t0) / 1e9, v)
        }
        h.register(h.magnetic, SensorHub.PERIOD_20HZ_US) { e ->
            val (x, y, z) = Triple(e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
            val m = Math.sqrt(x * x + y * y + z * z)
            add(TraceRow(e.timestamp, TraceKinds.MAGNETIC, x, y, z, m)); mRate.add(e.timestamp)
            magneticSeries.add((e.timestamp - t0) / 1e9, m); _ui.update { it.copy(magneticUt = m) }
        }
        h.register(h.accel, SensorHub.PERIOD_20HZ_US) { e ->
            val (x, y, z) = Triple(e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
            val a = Math.sqrt(x * x + y * y + z * z)
            add(TraceRow(e.timestamp, TraceKinds.ACCEL, x, y, z, a)); _ui.update { it.copy(accel = a) }
        }
        if (avail.stepPermission) h.register(h.step, 0) { e -> add(TraceRow(e.timestamp, TraceKinds.STEP, 1.0)); _ui.update { it.copy(steps = it.steps + 1) } }
        app.wifi.addListener(wifiListener); recordWifi(app.wifi.state.value)

        // Calibration audio (experiment only): streamed to private storage, clock pairs logged for synchronisation.
        val w = WavStreamWriter(File(dir, "audio.wav")); wav = w
        lastClockRow = 0L
        val rec = AudioRecorder { chunk, n -> w.write(chunk, n); liveAudio(chunk, n) }
        rec.onClock = { _, frame, ns, ok ->
            val now = SystemClock.elapsedRealtimeNanos()
            if (lastClockRow == 0L || now - lastClockRow > 250_000_000L) {
                lastClockRow = now
                add(TraceRow(ns, TraceKinds.AUDIO_CLOCK, frame.toDouble(), ns.toDouble(), if (ok) 1.0 else 0.0))
            }
            _ui.update { it.copy(clockOk = ok, audioSeconds = w.samplesWritten / AudioConfig.SAMPLE_RATE.toDouble()) }
        }
        if (!rec.start()) {
            w.close(); h.stop(); hub = null; app.wifi.removeListener(wifiListener)
            _ui.update { it.copy(message = "Microphone could not be opened — experiment not started.") }
            return false
        }
        recorder = rec
        _ui.value = UiState(running = true, availability = avail, session = dir, stage = Stage.GET_READY,
            message = if (!avail.barometer) "No barometer on this device — the magnetometer will be evaluated." else null)
        enterStage(0)
        tick()
        return true
    }

    private fun add(r: TraceRow) = synchronized(trace) { trace.rows += r }

    private fun liveAudio(chunk: ShortArray, n: Int) {
        for (i in 0 until n) {
            gateBuf[gateFill++] = chunk[i] / 32768f
            if (gateFill == gateBuf.size) {
                gateFill = 0
                val r = liveGate.process(gateBuf)
                if (r.onset) _ui.update { it.copy(audioOnsets = it.audioOnsets + 1) }
                _ui.update { it.copy(audioDb = r.energyDb) }
            }
        }
    }

    private fun recordWifi(s: WifiSnapshot) {
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.WIFI, if (s.connected) 1.0 else 0.0,
            when (s.isHome) { true -> 1.0; false -> 0.0; null -> -1.0 }, (s.rssi ?: 0).toDouble(), label = "wifi"))
        _ui.update { it.copy(wifi = s) }
    }

    private fun vibrate(pulses: Int, longMs: Long = 0) {
        val v = app.getSystemService(VibratorManager::class.java)?.defaultVibrator ?: return
        val pattern = if (longMs > 0) longArrayOf(0, longMs) else LongArray(pulses * 2) { if (it == 0) 0L else 180L }
        runCatching { v.vibrate(VibrationEffect.createWaveform(pattern, -1)) }
    }

    private fun cue(label: String, pulses: Int, longMs: Long = 0) {
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.CUE, label = label)); vibrate(pulses, longMs)
    }

    private fun enterStage(i: Int) {
        stageIdx = i; nextCycle = 0
        stageStart = SystemClock.elapsedRealtimeNanos()
        val st = Stage.entries[i]
        add(TraceRow(stageStart, TraceKinds.PHASE, label = st.name))
        if (i > 0) cue("STAGE:${st.name}", 1, 700)
        _ui.update { it.copy(stage = st, cycle = 0) }
    }

    private fun tick() {
        val h = hub ?: return
        h.postDelayed(200, object : Runnable {
            override fun run() {
                if (!_ui.value.running) return
                val now = SystemClock.elapsedRealtimeNanos()
                val st = Stage.entries[stageIdx]
                val inStage = (now - stageStart) / 1e9
                // Door-cycle cues: first one 3 s after the stage buzz, then evenly spaced.
                if (st.cycles > 0 && nextCycle < st.cycles) {
                    val per = st.durationSec.toDouble() / st.cycles
                    if (inStage >= 3.0 + nextCycle * per) { nextCycle++; cue("CYCLE:${st.name}:$nextCycle", 2); _ui.update { it.copy(cycle = nextCycle) } }
                }
                _ui.update { it.copy(elapsedSec = (now - t0) / 1e9, features = features.snapshot, pressureHz = pRate.hz, magneticHz = mRate.hz,
                    stageRemainingSec = (st.durationSec - inStage).toInt().coerceAtLeast(0)) }
                if (inStage >= st.durationSec) {
                    if (stageIdx + 1 < Stage.entries.size) enterStage(stageIdx + 1) else { finish(complete = true); return }
                }
                hub?.postDelayed(200, this)
            }
        })
    }

    /** Ends the experiment (complete or stopped early), saves everything and analyses in the background. */
    @Synchronized
    fun finish(complete: Boolean) {
        if (!_ui.value.running) return
        cue("END", 3)
        add(TraceRow(SystemClock.elapsedRealtimeNanos(), TraceKinds.PHASE, label = "DONE"))
        recorder?.stop(); recorder = null
        wav?.close(); wav = null
        app.wifi.removeListener(wifiListener)
        hub?.stop(); hub = null
        val dir = _ui.value.session!!
        trace.metadata["completed"] = complete.toString()
        val snapshot = synchronized(trace) { SensorTrace(trace.metadata, ArrayList(trace.rows).apply { sortBy { it.tNanos } }) }
        snapshot.write(File(dir, "trace.csv"))
        _ui.update { it.copy(running = false, analysing = true, message = if (complete) "Experiment complete — analysing…" else "Stopped early — analysing the partial recording…") }
        onFinished?.invoke()
        Thread { analyze(dir) }.start()
    }

    /** Stages the user asked to leave out of the analysis (e.g. an interior-door stage done differently). */
    @Volatile var excludeInterior = false
    /** For v2 sessions: the user confirmed whether the entrance cycles alternated out/in (null = take from the protocol). */
    @Volatile var alternatingOverride: Boolean? = null

    fun analyze(dir: File) {
        _ui.update { it.copy(analysing = true, session = dir) }
        try {
            val tr = SensorTrace.read(File(dir, "trace.csv")).also { t -> t.rows.removeAll { it.kind == TraceKinds.ACOUSTIC } }
            val audio = File(dir, "audio.wav")
            var segs = emptyList<AcousticReferenceDetector.Segment>(); var tones = emptyList<ToneDetector.Group>()
            if (audio.exists()) {
                val w = WavIO.read(audio)
                val f = FloatArray(w.samples.size) { w.samples[it] / 32768f }
                segs = AcousticReferenceDetector.detect(f); tones = ToneDetector.detect(f)
            }
            val s = app.settings.current
            // Sessions recorded with protocol v2 alternated out/in only if the user did so; v3 alternates by design.
            val res = AutoFeasibilityAnalyzer.analyze(tr, segs, tones, s.baro, s.mag, s.frame, s.measuredMicStartMs,
                excludeStages = if (excludeInterior) setOf("INTERIOR_DOORS") else emptySet(), alternatingDirections = alternatingOverride)
            // One synchronised timeline: sensor rows + acoustic reference events.
            res.events.forEach { e -> tr.rows += TraceRow(e.tNanos, TraceKinds.ACOUSTIC, e.confidence, (e.endNanos - e.tNanos) / 1e9, label = "${e.type}|${e.stage}|${e.cycle ?: ""}|${e.shape}") }
            tr.rows.sortBy { it.tNanos }
            tr.write(File(dir, "trace.csv"))
            File(dir, "acoustic_events.csv").writeText(buildString {
                appendLine("t_ns,t_rel_s,end_ns,type,confidence,stage,cycle,acoustic_kind,detail")
                res.events.forEach { e -> appendLine("${e.tNanos},%.3f,${e.endNanos},${e.type},%.3f,${e.stage},${e.cycle ?: ""},${e.shape},\"${e.detail}\"".format((e.tNanos - tr.startNanos) / 1e9, e.confidence)) }
            })
            val md = res.markdown + if (!audio.exists()) "\n> Calibration audio was deleted before this analysis; acoustic references unavailable.\n" else ""
            File(dir, "report.md").writeText(md)
            File(dir, "summary.json").writeText(JSONObject().apply {
                put("recommendation", res.recommendation.name); put("reasons", res.reasons.joinToString("\n"))
                put("tuned_baro_rate", res.tunedBaro.onsetRateHpaPerS); put("tuned_baro_delta", res.tunedBaro.onsetDeltaHpa)
                put("tuned_mag_ut", res.tunedMag.thresholdUt)
                put("tuned_frame_dip_ut", res.tunedFrame.dipThresholdUt); put("tuned_frame_dir_ut", res.tunedFrame.directionThresholdUt)
                put("excluded_stages", res.excludedStages.joinToString())
                put("strict_refs", res.cycles.count { it.strict })
            }.toString(2))
            _ui.update { it.copy(analysing = false, result = res, reportMarkdown = md, message = "Analysis complete: ${res.recommendation.label}") }
        } catch (e: Exception) {
            _ui.update { it.copy(analysing = false, message = "Analysis failed: ${e.javaClass.simpleName}: ${e.message}") }
        }
    }

    /** Loads a previous session's saved report (no re-analysis). */
    fun open(dir: File) {
        val md = File(dir, "report.md").takeIf { it.exists() }?.readText()
        _ui.update { it.copy(session = dir, result = null, reportMarkdown = md, message = if (md == null) "No report yet — tap Analyse." else null) }
    }

    fun applyRecommendation(): String {
        val r = _ui.value.result ?: return "Analyse a session first."
        val s = app.settings
        val msg = when (r.recommendation) {
            AutoFeasibilityAnalyzer.Recommendation.BAROMETER, AutoFeasibilityAnalyzer.Recommendation.BAROMETER_WIFI -> {
                s.setBarometerThresholds(r.tunedBaro.onsetRateHpaPerS, r.tunedBaro.onsetDeltaHpa, null, "${r.recommendation.label} (auto experiment ${_ui.value.session?.name})")
                s.setMagneticMotionGate(false); s.setStrategy(SensorStrategy.BAROMETER)
                "Applied: Barometer (rate ≥ %.3f hPa/s, Δ ≥ %.3f hPa)".format(r.tunedBaro.onsetRateHpaPerS, r.tunedBaro.onsetDeltaHpa) +
                    if (r.recommendation == AutoFeasibilityAnalyzer.Recommendation.BAROMETER_WIFI) " + home Wi-Fi context (configure your home network)" else ""
            }
            AutoFeasibilityAnalyzer.Recommendation.MAGNETOMETER, AutoFeasibilityAnalyzer.Recommendation.MAGNETOMETER_MOTION -> {
                val motion = r.recommendation == AutoFeasibilityAnalyzer.Recommendation.MAGNETOMETER_MOTION
                s.setMagneticThreshold(r.tunedMag.thresholdUt, "${r.recommendation.label} (auto experiment ${_ui.value.session?.name})")
                s.setMagneticMotionGate(motion); s.setStrategy(SensorStrategy.MAGNETOMETER)
                "Applied: Magnetometer (|B| dev ≥ %.1f µT)%s".format(r.tunedMag.thresholdUt, if (motion) " + motion gate" else "")
            }
            AutoFeasibilityAnalyzer.Recommendation.MAGNETOMETER_DOOR_FRAME -> {
                s.setFrameThresholds(r.tunedFrame.dipThresholdUt, r.tunedFrame.directionThresholdUt, "${r.recommendation.label} (auto experiment ${_ui.value.session?.name})")
                s.setMagneticMotionGate(false); s.setStrategy(SensorStrategy.MAGNETIC_FRAME)
                r.tunedFrame.let { f -> "Applied: Magnetometer door-frame crossing (dip ≥ %.1f µT; OUT if step ≥ %+.1f µT, IN if step ≤ %+.1f µT, otherwise uncertain → handled as departure)"
                    .format(f.dipThresholdUt, f.directionThresholdUt + f.directionMarginUt, f.directionThresholdUt - f.directionMarginUt) }
            }
            AutoFeasibilityAnalyzer.Recommendation.NOT_RELIABLE -> { s.setStrategy(SensorStrategy.WIFI_ONLY); "Applied: no door sensor (Wi-Fi context + manual arrival only)" }
        }
        _ui.update { it.copy(message = msg) }
        return msg
    }

    /**
     * Restores a session exported with "Export" (ZIP with session_<stamp>/<file>) into private storage so it can be
     * re-analysed on the phone. Only the known file names are accepted (no path traversal).
     */
    fun importZip(input: java.io.InputStream): String {
        val allowed = setOf("trace.csv", "audio.wav", "acoustic_events.csv", "report.md", "summary.json")
        var dir: File? = null; var n = 0
        java.util.zip.ZipInputStream(input.buffered()).use { z ->
            while (true) {
                val e = z.nextEntry ?: break
                val parts = e.name.replace('\\', '/').split('/').filter { it.isNotEmpty() }
                if (e.isDirectory || parts.size != 2 || !parts[0].matches(Regex("session_[0-9_]+")) || parts[1] !in allowed) continue
                val d = File(root, parts[0]).apply { mkdirs() }; dir = d
                File(d, parts[1]).outputStream().use { z.copyTo(it) }; n++
            }
        }
        val d = dir ?: return "No HearDeLock session found in this ZIP."
        if (!File(d, "trace.csv").exists()) return "ZIP has no trace.csv — not imported."
        _ui.update { it.copy(session = d, message = "Imported ${d.name} ($n files). Set the analysis options and tap Analyse.") }
        return "Imported ${d.name}"
    }

    fun sessions(): List<File> = root.listFiles { f -> f.isDirectory && f.name.startsWith("session_") }?.sortedDescending() ?: emptyList()

    fun deleteAudio(dir: File): Boolean = File(dir, "audio.wav").delete().also { ok ->
        _ui.update { s -> s.copy(message = if (ok) "Calibration audio deleted (${dir.name})" else "No audio to delete") }
    }

    fun deleteSession(dir: File) { dir.deleteRecursively(); _ui.update { if (it.session == dir) UiState(message = "Session deleted") else it } }

    /** Exports trace + acoustic events + report (+ audio only if requested) to files/exports for sharing / adb pull. */
    fun export(dir: File, includeAudio: Boolean): File {
        val out = File(app.getExternalFilesDir(null) ?: app.filesDir, "exports").apply { mkdirs() }
        val zip = File(out, "feasibility_${dir.name.removePrefix("session_")}${if (includeAudio) "_with_audio" else ""}.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            listOfNotNull("trace.csv", "acoustic_events.csv", "report.md", "summary.json", if (includeAudio) "audio.wav" else null).forEach { n ->
                val f = File(dir, n); if (f.exists()) { z.putNextEntry(ZipEntry("${dir.name}/$n")); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
            }
        }
        return zip
    }
}
