package com.heardelock.service

import android.os.SystemClock
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioEventProcessor
import com.heardelock.audio.AudioRecorder
import com.heardelock.context.WifiSnapshot
import com.heardelock.data.EventEntity
import com.heardelock.data.SensorStrategy
import com.heardelock.events.DoorTriggerMapper
import com.heardelock.events.EventStateMachine
import com.heardelock.events.LoggedEvent
import com.heardelock.events.SmInput
import com.heardelock.events.SmOutput
import com.heardelock.ml.ModelStatus
import com.heardelock.ml.Prediction
import com.heardelock.sensors.BarometerDoorDetector
import com.heardelock.sensors.DoorEventDetector
import com.heardelock.sensors.DoorSensorEvent
import com.heardelock.sensors.DoorSensorEventType
import com.heardelock.sensors.MagneticDoorDetector
import com.heardelock.sensors.SensorHub
import com.heardelock.shadow.ShadowAudioReference
import com.heardelock.shadow.ShadowMonitor
import com.heardelock.shadow.ShadowRow
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Runs inside MonitoringService. Tier 1 (cheap sensors + Wi-Fi state) drives the EventStateMachine;
 * the state machine decides when the microphone (Tier 2) runs. All state-machine calls are serialised
 * on one executor thread. No audio is stored during monitoring.
 */
class MonitoringEngine(
    private val app: HearDeLockApp,
    private val onAlert: (LoggedEvent) -> Unit,
    private val onStatusChanged: (MonitoringStatus) -> Unit,
) {
    private val store = app.statusStore
    private val exec = Executors.newSingleThreadScheduledExecutor { Thread(it, "heardelock-engine") }
    private val io = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val sm = EventStateMachine(EventStateMachine.Config(modelAvailable = app.classifier.status is ModelStatus.Loaded))
    /** Turns per-window p(lock) into lock events with the model's cross-validated decision rule. */
    private val lockDetector = app.classifier.decision.let { com.heardelock.audio.LockEventDetector(it.threshold, it.consecutive) }
    @Volatile private var noModelLogged = false
    private var hub: SensorHub? = null
    private var detector: DoorEventDetector? = null
    private val pRate = SensorHub.RateMeter()
    private val mRate = SensorHub.RateMeter()
    private var lastStepMs: Long? = null
    private var t0 = SystemClock.elapsedRealtimeNanos()
    private var micStartRequestedMs = 0L
    private var micLatencyRecorded = false
    @Volatile private var gatedOnset = false

    // ---- EXPERIMENTAL shadow logging (logging only: never starts the microphone, never feeds the state machine) ----
    @Volatile private var shadow: ShadowMonitor? = null
    @Volatile private var shadowAudio: ShadowAudioReference.Buffer? = null
    private var productionLabel = ""
    private val wallOf: (Long) -> Long = { ns -> System.currentTimeMillis() - (SystemClock.elapsedRealtimeNanos() - ns) / 1_000_000 }
    /** Shadow failures must never affect production monitoring. */
    private inline fun shadowSafe(block: () -> Unit) { try { block() } catch (e: Exception) { store.log("shadow logging error (ignored): ${e.javaClass.simpleName}: ${e.message}") } }

    private val audioListener = object : AudioEventProcessor.Listener {
        override fun onOnset(sampleIndex: Long, energyDb: Double, flux: Double) {
            store.update { it.copy(onsetCount = it.onsetCount + 1, lastOnsetElapsedMs = SystemClock.elapsedRealtime()) }
        }
        override fun onWindowClassified(windowStart: Long, prediction: Prediction?, logMel: FloatArray) {
            store.update { it.copy(windowsAnalysed = it.windowsAnalysed + 1) }
            if (prediction == null) {
                if (!noModelLogged) { noModelLogged = true; store.log("Audio windows analysed — MODEL NOT AVAILABLE, no classification (logged once per episode)") }
                return
            }
            val now = SystemClock.elapsedRealtime()
            val p = prediction.probabilities[com.heardelock.audio.AudioConfig.LOCK] ?: 0f
            store.update { it.copy(lastPrediction = prediction, lastPredictionWallMs = System.currentTimeMillis()) }
            val startSec = windowStart.toDouble() / com.heardelock.audio.AudioConfig.SAMPLE_RATE
            val ev = lockDetector.feed(startSec, p) ?: return
            store.log("LOCK EVENT: p(lock) %.2f, %d window(s) from %.1f s, confirmed at %.1f s of the episode (%.1f ms inference)"
                .format(ev.peakP, ev.windows, ev.firstWindowStartSec, ev.decisionSec, prediction.latencyMs))
            post { handle(SmInput.SoundDetected(now, com.heardelock.audio.AudioConfig.LOCK, ev.peakP, prediction.probabilities,
                "confirmed by %d window(s) with p(lock) ≥ %.2f".format(ev.windows, lockDetector.threshold))) }
        }
        override fun onLevel(energyDb: Double, floorDb: Double) {
            store.update { it.copy(audioLevelDb = energyDb, audioFloorDb = floorDb) }
        }
    }
    private val audio = AudioEventProcessor(app.classifier, audioListener)
    private val recorder = AudioRecorder { chunk, n ->
        if (!micLatencyRecorded) {
            micLatencyRecorded = true
            val ms = (SystemClock.elapsedRealtime() - micStartRequestedMs).toDouble()
            app.settings.setMeasuredMicStart(ms)
            store.update { it.copy(micStartLatencyMs = ms) }
            store.log("Microphone delivering audio %.0f ms after trigger".format(ms))
        }
        shadowAudio?.append(chunk, n)   // shadow mode only: in-memory copy for lock-melody references, never stored
        audio.accept(chunk, n)
    }
    private val wifiListener: (WifiSnapshot) -> Unit = { s ->
        store.update { it.copy(wifi = s) }
        store.log("Wi-Fi: ${if (s.connected) "connected" else "disconnected"} ssid=${s.ssid ?: "?"} home=${s.isHome ?: "unknown"} rssi=${s.rssi ?: "-"}")
        post { handle(SmInput.HomeWifiChanged(SystemClock.elapsedRealtime(), s.isHome)) }
    }

    fun start(serviceTypes: String) {
        val settings = app.settings.current
        val h = SensorHub(app, "monitor"); hub = h
        val avail = h.availability()
        t0 = SystemClock.elapsedRealtimeNanos()
        store.pressureSeries.clear(); store.magneticSeries.clear()

        var strategy = settings.strategy
        var note = ""
        if (strategy == SensorStrategy.BAROMETER && !avail.barometer) {
            strategy = if (avail.magnetometer) SensorStrategy.MAGNETOMETER else SensorStrategy.WIFI_ONLY
            note = "No barometer: fell back to ${strategy.label}"
        }
        if ((strategy == SensorStrategy.MAGNETOMETER || strategy == SensorStrategy.MAGNETIC_FRAME) && !avail.magnetometer) { strategy = SensorStrategy.WIFI_ONLY; note = "No magnetometer: Wi-Fi only" }
        if (strategy == SensorStrategy.MAGNETIC_FRAME && !settings.frameCalibrated) note = "Door-frame detector uses default thresholds (not calibrated)"
        if (strategy == SensorStrategy.BAROMETER && !settings.baroCalibrated) note = "Barometer uses default thresholds (not calibrated)"
        if (strategy == SensorStrategy.MAGNETOMETER && !settings.magCalibrated) note = "Magnetometer uses default threshold (not calibrated)"
        detector = when (strategy) {
            SensorStrategy.BAROMETER -> BarometerDoorDetector(settings.baro)
            SensorStrategy.MAGNETOMETER -> MagneticDoorDetector(settings.mag)
            SensorStrategy.MAGNETIC_FRAME -> com.heardelock.sensors.CombinedCrossingDetector(settings.frame)
            SensorStrategy.WIFI_ONLY -> null
        }

        h.register(h.pressure, SensorHub.PERIOD_20HZ_US) { e ->
            pRate.add(e.timestamp)
            store.pressureSeries.add((e.timestamp - t0) / 1e9, e.values[0].toDouble())
            if (detector is BarometerDoorDetector) onDetectorEvents(detector!!.onSample(e.timestamp, e.values))
            store.update { it.copy(pressureHpa = e.values[0].toDouble(), pressureRateHz = pRate.hz) }
        }
        h.register(h.magnetic, SensorHub.PERIOD_20HZ_US) { e ->
            mRate.add(e.timestamp)
            val m = Math.sqrt((e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble())
            store.magneticSeries.add((e.timestamp - t0) / 1e9, m)
            if (detector is MagneticDoorDetector || detector is com.heardelock.sensors.CombinedCrossingDetector) onDetectorEvents(detector!!.onSample(e.timestamp, e.values))
            store.update { it.copy(magneticUt = m, magneticRateHz = mRate.hz) }
            shadowSafe { shadowTick(e.timestamp, e.values) }
        }
        if (avail.stepPermission) h.register(h.step, 0) { e ->
            lastStepMs = e.timestamp / 1_000_000
            store.update { it.copy(lastStepElapsedMs = lastStepMs) }
            shadowSafe { shadow?.onStep(e.timestamp) }
        }

        val model = app.classifier.status
        store.update {
            MonitoringStatus(
                armed = true, serviceRunning = true, serviceTypes = serviceTypes, strategy = strategy, strategyNote = note,
                barometerAvailable = avail.barometer, magnetometerAvailable = avail.magnetometer,
                stepAvailable = avail.stepDetector && avail.stepPermission,
                wifi = app.wifi.state.value, modelStatus = model.text,
                lastEventTitle = it.lastEventTitle, lastEventWallMs = it.lastEventWallMs,
            )
        }
        productionLabel = strategy.label + when (strategy) {
            SensorStrategy.MAGNETIC_FRAME -> " (dip ≥ %.1f µT + level change)".format(settings.frame.dipThresholdUt)
            else -> ""
        }
        store.log("Monitoring armed: ${strategy.label}${if (note.isNotEmpty()) " ($note)" else ""}; model: ${model.text}" +
            if (model is ModelStatus.Loaded) "; lock event: p(lock) ≥ %.2f in %d consecutive window(s)".format(lockDetector.threshold, lockDetector.consecutive) else "")
        // The microphone is captured from this already-running microphone foreground service (started from the visible
        // Start Monitoring tap), so screen-off capture must not be silenced. If Android silences it anyway, the episode
        // can no longer report "not detected": EventStateMachine turns it into "Verification unavailable".
        recorder.onSilenceChanged = { silenced, frame ->
            post {
                val atS = frame.toDouble() / com.heardelock.audio.AudioConfig.SAMPLE_RATE
                store.log(if (silenced) "ANDROID SILENCED THE MICROPHONE at %.1f s of the capture (audio is zeros until unsilenced)".format(atS)
                          else "Android unsilenced the microphone at %.1f s of the capture".format(atS))
                store.update { it.copy(micSilenced = silenced) }
                handle(SmInput.MicrophoneSilenced(SystemClock.elapsedRealtime(), silenced))
            }
        }
        recorder.onReadError = { code ->
            post {
                stopMic("AudioRecord read error $code")
                handle(SmInput.MicrophoneFailed(SystemClock.elapsedRealtime(), "AudioRecord read error $code"))
            }
        }
        app.wifi.addListener(wifiListener)
        post { handle(SmInput.HomeWifiChanged(SystemClock.elapsedRealtime(), app.wifi.state.value.isHome)) }
        exec.scheduleWithFixedDelay({ handle(SmInput.Tick(SystemClock.elapsedRealtime())) }, 500, 500, TimeUnit.MILLISECONDS)
    }

    private fun onDetectorEvents(events: List<DoorSensorEvent>) {
        val d = detector
        store.update { it.copy(detectorState = d?.state ?: it.detectorState, detectorFeatures = (d as? BarometerDoorDetector)?.features?.snapshot?.let { f ->
            "Δ=%.3f rate=%.3f std=%.3f x=%d".format(f.delta, f.rate, f.windowStd, f.meanCrossings) } ?: it.detectorFeatures) }
        for (e in events) {
            val tMs = e.tNanos / 1_000_000
            store.log("${e.source.label}: ${e.type} ${e.detail}")
            if (e.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING && d is MagneticDoorDetector && app.settings.current.magMotionGate &&
                lastStepMs?.let { tMs - it <= 10_000 } != true) {
                store.log("magnetometer onset ignored: no walking in the last 10 s (motion gate)"); gatedOnset = true; continue
            }
            if (gatedOnset && e.type != DoorSensorEventType.POSSIBLE_DOOR_OPENING) { if (e.type == DoorSensorEventType.DOOR_CLOSED || e.type == DoorSensorEventType.DOOR_OPENING_CANCELLED) gatedOnset = false; continue }
            // Onsets in either direction start the microphone (see DoorTriggerMapper / EventStateMachine).
            val input = DoorTriggerMapper.toInput(e) ?: continue
            shadowSafe {
                when (e.type) {   // copies for the shadow log; the production input below is unchanged
                    DoorSensorEventType.POSSIBLE_DOOR_OPENING -> shadow?.onExistingTrigger(e.tNanos, "${e.source.label}: ${e.detail}")
                    DoorSensorEventType.DOOR_OPENING_CONFIRMED -> shadow?.onExistingConfirmed(e.tNanos, e.direction, "${e.source.label}: ${e.detail}")
                    else -> Unit
                }
            }
            post { handle(input) }
        }
    }

    /** Starts/stops/re-creates the shadow monitor from the shadow-only settings and feeds it one magnetometer sample. */
    private fun shadowTick(t: Long, v: FloatArray) {
        val s = app.settings.current
        var m = shadow
        if (s.shadowEnabled) {
            if (m == null || m.params != s.shadow) {
                m?.stop(t, "shadow thresholds changed")
                m = ShadowMonitor(s.shadow, { r -> onShadowRow(r) }, wallOf).also { it.start(t, productionLabel) }
                shadow = m; app.shadowLog.active = m
                store.update { it.copy(shadowActive = true, shadowCounts = m.counts, shadowOrdinary = false) }
                store.log("EXPERIMENTAL shadow logging ON (rebound ≥ %.1f µT, step ≥ %.1f µT) — logging only, never starts the microphone".format(s.shadow.reboundMinUt, s.shadow.stepMinUt))
                onStatusChanged(store.status.value)
            }
            m.onMagnetic(t, v)
            if (store.status.value.shadowCounts != m.counts) store.update { it.copy(shadowCounts = m.counts) }
        } else if (m != null) {
            m.stop(t, "shadow logging switched off by the user")
            shadow = null; app.shadowLog.active = null
            store.update { it.copy(shadowActive = false, shadowOrdinary = false) }
            store.log("Shadow logging OFF")
            onStatusChanged(store.status.value)
        }
    }

    private fun onShadowRow(r: ShadowRow) {
        app.shadowLog.append(r)
        if (r.kind == ShadowRow.Kind.SHADOW_CROSSING)
            store.log("SHADOW (experimental, no action taken): crossing ${r.direction}, rebound %.1f µT, step %+.1f µT, existing detector %s".format(
                r.reboundUt ?: 0.0, r.stepUt ?: 0.0, if (r.existingFired == true) "also fired" else "did NOT fire"))
    }

    /** Serialises work on the engine thread; silently drops work arriving after stop(). */
    private fun post(block: () -> Unit) {
        if (exec.isShutdown) return
        try { exec.execute(block) } catch (_: java.util.concurrent.RejectedExecutionException) {}
    }

    fun manualArrival() = post { handle(SmInput.ManualArrival(SystemClock.elapsedRealtime())) }

    /** Must run on [exec]. */
    private fun handle(input: SmInput) {
        val out: SmOutput = sm.handle(input)
        out.startMic?.let { startMic(it) }
        out.stopMic?.let { stopMic(it) }
        out.events.forEach { persist(it) }
        val walking = lastStepMs?.let { SystemClock.elapsedRealtime() - it < 3_000 }
        val ep = sm.episode
        store.update {
            it.copy(doorState = sm.state, walking = walking,
                episode = ep?.let { e -> "${e.kind} — ${e.reason} (ends in ${((e.endByMs - SystemClock.elapsedRealtime()) / 1000).coerceAtLeast(0)} s)" },
                micRecording = recorder.isRecording, classifierRunning = recorder.isRecording && app.classifier.status is ModelStatus.Loaded)
        }
        if (out.startMic != null || out.stopMic != null || out.events.isNotEmpty()) onStatusChanged(store.status.value)
    }

    private fun startMic(reason: String) {
        micStartRequestedMs = SystemClock.elapsedRealtime(); micLatencyRecorded = false
        audio.reset(); lockDetector.reset(); noModelLogged = false
        shadowSafe {
            if (shadow != null) {
                val b = ShadowAudioReference.Buffer(); shadowAudio = b
                recorder.onClock = { _, frame, ns, ok -> b.onClock(frame, ns, ok) }
            } else { shadowAudio = null; recorder.onClock = null }
        }
        val ok = try { recorder.start() } catch (e: SecurityException) { false }
        if (ok) {
            store.update { it.copy(micRecording = true, micReason = reason, micSource = recorder.source) }
            store.log("MICROPHONE ON — $reason (source ${recorder.source})")
            shadowSafe { shadow?.onMic(SystemClock.elapsedRealtimeNanos(), true, reason) }
        } else {
            store.log("Microphone could not start ($reason)")
            store.update { it.copy(micRecording = false, micReason = "FAILED: $reason") }
            handle(SmInput.MicrophoneFailed(SystemClock.elapsedRealtime(), "AudioRecord could not start (permission or background restriction)"))
        }
    }

    private fun stopMic(reason: String) {
        recorder.stop()
        audio.reset()
        shadowSafe {
            val m = shadow; val b = shadowAudio
            shadowAudio = null; recorder.onClock = null
            m?.onMic(SystemClock.elapsedRealtimeNanos(), false, reason)
            if (m != null && b != null) io.launch {
                // In-memory audio of this production episode → lock-melody references; the audio is then discarded.
                shadowSafe { val (x, n, clock) = b.snapshot(); ShadowAudioReference.analyse(x, n, clock)?.let { m.onAudioAnalysed(it) } }
            }
        }
        store.update { it.copy(micRecording = false, micReason = "Stopped: $reason", classifierRunning = false, micSilenced = false) }
        store.log("MICROPHONE OFF — $reason")
    }

    private fun persist(e: LoggedEvent) {
        val st = store.status.value
        val wall = System.currentTimeMillis() - (SystemClock.elapsedRealtime() - e.tMs)
        val ctx = JSONObject().apply {
            put("strategy", st.strategy.name); put("detector_state", st.detectorState.name)
            put("wifi_connected", st.wifi.connected); put("wifi_home", st.wifi.isHome ?: JSONObject.NULL)
            put("wifi_ssid", st.wifi.ssid ?: JSONObject.NULL); put("wifi_rssi", st.wifi.rssi ?: JSONObject.NULL)
            put("walking", st.walking ?: JSONObject.NULL); put("pressure_hpa", st.pressureHpa ?: JSONObject.NULL)
            put("magnetic_ut", st.magneticUt ?: JSONObject.NULL); put("mic_reason", st.micReason ?: JSONObject.NULL)
            put("model", st.modelStatus)
        }
        val probs = e.probabilities?.let { p -> JSONObject().apply { p.forEach { (k, v) -> put(k, v.toDouble()) } }.toString() }
        io.launch {
            app.database.events().insert(EventEntity(timestampMs = wall, type = e.type.name, title = e.type.title, detail = e.detail,
                episodeKind = e.kind?.name, confidence = e.confidence, probabilitiesJson = probs, contextJson = ctx.toString()))
        }
        store.update { it.copy(lastEventTitle = e.type.title, lastEventWallMs = wall) }
        store.log("EVENT ${e.type.title}: ${e.detail}")
        onAlert(e)
    }

    fun stop() {
        shadowSafe { shadow?.stop(SystemClock.elapsedRealtimeNanos(), "monitoring stopped"); shadow = null; app.shadowLog.active = null }
        app.wifi.removeListener(wifiListener)
        hub?.stop(); hub = null
        post { if (recorder.isRecording) stopMic("Monitoring stopped") }
        exec.shutdown()
        runCatching { exec.awaitTermination(1, TimeUnit.SECONDS) }
        store.update { it.copy(armed = false, serviceRunning = false, micRecording = false, classifierRunning = false, micReason = null, episode = null, shadowActive = false, shadowOrdinary = false) }
        store.log("Monitoring stopped")
    }
}
