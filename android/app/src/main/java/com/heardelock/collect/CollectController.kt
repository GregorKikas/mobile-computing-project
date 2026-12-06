package com.heardelock.collect

import com.heardelock.audio.AudioCapture
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.CaptureIntegrity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** What the Collect screen shows. It lives in the application, not the screen, so it survives the screen turning off. */
sealed interface CollectState {
    data object Idle : CollectState
    data class Countdown(val label: String, val secondsLeft: Int) : CollectState
    data class Recording(val label: String, val samples: Int, val silencedNow: Boolean = false) : CollectState
    class Finished(val label: String, val samples: ShortArray, val integrity: CaptureIntegrity, val source: String) : CollectState
    data class Failed(val message: String) : CollectState
}

data class CollectRequest(val label: String, val delaySec: Int)

/** (shouldStop, onProgress(samples), onSilence(silenced)) → capture. Production: ClipRecorder.record. */
typealias CollectRecorderFn = suspend (() -> Boolean, (Int) -> Unit, (Boolean) -> Unit) -> AudioCapture

/**
 * One user-started Collect recording (pure Kotlin; the recorder and delay are injected for tests).
 *
 * Flow (see CollectRecordingService):
 * 1. The visible Record button calls [request] and starts the microphone foreground service, BEFORE the countdown.
 * 2. Once in the foreground, the service calls [run]: countdown, then one continuous capture until Stop
 *    ([requestStop]), cancellation ([cancel]) or the 180 s limit.
 * 3. The screen takes the [CollectState.Finished] result (samples + [CaptureIntegrity]) into review and calls [consume].
 */
class CollectController(
    private val recorder: CollectRecorderFn,
    private val delayFn: suspend (Long) -> Unit = { delay(it) },
) {
    private val _state = MutableStateFlow<CollectState>(CollectState.Idle)
    val state: StateFlow<CollectState> = _state

    @Volatile private var pending: CollectRequest? = null
    @Volatile private var stopRequested = false
    @Volatile private var job: Job? = null

    /** True from [request] until the capture has finished (countdown or recording in progress). */
    val active: Boolean get() = pending != null || _state.value is CollectState.Countdown || _state.value is CollectState.Recording
    /** The label of the pending or running recording (for the service notification). */
    val currentLabel: String? get() = pending?.label ?: (_state.value as? CollectState.Recording)?.label ?: (_state.value as? CollectState.Countdown)?.label

    /** Called by the visible screen. Returns an error message, or null if the request was accepted. */
    @Synchronized
    fun request(req: CollectRequest): String? {
        if (active) return "A recording is already in progress"
        if (req.label !in AudioConfig.CLASS_LABELS) return "Unknown label ${req.label}"
        pending = req.copy(delaySec = req.delaySec.coerceIn(0, 10))
        stopRequested = false
        _state.value = CollectState.Countdown(req.label, req.delaySec.coerceIn(0, 10))
        return null
    }

    /** Called by the service once it is in the foreground. Runs countdown and capture; returns when the capture ends. */
    suspend fun run() {
        val req = synchronized(this) { pending } ?: return
        job = currentCoroutineContext()[Job]
        try {
            for (i in req.delaySec downTo 1) {
                if (stopRequested) throw CancellationException("cancelled during countdown")
                _state.value = CollectState.Countdown(req.label, i)
                delayFn(1000)
            }
            if (stopRequested) throw CancellationException("cancelled during countdown")
            _state.value = CollectState.Recording(req.label, 0)
            var silencedNow = false
            val capture = recorder({ stopRequested }, { n -> _state.value = CollectState.Recording(req.label, n, silencedNow) },
                { s -> silencedNow = s; (_state.value as? CollectState.Recording)?.let { _state.value = it.copy(silencedNow = s) } })
            _state.value = if (capture.samples.size < AudioConfig.WINDOW_SAMPLES) CollectState.Failed("Recording shorter than 1 s — discarded")
            else CollectState.Finished(req.label, capture.samples, capture.integrity, capture.source)
        } catch (e: CancellationException) {
            _state.value = CollectState.Idle
            throw e
        } catch (e: Exception) {
            _state.value = CollectState.Failed("Recording failed: ${e.message}")
        } finally {
            pending = null; job = null
        }
    }

    /** Stop button: ends the capture (keeping what was recorded); during the countdown it cancels. */
    fun requestStop() {
        stopRequested = true
        if (_state.value is CollectState.Countdown) job?.cancel()
    }

    /** Cancels without a result (countdown or recording); nothing is kept. */
    fun cancel() {
        stopRequested = true
        job?.cancel()
        if (job == null && pending != null) { pending = null; _state.value = CollectState.Idle }
    }

    /** The service could not start in the foreground: nothing was recorded. */
    fun fail(message: String) {
        pending = null; job = null
        _state.value = CollectState.Failed(message)
    }

    /** The screen took the Finished / Failed result. */
    fun consume() {
        val s = _state.value
        if (s is CollectState.Finished || s is CollectState.Failed) _state.value = CollectState.Idle
    }
}
