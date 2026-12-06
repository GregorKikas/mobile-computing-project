package com.heardelock.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRecordingConfiguration
import android.media.MediaRecorder
import android.os.Process
import android.util.Log
import java.util.concurrent.Executor

/**
 * Thin AudioRecord wrapper: 16 kHz, mono, PCM 16-bit. Delivers 100 ms chunks on its own thread.
 * The same source is used for data collection and monitoring so training and inference audio match.
 *
 * Android silences (zero-fills) the capture of an app that loses microphone access, for example an app without a
 * microphone foreground service whose screen turns off. read() keeps returning full buffers of zeros, so this class
 * listens for AudioRecordingConfiguration.isClientSilenced() reports. [silence] records them, and [onSilenceChanged]
 * reports each change. Both Collect (CollectRecordingService) and monitoring (MonitoringService) capture from a
 * microphone foreground service started from a visible tap, so neither should ever be silenced; this is the check.
 */
class AudioRecorder(private val onChunk: (ShortArray, Int) -> Unit) {
    /**
     * Optional clock sync for the feasibility experiment. Called after each chunk with
     * (framesReadSoFar, framePosition, bootNanos, fromAudioTimestamp). When AudioRecord.getTimestamp
     * (TIMEBASE_BOOTTIME — same clock as SensorEvent.timestamp) succeeds, (framePosition, bootNanos) is the
     * HAL capture time of that frame. Otherwise it falls back to (framesReadSoFar, read-completion time),
     * which is late by the buffering latency.
     */
    @Volatile var onClock: ((Long, Long, Long, Boolean) -> Unit)? = null
    @Volatile private var running = false
    private var thread: Thread? = null
    private var record: AudioRecord? = null
    var source: String = "none"
        private set
    /** Time from start() to the first delivered chunk, in ms (microphone activation latency). */
    @Volatile var startLatencyMs: Double? = null
        private set
    /** Frames delivered since start() (the position used for silencing reports). */
    @Volatile var framesRead = 0L
        private set
    /** Android's silencing reports for the current / last capture (reset by start()). */
    @Volatile var silence = SilenceTracker()
        private set
    /** Called (on a binder thread) when Android silences or unsilences this capture: (silenced, framesRead). */
    @Volatile var onSilenceChanged: ((Boolean, Long) -> Unit)? = null
    /** Called on the audio thread if read() fails; the capture has then ended ([isRecording] is false). */
    @Volatile var onReadError: ((Int) -> Unit)? = null
    private var recCallback: AudioManager.AudioRecordingCallback? = null

    val isRecording get() = running

    /** Caller must hold RECORD_AUDIO. Returns false if the microphone could not be opened. */
    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (running) return true
        if (record != null) stop()   // a capture that ended on a read error: release it before opening a new one
        val t0 = System.nanoTime()
        val minBuf = AudioRecord.getMinBufferSize(AudioConfig.SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val bufSize = maxOf(minBuf, AudioConfig.SAMPLE_RATE) // >= 0.5 s of 16-bit audio
        val candidates = listOf(
            MediaRecorder.AudioSource.UNPROCESSED to "UNPROCESSED",
            MediaRecorder.AudioSource.VOICE_RECOGNITION to "VOICE_RECOGNITION",
            MediaRecorder.AudioSource.MIC to "MIC",
        )
        var rec: AudioRecord? = null
        for ((src, name) in candidates) {
            try {
                val r = AudioRecord(src, AudioConfig.SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, bufSize)
                if (r.state == AudioRecord.STATE_INITIALIZED) { rec = r; source = name; break }
                r.release()
            } catch (e: Exception) {
                Log.w("HearDeLock", "AudioRecord source $name failed: ${e.message}")
            }
        }
        if (rec == null) return false
        try { rec.startRecording() } catch (e: Exception) { rec.release(); return false }
        if (rec.recordingState != AudioRecord.RECORDSTATE_RECORDING) { rec.release(); return false }
        record = rec
        running = true
        startLatencyMs = null
        framesRead = 0L
        silence = SilenceTracker()
        val tracker = silence
        fun note(silenced: Boolean) {
            if (tracker.onChange(silenced, framesRead)) {
                Log.w("HearDeLock", "Android ${if (silenced) "SILENCED" else "unsilenced"} the microphone at frame $framesRead")
                onSilenceChanged?.invoke(silenced, framesRead)
            }
        }
        try {
            val sessionId = rec.audioSessionId
            val cb = object : AudioManager.AudioRecordingCallback() {
                override fun onRecordingConfigChanged(configs: MutableList<AudioRecordingConfiguration>?) {
                    configs?.firstOrNull { it.clientAudioSessionId == sessionId }?.let { note(it.isClientSilenced) }
                }
            }
            rec.registerAudioRecordingCallback(Executor { it.run() }, cb)
            recCallback = cb
            rec.activeRecordingConfiguration?.let { note(it.isClientSilenced) }
        } catch (e: Exception) {
            Log.w("HearDeLock", "Silencing callback unavailable: ${e.message}")   // the zero-run check still applies
        }
        thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val chunk = ShortArray(AudioConfig.SAMPLE_RATE / 10)
            val ts = android.media.AudioTimestamp()
            while (running) {
                val n = rec.read(chunk, 0, chunk.size)
                if (n > 0) {
                    if (startLatencyMs == null) startLatencyMs = (System.nanoTime() - t0) / 1e6
                    framesRead += n
                    onClock?.let { cb ->
                        val ok = rec.getTimestamp(ts, android.media.AudioTimestamp.TIMEBASE_BOOTTIME) == AudioRecord.SUCCESS
                        if (ok) cb(framesRead, ts.framePosition, ts.nanoTime, true)
                        else cb(framesRead, framesRead, android.os.SystemClock.elapsedRealtimeNanos(), false)
                    }
                    onChunk(chunk, n)
                } else if (n < 0) {
                    Log.w("HearDeLock", "AudioRecord.read failed: $n")
                    running = false
                    onReadError?.invoke(n)
                    break
                }
            }
        }, "heardelock-audio").also { it.start() }
        return true
    }

    fun stop() {
        running = false
        thread?.join(500)
        thread = null
        record?.let { r ->
            recCallback?.let { cb -> runCatching { r.unregisterAudioRecordingCallback(cb) } }
            try { r.stop() } catch (_: Exception) {}
            r.release()
        }
        recCallback = null
        record = null
    }
}
