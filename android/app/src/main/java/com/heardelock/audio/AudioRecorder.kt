package com.heardelock.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import android.util.Log

/**
 * Thin AudioRecord wrapper: 16 kHz, mono, PCM 16-bit. Delivers 100 ms chunks on its own thread.
 * The same source is used for data collection and monitoring so training and inference audio match.
 */
class AudioRecorder(private val onChunk: (ShortArray, Int) -> Unit) {
    @Volatile private var running = false
    private var thread: Thread? = null
    private var record: AudioRecord? = null
    var source: String = "none"
        private set
    /** Time from start() to the first delivered chunk, in ms (microphone activation latency). */
    @Volatile var startLatencyMs: Double? = null
        private set

    val isRecording get() = running

    /** Caller must hold RECORD_AUDIO. Returns false if the microphone could not be opened. */
    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (running) return true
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
        thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val chunk = ShortArray(AudioConfig.SAMPLE_RATE / 10)
            while (running) {
                val n = rec.read(chunk, 0, chunk.size)
                if (n > 0) {
                    if (startLatencyMs == null) startLatencyMs = (System.nanoTime() - t0) / 1e6
                    onChunk(chunk, n)
                } else if (n < 0) break
            }
        }, "heardelock-audio").also { it.start() }
        return true
    }

    fun stop() {
        running = false
        thread?.join(500)
        thread = null
        record?.let { try { it.stop() } catch (_: Exception) {}; it.release() }
        record = null
    }
}
