package com.heardelock.audio

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Explicit, user-controlled recording for the data-collection mode only: mono PCM16 at 16 kHz until the user presses
 * Stop ([shouldStop]) or [maxSamples] (default 180 s, one monitoring episode) is reached.
 *
 * It is called only from CollectRecordingService, a microphone foreground service started from the visible Record
 * button, so Android keeps delivering real audio with the screen off and the phone locked. One AudioRecord is opened
 * once and kept running for the whole Start-to-Stop period. Android's silencing reports are returned with the
 * samples ([AudioCapture.integrity]).
 */
object ClipRecorder {
    class MicUnavailable(message: String = "Microphone unavailable") : Exception(message)

    suspend fun record(maxSamples: Int = AudioConfig.MAX_RECORDING_SAMPLES, shouldStop: () -> Boolean = { false },
                       onProgress: (Int) -> Unit = {}, onSilence: (Boolean) -> Unit = {}): AudioCapture = withContext(Dispatchers.IO) {
        val out = ShortArray(maxSamples)
        var filled = 0
        var readError: Int? = null
        val done = CompletableDeferred<Unit>()
        val rec = AudioRecorder { chunk, n ->
            if (filled < out.size && !done.isCompleted) {
                val take = minOf(n, out.size - filled)
                System.arraycopy(chunk, 0, out, filled, take)
                filled += take
                onProgress(filled)
                if (filled >= out.size || shouldStop()) done.complete(Unit)
            }
        }
        rec.onSilenceChanged = { silenced, _ -> onSilence(silenced) }
        rec.onReadError = { code -> readError = code; done.complete(Unit) }
        if (!rec.start()) throw MicUnavailable()
        try { done.await() } finally { rec.stop() }
        readError?.let { throw MicUnavailable("Microphone read error $it after %.1f s".format(java.util.Locale.US, filled.toDouble() / AudioConfig.SAMPLE_RATE)) }
        AudioCapture(out.copyOf(filled), rec.silence.intervals(filled.toLong()), rec.source)
    }
}
