package com.heardelock.audio

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Records exactly CLIP_SAMPLES (3 s @ 16 kHz) of mono PCM16 for the data-collection mode. */
object ClipRecorder {
    class MicUnavailable : Exception("Microphone unavailable")

    suspend fun record(onProgress: (Float) -> Unit): ShortArray = withContext(Dispatchers.IO) {
        val out = ShortArray(AudioConfig.CLIP_SAMPLES)
        var filled = 0
        val done = CompletableDeferred<Unit>()
        val rec = AudioRecorder { chunk, n ->
            if (filled < out.size) {
                val take = minOf(n, out.size - filled)
                System.arraycopy(chunk, 0, out, filled, take)
                filled += take
                onProgress(filled.toFloat() / out.size)
                if (filled >= out.size) done.complete(Unit)
            }
        }
        if (!rec.start()) throw MicUnavailable()
        try { done.await() } finally { rec.stop() }
        out
    }
}
