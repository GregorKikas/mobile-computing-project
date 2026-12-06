package com.heardelock.audio

/** Display helpers for waveform and log-mel spectrogram plots (pure Kotlin; the same features the model sees). */
object AudioViz {
    /** Min/max envelope of [samples] in [columns] buckets, scaled to [-1, 1]. */
    fun envelope(samples: ShortArray, columns: Int): Pair<FloatArray, FloatArray> {
        val c = columns.coerceAtLeast(1)
        val lo = FloatArray(c); val hi = FloatArray(c)
        if (samples.isEmpty()) return lo to hi
        for (i in 0 until c) {
            val a = (i.toLong() * samples.size / c).toInt(); val b = maxOf(a + 1, ((i + 1).toLong() * samples.size / c).toInt())
            var mn = 0f; var mx = 0f
            for (k in a until minOf(b, samples.size)) { val v = samples[k] / 32768f; if (v < mn) mn = v; if (v > mx) mx = v }
            lo[i] = mn; hi[i] = mx
        }
        return lo to hi
    }

    /**
     * Log-mel spectrogram of the whole recording (same front-end as the classifier: 25 ms / 10 ms frames, 64 mel
     * bands, ln), max-pooled over time to at most [maxColumns] columns. Returns (columns, data[col * 64 + mel]).
     */
    fun logMelSpectrogram(samples: ShortArray, maxColumns: Int = 600): Pair<Int, FloatArray> {
        if (samples.size < AudioConfig.WIN_LENGTH) return 0 to FloatArray(0)
        val x = FloatArray(samples.size) { samples[it] / 32768f }
        val all = LogMelProcessor().process(x, 0, x.size)
        val frames = all.size / AudioConfig.N_MELS
        val cols = minOf(frames, maxColumns)
        val out = FloatArray(cols * AudioConfig.N_MELS) { Float.NEGATIVE_INFINITY }
        for (f in 0 until frames) {
            val c = (f.toLong() * cols / frames).toInt()
            for (m in 0 until AudioConfig.N_MELS) {
                val v = all[f * AudioConfig.N_MELS + m]
                if (v > out[c * AudioConfig.N_MELS + m]) out[c * AudioConfig.N_MELS + m] = v
            }
        }
        return cols to out
    }
}
