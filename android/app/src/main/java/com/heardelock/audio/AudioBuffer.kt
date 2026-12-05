package com.heardelock.audio

/** Ring buffer of float samples addressed by absolute sample index since the recording started. */
class AudioBuffer(private val capacity: Int = AudioConfig.SAMPLE_RATE * 4) {
    private val data = FloatArray(capacity)
    var totalWritten: Long = 0
        private set

    @Synchronized
    fun write(samples: ShortArray, count: Int) {
        for (i in 0 until count) {
            data[((totalWritten + i) % capacity).toInt()] = samples[i] / 32768f
        }
        totalWritten += count
    }

    /** Copies [length] samples starting at absolute index [start]; null if not (or no longer) available. */
    @Synchronized
    fun read(start: Long, length: Int): FloatArray? {
        if (start < 0 || start + length > totalWritten || start < totalWritten - capacity) return null
        return FloatArray(length) { data[((start + it) % capacity).toInt()] }
    }

    @Synchronized
    fun reset() { totalWritten = 0 }
}
