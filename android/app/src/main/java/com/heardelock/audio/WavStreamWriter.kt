package com.heardelock.audio

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Streams PCM16 mono to a WAV file; the header sizes are patched on close(). */
class WavStreamWriter(file: File, private val sampleRate: Int = AudioConfig.SAMPLE_RATE) {
    private val raf = RandomAccessFile(file, "rw").apply { setLength(0); write(ByteArray(44)) }
    var samplesWritten = 0L
        private set

    @Synchronized
    fun write(samples: ShortArray, count: Int) {
        val bb = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) bb.putShort(samples[i])
        raf.write(bb.array()); samplesWritten += count
    }

    @Synchronized
    fun close() {
        val data = (samplesWritten * 2).toInt()
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()); h.putInt(36 + data); h.put("WAVE".toByteArray())
        h.put("fmt ".toByteArray()); h.putInt(16); h.putShort(1); h.putShort(1)
        h.putInt(sampleRate); h.putInt(sampleRate * 2); h.putShort(2); h.putShort(16)
        h.put("data".toByteArray()); h.putInt(data)
        raf.seek(0); raf.write(h.array()); raf.close()
    }
}
