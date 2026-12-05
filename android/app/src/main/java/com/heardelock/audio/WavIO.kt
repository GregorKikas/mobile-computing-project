package com.heardelock.audio

import java.io.DataInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Minimal PCM 16-bit mono WAV reader/writer. */
object WavIO {
    fun write(file: File, samples: ShortArray, sampleRate: Int = AudioConfig.SAMPLE_RATE) {
        val dataBytes = samples.size * 2
        val bb = ByteBuffer.allocate(44 + dataBytes).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("RIFF".toByteArray()); bb.putInt(36 + dataBytes); bb.put("WAVE".toByteArray())
        bb.put("fmt ".toByteArray()); bb.putInt(16); bb.putShort(1); bb.putShort(1)
        bb.putInt(sampleRate); bb.putInt(sampleRate * 2); bb.putShort(2); bb.putShort(16)
        bb.put("data".toByteArray()); bb.putInt(dataBytes)
        for (s in samples) bb.putShort(s)
        FileOutputStream(file).use { it.write(bb.array()) }
    }

    data class Wav(val sampleRate: Int, val channels: Int, val bitsPerSample: Int, val samples: ShortArray)

    fun read(file: File): Wav {
        val bytes = DataInputStream(FileInputStream(file)).use { it.readBytes() }
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") { "Not a RIFF/WAVE file" }
        var pos = 12
        var sr = 0; var ch = 0; var bits = 0
        var samples: ShortArray? = null
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4)
            val size = bb.getInt(pos + 4)
            val body = pos + 8
            if (id == "fmt ") {
                ch = bb.getShort(body + 2).toInt(); sr = bb.getInt(body + 4); bits = bb.getShort(body + 14).toInt()
            } else if (id == "data") {
                val n = minOf(size, bytes.size - body) / 2
                samples = ShortArray(n) { bb.getShort(body + it * 2) }
            }
            pos = body + size + (size and 1)
        }
        return Wav(sr, ch, bits, requireNotNull(samples) { "No data chunk" })
    }
}
