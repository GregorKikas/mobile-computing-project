package com.heardelock.audio

import com.heardelock.ml.ModelStatus
import com.heardelock.ml.Prediction
import com.heardelock.ml.SoundClassifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class AudioPipelineTest {
    private fun res(name: String) = File(javaClass.classLoader!!.getResource("parity/$name")!!.toURI())

    @Test fun logMelMatchesPythonReference() {
        val wav = WavIO.read(res("parity_input.wav"))
        assertEquals(16000, wav.sampleRate); assertEquals(1, wav.channels); assertEquals(16, wav.bitsPerSample)
        val x = FloatArray(wav.samples.size) { wav.samples[it] / 32768f }
        val kotlin = LogMelProcessor().process(x, 0, AudioConfig.WINDOW_SAMPLES)
        val ref = res("parity_logmel.csv").readLines().filter { it.isNotBlank() }.map { l -> l.split(',').map { it.toFloat() } }
        assertEquals(AudioConfig.N_FRAMES, ref.size)
        assertEquals(AudioConfig.N_FRAMES * AudioConfig.N_MELS, kotlin.size)
        var maxDiff = 0f
        for (f in ref.indices) for (m in 0 until AudioConfig.N_MELS) maxDiff = maxOf(maxDiff, abs(ref[f][m] - kotlin[f * AudioConfig.N_MELS + m]))
        println("Kotlin vs Python log-mel max abs diff = $maxDiff")
        assertTrue("max diff $maxDiff", maxDiff < 1e-3f)
    }

    @Test fun onsetGateMatchesPythonReference() {
        val wav = WavIO.read(res("parity_input.wav"))
        val x = FloatArray(wav.samples.size) { wav.samples[it] / 32768f }
        val gate = OnsetGate()
        val onsets = ArrayList<Int>()
        var i = 0
        while (i + AudioConfig.ONSET_FRAME <= x.size) { if (gate.process(x, i).onset) onsets += i; i += AudioConfig.ONSET_FRAME }
        val ref = res("parity_onsets.txt").readLines().filter { it.isNotBlank() }.map { it.trim().toInt() }
        assertEquals(ref, onsets)
    }

    @Test fun wavRoundTripIsExactThreeSecondClip() {
        val f = File.createTempFile("clip", ".wav")
        val s = ShortArray(AudioConfig.CLIP_SAMPLES) { ((it % 200) - 100).toShort() }
        WavIO.write(f, s)
        assertEquals(44L + AudioConfig.CLIP_SAMPLES * 2, f.length())
        val w = WavIO.read(f)
        assertEquals(16000, w.sampleRate); assertEquals(1, w.channels); assertEquals(16, w.bitsPerSample)
        assertTrue(s.contentEquals(w.samples))
        f.delete()
    }

    @Test fun processorClassifiesEveryWindowOnTheHalfSecondGridAndReportsMissingModel() {
        val windows = ArrayList<Long>()
        val preds = ArrayList<Prediction?>()
        val noModel = object : SoundClassifier {
            override val status = ModelStatus.NotAvailable
            override val labels = AudioConfig.CLASS_LABELS
            override fun classify(logMel: FloatArray): Prediction? { assertEquals(98 * 64, logMel.size); return null }
        }
        val proc = AudioEventProcessor(noModel, object : AudioEventProcessor.Listener {
            override fun onOnset(sampleIndex: Long, energyDb: Double, flux: Double) {}
            override fun onWindowClassified(sampleIndex: Long, prediction: Prediction?, logMel: FloatArray) { windows += sampleIndex; preds += prediction }
        })
        val wav = WavIO.read(res("parity_input.wav"))
        // feed 1.5 s + 1 s of silence in 100 ms chunks
        val all = wav.samples + ShortArray(16000)
        var i = 0
        while (i < all.size) { val n = minOf(1600, all.size - i); proc.accept(all.copyOfRange(i, i + n), n); i += n }
        // 1.5 s + 1 s = 40000 samples -> windows start at 0, 0.5, 1.0, 1.5 s (same grid as ml windows.window_starts)
        assertEquals(listOf(0L, 8000L, 16000L, 24000L), windows)
        assertEquals(AudioEventProcessor.windowStarts(all.size.toLong()), windows)
        assertTrue(preds.all { it == null })
    }

    @Test fun audioBufferRejectsOverwrittenRanges() {
        val b = AudioBuffer(1000)
        b.write(ShortArray(1500) { 1 }, 1500)
        assertNull(b.read(0, 100))
        assertEquals(100, b.read(1400, 100)!!.size)
    }
}
