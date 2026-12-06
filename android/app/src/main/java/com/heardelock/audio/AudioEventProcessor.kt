package com.heardelock.audio

import com.heardelock.ml.Prediction
import com.heardelock.ml.SoundClassifier

/**
 * Streams microphone samples and classifies EVERY 1 s window on the fixed grid [k * 0.5 s, k * 0.5 s + 1 s),
 * k = 0, 1, 2, ... counted from the start of the microphone episode (AudioConfig.STREAM_HOP_SAMPLES). This is exactly
 * the window grid of the Python training, evaluation and session replay (ml/src/training/windows.py), so a model is
 * evaluated on the same inputs it sees on the phone. No audio is persisted.
 *
 * The onset gate is kept only for the live level / onset statistics; it no longer decides which windows are classified.
 * Pure Kotlin (no Android types) so it is unit-testable.
 */
class AudioEventProcessor(
    private val classifier: SoundClassifier,
    private val listener: Listener,
) {
    interface Listener {
        fun onOnset(sampleIndex: Long, energyDb: Double, flux: Double) {}
        /** [windowStart] = first sample of the window in the episode; prediction == null means no model is available. */
        fun onWindowClassified(windowStart: Long, prediction: Prediction?, logMel: FloatArray)
        fun onLevel(energyDb: Double, floorDb: Double) {}
    }

    private val buffer = AudioBuffer()
    private val gate = OnsetGate()
    private val logMel = LogMelProcessor()
    private val frame = FloatArray(AudioConfig.ONSET_FRAME)
    private var frameFill = 0
    private var frameStart = 0L
    private var levelCounter = 0
    private var nextWindow = 0L

    fun reset() { buffer.reset(); gate.reset(); frameFill = 0; frameStart = 0; nextWindow = 0 }

    fun accept(chunk: ShortArray, count: Int) {
        val base = buffer.totalWritten
        buffer.write(chunk, count)
        for (i in 0 until count) {
            if (frameFill == 0) frameStart = base + i
            frame[frameFill++] = chunk[i] / 32768f
            if (frameFill == AudioConfig.ONSET_FRAME) {
                frameFill = 0
                val r = gate.process(frame)
                if (++levelCounter % 5 == 0) listener.onLevel(r.energyDb, r.floorDb)
                if (r.onset) listener.onOnset(frameStart, r.energyDb, r.flux)
            }
        }
        while (buffer.totalWritten >= nextWindow + AudioConfig.WINDOW_SAMPLES) {
            val start = nextWindow
            nextWindow += AudioConfig.STREAM_HOP_SAMPLES
            val window = buffer.read(start, AudioConfig.WINDOW_SAMPLES) ?: continue
            val features = logMel.process(window)
            listener.onWindowClassified(start, classifier.classify(features), features)
        }
    }

    companion object {
        /** Window starts for a recording of [n] samples (no padding); identical to ml windows.window_starts. */
        fun windowStarts(n: Long): List<Long> =
            if (n < AudioConfig.WINDOW_SAMPLES) emptyList()
            else (0L..(n - AudioConfig.WINDOW_SAMPLES) step AudioConfig.STREAM_HOP_SAMPLES.toLong()).toList()
    }
}
