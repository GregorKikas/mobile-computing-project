package com.heardelock.audio

import com.heardelock.ml.Prediction
import com.heardelock.ml.SoundClassifier

/**
 * Streams microphone samples through the onset gate; for each onset, waits until a full 1 s window
 * [onset - 0.2 s, onset + 0.8 s) is buffered, computes the log-mel spectrogram and classifies it.
 * No audio is persisted. Pure Kotlin (no Android types) so it is unit-testable.
 */
class AudioEventProcessor(
    private val classifier: SoundClassifier,
    private val listener: Listener,
) {
    interface Listener {
        fun onOnset(sampleIndex: Long, energyDb: Double, flux: Double)
        /** prediction == null means the window was analysed but no model is available. */
        fun onWindowClassified(sampleIndex: Long, prediction: Prediction?, logMel: FloatArray)
        fun onLevel(energyDb: Double, floorDb: Double) {}
    }

    private val buffer = AudioBuffer()
    private val gate = OnsetGate()
    private val logMel = LogMelProcessor()
    private val pending = ArrayDeque<Long>()
    private val frame = FloatArray(AudioConfig.ONSET_FRAME)
    private var frameFill = 0
    private var frameStart = 0L
    private var levelCounter = 0

    fun reset() { buffer.reset(); gate.reset(); pending.clear(); frameFill = 0; frameStart = 0 }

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
                if (r.onset) {
                    listener.onOnset(frameStart, r.energyDb, r.flux)
                    pending.addLast(frameStart)
                }
            }
        }
        while (pending.isNotEmpty()) {
            val start = maxOf(0L, pending.first() - AudioConfig.PRE_ONSET_SAMPLES)
            if (buffer.totalWritten < start + AudioConfig.WINDOW_SAMPLES) break
            val onsetIndex = pending.removeFirst()
            val window = buffer.read(start, AudioConfig.WINDOW_SAMPLES) ?: continue
            val features = logMel.process(window)
            listener.onWindowClassified(onsetIndex, classifier.classify(features), features)
        }
    }
}
