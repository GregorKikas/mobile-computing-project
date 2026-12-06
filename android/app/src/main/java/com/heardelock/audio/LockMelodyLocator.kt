package com.heardelock.audio

import com.heardelock.sensors.ToneDetector
import kotlin.math.abs

/**
 * Proposes the locking-melody interval of a recording for the collection screen's annotation step (the user confirms
 * or adjusts it). Same rule as ml/src/dataset/annotate_lock.py: the first tone group with >= 2 distinct notes of this
 * lock (2094 / 2625 / 3500 / 4188 Hz, +-150 Hz) including ~3.5 kHz; interval = its first .. last lock note.
 * A proposal is never saved without the user confirming it. Pure Kotlin.
 */
object LockMelodyLocator {
    val LOCK_NOTES_HZ = listOf(2094.0, 2625.0, 3500.0, 4188.0)
    const val TOL_HZ = 150.0

    data class Proposal(val startSec: Double, val endSec: Double, val description: String)

    fun propose(samples: ShortArray, sampleRate: Int = AudioConfig.SAMPLE_RATE): Proposal? {
        val x = FloatArray(samples.size) { samples[it] / 32768f }
        for (g in ToneDetector.detect(x, sampleRate)) {
            val lockNotes = g.notes.filter { n -> LOCK_NOTES_HZ.any { abs(n.freqHz - it) <= TOL_HZ } }
            val distinct = lockNotes.map { n -> LOCK_NOTES_HZ.minBy { abs(it - n.freqHz) } }.toSet()
            if (distinct.size >= 2 && 3500.0 in distinct) {
                val s = lockNotes.minOf { it.startSample } / sampleRate.toDouble()
                val e = lockNotes.maxOf { it.startSample / sampleRate.toDouble() + it.durSec }
                return Proposal(s, e, g.describe())
            }
        }
        return null
    }
}
