package com.heardelock.audio

/**
 * Turns per-window p(lock) values into LOCK EVENTS (same rule as ml/src/evaluation/session.py; checked against the
 * shared parity vectors in src/test/resources/parity/lock_event_vectors.json):
 *  - feed windows in time order; a window is positive when p(lock) >= [threshold];
 *  - an event is confirmed when [consecutive] positive windows follow each other; the decision time is the end of the
 *    confirming window (start + 1 s);
 *  - further positive windows of the same run are merged into that event (no duplicate entries);
 *  - a new run can only create a new event [refractorySec] after the previous event.
 * Pure Kotlin, no Android types.
 */
class LockEventDetector(
    val threshold: Float,
    val consecutive: Int,
    val refractorySec: Double = REFRACTORY_SEC,
) {
    data class LockEvent(val decisionSec: Double, val firstWindowStartSec: Double, var peakP: Float, var windows: Int)

    private var run = 0
    private var runStart = 0.0
    private var peak = 0f
    private var current: LockEvent? = null
    private var lastEventSec: Double? = null

    fun reset() { run = 0; peak = 0f; current = null; lastEventSec = null }

    /** Returns a NEW event when this window confirms one, otherwise null. */
    fun feed(windowStartSec: Double, pLock: Float): LockEvent? {
        val end = windowStartSec + AudioConfig.WINDOW_SAMPLES.toDouble() / AudioConfig.SAMPLE_RATE
        if (pLock >= threshold) {
            if (run == 0) { runStart = windowStartSec; peak = pLock }
            run++
            peak = maxOf(peak, pLock)
            current?.let { it.windows++; it.peakP = maxOf(it.peakP, pLock); return null }
            val last = lastEventSec
            if (run >= consecutive && (last == null || end - last >= refractorySec)) {
                val e = LockEvent(end, runStart, peak, run)
                current = e; lastEventSec = end
                return e
            }
            return null
        }
        run = 0; current = null
        return null
    }

    companion object {
        const val REFRACTORY_SEC = 5.0
        /** Used when no model metadata provides a decision rule. */
        const val DEFAULT_THRESHOLD = 0.8f
        const val DEFAULT_CONSECUTIVE = 1
    }
}
