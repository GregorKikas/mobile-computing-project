package com.heardelock.sensors

/**
 * OPTIONAL step-detector CONTEXT (walking / stationary) for the Home, Debug, shadow-log and History views.
 *
 * Context only, never a lock-detection input: it does not trigger or suppress the microphone, does not gate the
 * magnetometer crossing detector, does not change a crossing direction and does not influence E0 or a lock-event
 * decision. Nothing in the production chain (CombinedCrossingDetector → DoorTriggerMapper → EventStateMachine →
 * AudioEventProcessor/LockEventDetector) reads it. When the sensor is missing or the Physical-activity permission is
 * denied, [available] stays false, [walking] is null ("no step context") and monitoring runs exactly the same.
 * Pure Kotlin (unit-tested); fed only while monitoring (or the calibration experiment) is running.
 */
class StepContext(private val walkingWindowMs: Long = WALKING_WINDOW_MS) {
    companion object { const val WALKING_WINDOW_MS = 3_000L }

    /** True only while a step-detector listener is registered. */
    @Volatile var available = false
    /** Time of the last step (elapsed-realtime ms, same clock as SensorEvent.timestamp / 1e6). */
    @Volatile var lastStepMs: Long? = null
        private set
    @Volatile var steps = 0
        private set

    fun onStep(tMs: Long) { lastStepMs = tMs; steps++ }

    /** null = no step context (sensor missing, permission denied, or not running); true = a step within the window. */
    fun walking(nowMs: Long): Boolean? = if (!available) null else lastStepMs?.let { nowMs - it < walkingWindowMs } ?: false

    fun reset() { available = false; lastStepMs = null; steps = 0 }
}
