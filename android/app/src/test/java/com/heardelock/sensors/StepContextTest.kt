package com.heardelock.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The optional step-detector walking context (display only). */
class StepContextTest {
    @Test fun withoutSensorOrPermissionThereIsNoStepContext() {
        val c = StepContext()
        assertNull(c.walking(10_000))
        c.onStep(9_000)                 // even a stray event does not create context while unavailable
        assertNull(c.walking(10_000))
    }

    @Test fun walkingMeansAStepWithinThreeSeconds() {
        val c = StepContext().apply { available = true }
        assertEquals(false, c.walking(10_000))          // registered, no step yet: stationary
        c.onStep(10_000)
        assertEquals(true, c.walking(12_999))
        assertEquals(false, c.walking(13_000))
        assertEquals(1, c.steps)
    }

    @Test fun resetClearsEverything() {
        val c = StepContext().apply { available = true; onStep(5) }
        c.reset()
        assertFalse(c.available); assertNull(c.lastStepMs); assertEquals(0, c.steps); assertTrue(c.walking(10) == null)
    }
}
