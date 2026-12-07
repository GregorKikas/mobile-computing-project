package com.heardelock

import com.heardelock.data.SensorStrategy
import org.junit.Assert.assertEquals
import org.junit.Test

/** A fresh installation (and any non-production stored value) must use the production magnetometer detector. */
class SensorStrategyDefaultTest {
    @Test fun freshInstallationUsesTheCombinedMagnetometerDetector() {
        assertEquals(SensorStrategy.MAGNETIC_FRAME, SensorStrategy.forMonitoring(null))
    }

    @Test fun rejectedOrUnknownStoredStrategiesAreNeverUsedForMonitoring() {
        for (s in listOf("BAROMETER", "MAGNETOMETER", "WIFI_ONLY", "garbage", ""))
            assertEquals(s, SensorStrategy.MAGNETIC_FRAME, SensorStrategy.forMonitoring(s))
        assertEquals(SensorStrategy.MAGNETIC_FRAME, SensorStrategy.forMonitoring("MAGNETIC_FRAME"))
    }

    @Test fun onlyTheProductionStrategyIsSelectable() {
        assertEquals(listOf(SensorStrategy.MAGNETIC_FRAME), SensorStrategy.SELECTABLE)
        assertEquals(SensorStrategy.MAGNETIC_FRAME, SensorStrategy.DEFAULT)
    }
}
