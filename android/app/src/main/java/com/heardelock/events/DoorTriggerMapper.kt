package com.heardelock.events

import com.heardelock.sensors.DoorSensorEvent
import com.heardelock.sensors.DoorSensorEventType

/**
 * Pure mapping from door-sensor detector events to state-machine inputs (used by MonitoringEngine and by the
 * unit tests that drive detector → state machine end to end). Every POSSIBLE_DOOR_OPENING becomes a
 * DoorOpeningOnset, whatever the eventual crossing direction: the microphone therefore starts on inward crossings
 * too, without Wi-Fi reconnection or the manual button.
 */
object DoorTriggerMapper {
    fun toInput(e: DoorSensorEvent): SmInput? {
        val tMs = e.tNanos / 1_000_000
        return when (e.type) {
            DoorSensorEventType.POSSIBLE_DOOR_OPENING -> SmInput.DoorOpeningOnset(tMs, e.source.label, e.detail)
            DoorSensorEventType.DOOR_OPENING_CONFIRMED -> SmInput.DoorOpeningConfirmed(tMs, e.source.label, e.direction)
            DoorSensorEventType.DOOR_OPENING_CANCELLED -> SmInput.DoorTriggerCancelled(tMs, e.source.label)
            DoorSensorEventType.DOOR_CLOSING -> null
            DoorSensorEventType.DOOR_CLOSED -> SmInput.DoorClosedBySensor(tMs, e.source.label)
        }
    }
}
