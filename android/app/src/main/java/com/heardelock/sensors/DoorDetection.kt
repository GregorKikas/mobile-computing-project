package com.heardelock.sensors

enum class DoorSensorEventType {
    POSSIBLE_DOOR_OPENING,      // earliest onset: the microphone is started here
    DOOR_OPENING_CONFIRMED,
    DOOR_OPENING_CANCELLED,     // onset not confirmed (likely not a door)
    DOOR_CLOSING,
    DOOR_CLOSED,
}

enum class DetectorState { IDLE, POSSIBLE_DOOR_OPENING, DOOR_OPENING_CONFIRMED, DOOR_CLOSING, REFRACTORY }

enum class DoorSensorSource(val label: String) { BAROMETER("barometer"), MAGNETOMETER("magnetometer") }

data class DoorSensorEvent(
    val type: DoorSensorEventType,
    val tNanos: Long,
    val source: DoorSensorSource,
    val detail: String,
)

interface DoorEventDetector {
    val source: DoorSensorSource
    val state: DetectorState
    /** [tNanos] is the SensorEvent timestamp (elapsed-realtime nanoseconds). */
    fun onSample(tNanos: Long, values: FloatArray): List<DoorSensorEvent>
    fun reset()
}
