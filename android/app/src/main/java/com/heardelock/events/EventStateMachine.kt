package com.heardelock.events

/** Door-event states shown in the UI (Part 4C). */
enum class DoorEventState {
    ARMED, BASELINE, POSSIBLE_DOOR_EVENT, DOOR_OPENING, MICROPHONE_RECORDING,
    DOOR_CLOSED, WAITING_FOR_LOCK_SOUND, EVENT_COMPLETE, UNKNOWN
}

enum class EpisodeKind { DEPARTURE, ARRIVAL }

/** Logged outcomes. Wording never claims that the lock physically engaged. */
enum class LoggedEventType(val title: String, val alert: Boolean = false) {
    LOCK_SOUND_DETECTED("Lock sound detected"),
    UNLOCK_SOUND_DETECTED("Unlock sound detected"),
    DOOR_OPENED("Door opened"),
    DOOR_CLOSED("Door closed"),
    DOOR_CLOSED_NO_LOCK_SOUND("Door closed — no lock sound detected", alert = true),
    DEPARTURE_NOT_VERIFIED("Departure not verified"),
    ARRIVAL_NOT_VERIFIED("Arrival not verified"),
    ARRIVAL_DETECTED("Arrival detected"),
    TRIGGER_NO_DOOR_SOUND("Door trigger — no door sound heard"),
}

data class LoggedEvent(
    val type: LoggedEventType,
    val tMs: Long,
    val kind: EpisodeKind?,
    val detail: String,
    val confidence: Float? = null,
    val probabilities: Map<String, Float>? = null,
)

sealed interface SmInput {
    val tMs: Long
    data class DoorOpeningOnset(override val tMs: Long, val source: String, val detail: String = "") : SmInput
    data class DoorOpeningConfirmed(override val tMs: Long, val source: String) : SmInput
    data class DoorTriggerCancelled(override val tMs: Long, val source: String) : SmInput
    data class DoorClosedBySensor(override val tMs: Long, val source: String) : SmInput
    data class SoundDetected(override val tMs: Long, val label: String, val confidence: Float, val probabilities: Map<String, Float> = emptyMap()) : SmInput
    /** connectedToHome: true = on home Wi-Fi, false = not connected to it, null = unknown (e.g. SSID hidden). */
    data class HomeWifiChanged(override val tMs: Long, val connectedToHome: Boolean?) : SmInput
    data class ManualArrival(override val tMs: Long) : SmInput
    data class MicrophoneFailed(override val tMs: Long, val reason: String) : SmInput
    data class Tick(override val tMs: Long) : SmInput
}

data class SmOutput(
    val startMic: String? = null,   // reason
    val stopMic: String? = null,    // reason
    val events: List<LoggedEvent> = emptyList(),
)

/**
 * Departure / arrival event logic (Part 8). Deterministic and free of Android types: all time comes
 * from the inputs (elapsed-realtime ms), so every transition is unit-tested.
 */
class EventStateMachine(val config: Config = Config()) {
    data class Config(
        val lockWindowMs: Long = 10_000,
        val maxListenMs: Long = 180_000,
        val cancelledTriggerGraceMs: Long = 15_000,
        val departureLookbackMs: Long = 10 * 60_000,
        val arrivalMinAwayMs: Long = 60_000,
        val postUnlockListenMs: Long = 60_000,
        val minConfidence: Float = 0.6f,
    )

    data class Episode(
        val kind: EpisodeKind,
        val startMs: Long,
        val reason: String,
        var endByMs: Long,
        var sensorOpening: Boolean = false,
        var openingConfirmed: Boolean = false,
        var heardOpen: Boolean = false,
        var heardUnlock: Boolean = false,
        var closeAtMs: Long? = null,
        var closeLogged: Boolean = false,
        var openLogged: Boolean = false,
        var anyDoorSound: Boolean = false,
    )

    var state: DoorEventState = DoorEventState.ARMED
        private set
    var episode: Episode? = null
        private set
    var micOn = false
        private set
    var homeWifi: Boolean? = null
        private set
    private var wifiLeftAtMs: Long? = null
    private var lastDepartureEvidenceMs: Long? = null
    private var firstInputMs: Long? = null
    private var finishedAtMs = 0L

    fun handle(input: SmInput): SmOutput {
        val t = input.tMs
        if (firstInputMs == null) firstInputMs = t
        val events = ArrayList<LoggedEvent>()
        var start: String? = null
        var stop: String? = null

        fun log(type: LoggedEventType, detail: String, conf: Float? = null, probs: Map<String, Float>? = null) {
            events += LoggedEvent(type, t, episode?.kind, detail, conf, probs)
        }
        fun begin(kind: EpisodeKind, reason: String) {
            episode = Episode(kind, t, reason, t + config.maxListenMs)
            if (!micOn) { micOn = true; start = reason }
        }
        fun finish(reason: String, final: DoorEventState = DoorEventState.EVENT_COMPLETE) {
            if (micOn) { micOn = false; stop = reason }
            episode = null
            state = final
            finishedAtMs = t
        }

        when (input) {
            is SmInput.DoorOpeningOnset -> {
                val ep = episode
                if (ep == null) {
                    val kind = if (homeWifi == false) EpisodeKind.ARRIVAL else EpisodeKind.DEPARTURE
                    begin(kind, "Door-opening onset (${input.source})")
                    episode!!.sensorOpening = true
                    state = DoorEventState.POSSIBLE_DOOR_EVENT
                } else {
                    ep.sensorOpening = true
                    ep.endByMs = maxOf(ep.endByMs, minOf(ep.startMs + config.maxListenMs, t + config.maxListenMs))
                    if (state != DoorEventState.WAITING_FOR_LOCK_SOUND) state = DoorEventState.POSSIBLE_DOOR_EVENT
                }
            }
            is SmInput.DoorOpeningConfirmed -> episode?.let { ep ->
                ep.openingConfirmed = true
                if (!ep.openLogged) { ep.openLogged = true; log(LoggedEventType.DOOR_OPENED, "Confirmed by ${input.source}") }
                if (state != DoorEventState.WAITING_FOR_LOCK_SOUND) state = DoorEventState.DOOR_OPENING
            }
            is SmInput.DoorTriggerCancelled -> episode?.let { ep ->
                if (!ep.anyDoorSound && !ep.openingConfirmed && !ep.heardUnlock) {
                    ep.endByMs = minOf(ep.endByMs, t + config.cancelledTriggerGraceMs)
                    state = DoorEventState.MICROPHONE_RECORDING
                }
            }
            is SmInput.DoorClosedBySensor -> episode?.let { ep ->
                if (ep.closeAtMs == null) {
                    ep.closeAtMs = t
                    ep.closeLogged = true
                    log(LoggedEventType.DOOR_CLOSED, "Detected by ${input.source}")
                    state = DoorEventState.WAITING_FOR_LOCK_SOUND
                }
            }
            is SmInput.SoundDetected -> {
                val ep = episode
                if (ep != null && input.confidence >= config.minConfidence) {
                    val probs = input.probabilities.ifEmpty { null }
                    when (input.label) {
                        "door_open" -> {
                            ep.heardOpen = true; ep.anyDoorSound = true
                            if (!ep.openLogged) { ep.openLogged = true; log(LoggedEventType.DOOR_OPENED, "Door-open sound", input.confidence, probs) }
                            if (state != DoorEventState.WAITING_FOR_LOCK_SOUND) state = DoorEventState.DOOR_OPENING
                        }
                        "door_close" -> {
                            ep.anyDoorSound = true
                            ep.closeAtMs = t
                            if (!ep.closeLogged) { ep.closeLogged = true; log(LoggedEventType.DOOR_CLOSED, "Door-close sound", input.confidence, probs) }
                            state = DoorEventState.WAITING_FOR_LOCK_SOUND
                        }
                        "lock" -> {
                            ep.anyDoorSound = true
                            log(LoggedEventType.LOCK_SOUND_DETECTED,
                                if (ep.closeAtMs != null) "Lock sound %.1f s after door close".format((t - ep.closeAtMs!!) / 1000.0) else "Lock sound (door close not heard)",
                                input.confidence, probs)
                            if (ep.kind == EpisodeKind.DEPARTURE) lastDepartureEvidenceMs = t
                            finish("Lock sound detected")
                        }
                        "unlock" -> {
                            ep.heardUnlock = true; ep.anyDoorSound = true
                            log(LoggedEventType.UNLOCK_SOUND_DETECTED, "Unlock sound", input.confidence, probs)
                            if (ep.kind == EpisodeKind.ARRIVAL) {
                                log(LoggedEventType.ARRIVAL_DETECTED, "Unlock sound heard after ${ep.reason}", input.confidence, probs)
                                ep.endByMs = minOf(ep.startMs + config.maxListenMs, t + config.postUnlockListenMs)
                                    .coerceAtLeast(t + 15_000)
                            }
                            if (state != DoorEventState.WAITING_FOR_LOCK_SOUND) state = DoorEventState.MICROPHONE_RECORDING
                        }
                        else -> Unit // "other": ignored
                    }
                }
            }
            is SmInput.HomeWifiChanged -> {
                val prev = homeWifi
                homeWifi = input.connectedToHome
                if (prev == true && input.connectedToHome == false) {
                    wifiLeftAtMs = t
                    val recent = lastDepartureEvidenceMs?.let { t - it <= config.departureLookbackMs } == true
                    if (episode == null && !recent) {
                        events += LoggedEvent(LoggedEventType.DEPARTURE_NOT_VERIFIED, t, EpisodeKind.DEPARTURE,
                            "Left home Wi-Fi without an observed lock sound in the last ${config.departureLookbackMs / 60000} min")
                    }
                } else if (prev == false && input.connectedToHome == true) {
                    val away = wifiLeftAtMs?.let { t - it } ?: Long.MAX_VALUE
                    if (episode == null && away >= config.arrivalMinAwayMs) {
                        begin(EpisodeKind.ARRIVAL, "Home Wi-Fi reconnected")
                        state = DoorEventState.MICROPHONE_RECORDING
                    }
                }
            }
            is SmInput.ManualArrival -> if (episode == null) {
                begin(EpisodeKind.ARRIVAL, "Manual arrival monitoring")
                state = DoorEventState.MICROPHONE_RECORDING
            }
            is SmInput.MicrophoneFailed -> if (episode != null) {
                micOn = false
                episode = null
                state = DoorEventState.UNKNOWN
                events += LoggedEvent(LoggedEventType.DEPARTURE_NOT_VERIFIED, t, null, "Microphone unavailable: ${input.reason}")
            }
            is SmInput.Tick -> episode?.let { ep ->
                val close = ep.closeAtMs
                if (close != null && t - close >= config.lockWindowMs) {
                    if (ep.kind == EpisodeKind.DEPARTURE) {
                        log(LoggedEventType.DOOR_CLOSED_NO_LOCK_SOUND, "No lock sound within ${config.lockWindowMs / 1000} s of door close")
                        lastDepartureEvidenceMs = t
                    } else {
                        // Arrival: the door closed behind the user; a missing auto-lock sound is logged, not alerted.
                        events += LoggedEvent(LoggedEventType.DOOR_CLOSED_NO_LOCK_SOUND, t, EpisodeKind.ARRIVAL,
                            "Arrival: no lock sound within ${config.lockWindowMs / 1000} s of door close")
                    }
                    finish("No lock sound within ${config.lockWindowMs / 1000} s", DoorEventState.DOOR_CLOSED)
                } else if (t >= ep.endByMs) {
                    val reason = if (t - ep.startMs >= config.maxListenMs) "3-minute listening timeout" else "Listening window ended"
                    when {
                        ep.kind == EpisodeKind.ARRIVAL && !ep.heardUnlock ->
                            log(LoggedEventType.ARRIVAL_NOT_VERIFIED, "No unlock sound captured after ${ep.reason}; the unlock melody may have played before the microphone started")
                        ep.kind == EpisodeKind.ARRIVAL -> Unit
                        !ep.anyDoorSound && !ep.openingConfirmed ->
                            log(LoggedEventType.TRIGGER_NO_DOOR_SOUND, "${ep.reason}: no door sound heard")
                        else -> {
                            log(LoggedEventType.DEPARTURE_NOT_VERIFIED, "Door activity observed but no door-close/lock sequence heard")
                            lastDepartureEvidenceMs = t
                        }
                    }
                    finish(reason, if (ep.kind == EpisodeKind.ARRIVAL && ep.heardUnlock) DoorEventState.EVENT_COMPLETE else DoorEventState.UNKNOWN)
                } else if (state == DoorEventState.POSSIBLE_DOOR_EVENT && t - ep.startMs > 500) {
                    // keep showing that the microphone is actually recording while waiting for confirmation/sound
                    if (!ep.openingConfirmed) state = DoorEventState.MICROPHONE_RECORDING
                }
            } ?: run {
                val settled = t - (firstInputMs ?: t) >= 3_000
                when (state) {
                    DoorEventState.ARMED -> if (settled) state = DoorEventState.BASELINE
                    DoorEventState.EVENT_COMPLETE, DoorEventState.DOOR_CLOSED, DoorEventState.UNKNOWN ->
                        if (t - finishedAtMs >= 5_000) state = DoorEventState.BASELINE
                    else -> Unit
                }
            }
        }
        return SmOutput(start, stop, events)
    }
}
