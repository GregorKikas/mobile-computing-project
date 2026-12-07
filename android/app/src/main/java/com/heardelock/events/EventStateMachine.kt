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
    /** A crossing was observed and the microphone listened for the whole observation period without a lock event. */
    LOCK_NOT_DETECTED("Lock sound not detected within the observation period", alert = true),
    /** The lock sound could not be checked: no model, microphone failure or invalid audio. Never a positive or negative claim. */
    VERIFICATION_UNAVAILABLE("Verification unavailable"),
    /** Legacy (no longer produced since `unlock` stopped being a sound class, 2026-12-06); kept so older history rows display. */
    UNLOCK_SOUND_DETECTED("Unlock sound detected"),
    DOOR_OPENED("Door opened"),
    DOOR_CLOSED("Door closed"),
    /** Legacy (until 2026-12-06: 10 s after a door-close sound); kept so older history rows display. */
    DOOR_CLOSED_NO_LOCK_SOUND("Door closed — no lock sound detected", alert = true),
    DEPARTURE_NOT_VERIFIED("Departure not verified"),
    ARRIVAL_NOT_VERIFIED("Arrival — no lock sound heard"),
    /** Legacy (was only produced by an unlock sound); kept so older history rows display. */
    ARRIVAL_DETECTED("Arrival detected"),
    TRIGGER_NO_DOOR_SOUND("Door trigger — no crossing confirmed, no lock sound"),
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
    /**
     * [direction] from the door-frame crossing detector: "OUT" → departure, "IN" → arrival (both override the Wi-Fi
     * based guess made at onset); "UNCERTAIN" → handled as a departure (fail-safe, never assumed to be an arrival);
     * null → the detector cannot tell direction, the onset guess stays.
     */
    data class DoorOpeningConfirmed(override val tMs: Long, val source: String, val direction: String? = null) : SmInput
    data class DoorTriggerCancelled(override val tMs: Long, val source: String) : SmInput
    data class DoorClosedBySensor(override val tMs: Long, val source: String) : SmInput
    /** A confirmed sound event from LockEventDetector (label "lock"); other labels are ignored. */
    data class SoundDetected(override val tMs: Long, val label: String, val confidence: Float, val probabilities: Map<String, Float> = emptyMap(), val detail: String? = null) : SmInput
    /** connectedToHome: true = on home Wi-Fi, false = not connected to it, null = unknown (e.g. SSID hidden). */
    data class HomeWifiChanged(override val tMs: Long, val connectedToHome: Boolean?) : SmInput
    data class ManualArrival(override val tMs: Long) : SmInput
    data class MicrophoneFailed(override val tMs: Long, val reason: String) : SmInput
    /**
     * Android silenced (true) or unsilenced (false) the running capture (AudioRecordingConfiguration.isClientSilenced).
     * The microphone keeps running, and a lock event heard in real audio still counts. But a period with silenced audio
     * can no longer end as "not detected": it ends as VERIFICATION_UNAVAILABLE.
     */
    data class MicrophoneSilenced(override val tMs: Long, val silenced: Boolean) : SmInput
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
 *
 * Doorway detection and sound recognition are separate: the magnetometer (or another door sensor) decides WHEN the
 * microphone runs and the crossing direction; the binary sound model only answers "lock melody or not". A door-sensor
 * onset starts the microphone in either direction; the episode ends at the first confirmed LOCK EVENT (SoundDetected
 * with label "lock", produced by LockEventDetector) or at the 3-minute timeout. Door-close detection is NOT a
 * prerequisite and never stops the microphone early. Any other label ("not_lock", legacy labels) is ignored; a
 * "not_lock" result never claims the door is unlocked, and a lock event never claims the bolt engaged.
 * Results: LOCK_SOUND_DETECTED, LOCK_NOT_DETECTED (departure / unknown direction), ARRIVAL_NOT_VERIFIED (arrival),
 * VERIFICATION_UNAVAILABLE (no model, microphone failure, or Android silenced the microphone during the observation
 * period), TRIGGER_NO_DOOR_SOUND (onset never confirmed).
 */
class EventStateMachine(val config: Config = Config()) {
    data class Config(
        val maxListenMs: Long = 180_000,
        val cancelledTriggerGraceMs: Long = 15_000,
        val departureLookbackMs: Long = 10 * 60_000,
        val arrivalMinAwayMs: Long = 60_000,
        /** false = MODEL NOT AVAILABLE: episodes end with VERIFICATION_UNAVAILABLE instead of a lock result. */
        val modelAvailable: Boolean = true,
    )

    data class Episode(
        var kind: EpisodeKind,
        val startMs: Long,
        val reason: String,
        var endByMs: Long,
        var sensorOpening: Boolean = false,
        var openingConfirmed: Boolean = false,
        var closeAtMs: Long? = null,
        var closeLogged: Boolean = false,
        var openLogged: Boolean = false,
        var lockHeard: Boolean = false,
        /** "OUT", "IN" or "UNCERTAIN" once a door-frame crossing was confirmed; null otherwise. */
        var direction: String? = null,
        /** Android-silenced audio in this episode: closed total and the start of an ongoing silenced stretch. */
        var silencedMs: Long = 0,
        var silencedSinceMs: Long? = null,
    ) {
        fun silencedTotalMs(now: Long) = silencedMs + (silencedSinceMs?.let { now - it } ?: 0)
    }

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
                // A late confirmation (e.g. the level-change detector) restores the full observation period.
                ep.endByMs = maxOf(ep.endByMs, ep.startMs + config.maxListenMs)
                if (input.direction != null) ep.direction = input.direction
                when (input.direction) {
                    "OUT" -> ep.kind = EpisodeKind.DEPARTURE
                    "IN" -> ep.kind = EpisodeKind.ARRIVAL
                    null -> Unit
                    else -> ep.kind = EpisodeKind.DEPARTURE   // uncertain direction: fail-safe, never assumed to be an arrival
                }
                val dir = when (input.direction) {
                    null -> ""
                    "OUT" -> " (outward crossing)"
                    "IN" -> " (inward crossing)"
                    else -> " (crossing direction uncertain — handled as a departure)"
                }
                if (!ep.openLogged) { ep.openLogged = true; log(LoggedEventType.DOOR_OPENED, "Confirmed by ${input.source}$dir") }
                if (state != DoorEventState.WAITING_FOR_LOCK_SOUND) state = DoorEventState.DOOR_OPENING
            }
            is SmInput.DoorTriggerCancelled -> episode?.let { ep ->
                if (!ep.lockHeard && !ep.openingConfirmed) {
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
                // Only a confirmed lock event counts. "not_lock" and any other label are ignored: they never end the
                // episode early and never prove that the door is unlocked. The decision rule (p(lock) >= T in K windows)
                // is applied ONLY by LockEventDetector, from the model's metadata; there is no second confidence gate here.
                if (ep != null && input.label == "lock") {
                    val probs = input.probabilities.ifEmpty { null }
                    ep.lockHeard = true
                    val after = (t - ep.startMs) / 1000.0
                    log(LoggedEventType.LOCK_SOUND_DETECTED,
                        "Lock melody detected %.1f s after the microphone started".format(after) +
                            (ep.closeAtMs?.let { " (%.1f s after the door-close signal)".format((t - it) / 1000.0) } ?: "") +
                            (input.detail?.let { "; $it" } ?: ""),
                        input.confidence, probs)
                    if (ep.kind == EpisodeKind.DEPARTURE) lastDepartureEvidenceMs = t
                    finish("Lock sound detected")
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
                val kind = episode?.kind
                micOn = false
                episode = null
                state = DoorEventState.UNKNOWN
                events += LoggedEvent(LoggedEventType.VERIFICATION_UNAVAILABLE, t, kind, "Microphone unavailable: ${input.reason}")
            }
            is SmInput.MicrophoneSilenced -> episode?.let { ep ->
                if (input.silenced) { if (ep.silencedSinceMs == null) ep.silencedSinceMs = t }
                else ep.silencedSinceMs?.let { since -> ep.silencedMs += t - since; ep.silencedSinceMs = null }
            }
            is SmInput.Tick -> episode?.let { ep ->
                if (t >= ep.endByMs) {
                    val reason = if (t - ep.startMs >= config.maxListenMs) "3-minute listening timeout" else "Listening window ended"
                    // Reaching the end of the window means no lock event was confirmed (a lock event finishes the episode).
                    val after = when (ep.direction) { "IN" -> "the inward crossing"; "OUT" -> "the outward crossing"; else -> ep.reason }
                    val window = "%d s".format((t - ep.startMs) / 1000)
                    val silencedMs = ep.silencedTotalMs(t)
                    when {
                        ep.sensorOpening && !ep.openingConfirmed ->
                            log(LoggedEventType.TRIGGER_NO_DOOR_SOUND, "${ep.reason}: not confirmed as a crossing; no lock sound")
                        !config.modelAvailable ->
                            log(LoggedEventType.VERIFICATION_UNAVAILABLE, "MODEL NOT AVAILABLE: the lock sound could not be checked after $after")
                        silencedMs > 0 ->
                            log(LoggedEventType.VERIFICATION_UNAVAILABLE, "Android silenced the microphone for %.1f s of the %s after %s; "
                                .format(silencedMs / 1000.0, window, after) + "the lock sound could not be fully checked")
                        ep.kind == EpisodeKind.ARRIVAL ->
                            log(LoggedEventType.ARRIVAL_NOT_VERIFIED, "No lock sound heard within $window after $after")
                        else -> {
                            log(LoggedEventType.LOCK_NOT_DETECTED, "No lock sound detected within $window after $after")
                            lastDepartureEvidenceMs = t
                        }
                    }
                    finish(reason, DoorEventState.UNKNOWN)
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
