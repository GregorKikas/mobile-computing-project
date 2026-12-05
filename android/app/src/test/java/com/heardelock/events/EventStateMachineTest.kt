package com.heardelock.events

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EventStateMachineTest {
    private val sm = EventStateMachine()
    private fun types(o: SmOutput) = o.events.map { it.type }
    private fun ticks(from: Long, to: Long): List<SmOutput> = (from..to step 500).map { sm.handle(SmInput.Tick(it)) }

    private fun armedAtHome() { sm.handle(SmInput.HomeWifiChanged(0, true)) }

    @Test fun departureDoorOpenStartsMicImmediately() {
        armedAtHome()
        val o = sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        assertNotNull(o.startMic)
        assertTrue(sm.micOn)
        assertEquals(EpisodeKind.DEPARTURE, sm.episode!!.kind)
        assertEquals(DoorEventState.POSSIBLE_DOOR_EVENT, sm.state)
    }

    @Test fun closeThenLockWithinTenSecondsLogsLockSoundAndStopsMic() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(1_800, "barometer"))
        val c = sm.handle(SmInput.SoundDetected(5_000, "door_close", 0.9f))
        assertEquals(listOf(LoggedEventType.DOOR_CLOSED), types(c))
        assertEquals(DoorEventState.WAITING_FOR_LOCK_SOUND, sm.state)
        val l = sm.handle(SmInput.SoundDetected(8_000, "lock", 0.95f, mapOf("lock" to 0.95f)))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(l))
        assertNotNull(l.stopMic)
        assertFalse(sm.micOn)
        assertEquals(DoorEventState.EVENT_COMPLETE, sm.state)
        assertEquals(0.95f, l.events[0].confidence)
    }

    @Test fun closeWithoutLockRaisesNoLockAlertAfterTenSeconds() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.SoundDetected(4_000, "door_close", 0.9f))
        val before = ticks(4_500, 13_500).flatMap { it.events }
        assertTrue(before.isEmpty())
        val o = sm.handle(SmInput.Tick(14_000))
        assertEquals(listOf(LoggedEventType.DOOR_CLOSED_NO_LOCK_SOUND), types(o))
        assertTrue(o.events[0].type.alert)
        assertNotNull(o.stopMic)
        assertFalse(sm.micOn)
    }

    @Test fun lockAfterWindowDoesNotCountBecauseMicAlreadyStopped() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.SoundDetected(4_000, "door_close", 0.9f))
        sm.handle(SmInput.Tick(14_000))
        val late = sm.handle(SmInput.SoundDetected(15_000, "lock", 0.9f))
        assertTrue(late.events.isEmpty())
    }

    @Test fun lowConfidenceSoundsAreIgnored() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        val o = sm.handle(SmInput.SoundDetected(3_000, "lock", 0.4f))
        assertTrue(o.events.isEmpty()); assertTrue(sm.micOn)
    }

    @Test fun threeMinuteTimeoutStopsMic() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(1_500, "barometer"))
        val outs = ticks(2_000, 181_000)
        val stop = outs.indexOfFirst { it.stopMic != null }
        assertTrue(stop >= 0)
        assertEquals("3-minute listening timeout", outs[stop].stopMic)
        assertEquals(listOf(LoggedEventType.DEPARTURE_NOT_VERIFIED), types(outs[stop]))
        assertFalse(sm.micOn)
    }

    @Test fun cancelledSensorTriggerShortensListeningWindow() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.DoorTriggerCancelled(4_000, "barometer"))
        val outs = ticks(4_500, 20_000)
        val stopAt = outs.indexOfFirst { it.stopMic != null }
        assertTrue(stopAt >= 0)
        assertEquals(listOf(LoggedEventType.TRIGGER_NO_DOOR_SOUND), types(outs[stopAt]))
    }

    @Test fun leavingHomeWifiWithoutEvidenceIsDepartureNotVerified() {
        armedAtHome()
        val o = sm.handle(SmInput.HomeWifiChanged(60_000, false))
        assertEquals(listOf(LoggedEventType.DEPARTURE_NOT_VERIFIED), types(o))
        assertNull(o.startMic)
    }

    @Test fun leavingHomeWifiAfterLockSoundIsNotFlagged() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.SoundDetected(4_000, "door_close", 0.9f))
        sm.handle(SmInput.SoundDetected(6_000, "lock", 0.9f))
        val o = sm.handle(SmInput.HomeWifiChanged(90_000, false))
        assertTrue(o.events.isEmpty())
    }

    @Test fun wifiReconnectionStartsArrivalAndUnlockIsDetected() {
        armedAtHome()
        sm.handle(SmInput.HomeWifiChanged(10_000, false))
        val o = sm.handle(SmInput.HomeWifiChanged(10_000 + 30 * 60_000, true))
        assertNotNull(o.startMic)
        assertEquals(EpisodeKind.ARRIVAL, sm.episode!!.kind)
        val u = sm.handle(SmInput.SoundDetected(10_000 + 30 * 60_000 + 20_000, "unlock", 0.9f))
        assertEquals(listOf(LoggedEventType.UNLOCK_SOUND_DETECTED, LoggedEventType.ARRIVAL_DETECTED), types(u))
    }

    @Test fun arrivalWithoutUnlockSoundIsNotVerifiedNeverInvented() {
        armedAtHome()
        sm.handle(SmInput.HomeWifiChanged(10_000, false))
        val start = 10_000L + 5 * 60_000
        sm.handle(SmInput.HomeWifiChanged(start, true))
        val outs = ticks(start + 500, start + 181_000)
        val all = outs.flatMap { it.events }.map { it.type }
        assertEquals(listOf(LoggedEventType.ARRIVAL_NOT_VERIFIED), all)
        assertFalse(all.contains(LoggedEventType.UNLOCK_SOUND_DETECTED))
        assertFalse(sm.micOn)
    }

    @Test fun briefWifiBlipDoesNotTriggerArrival() {
        armedAtHome()
        sm.handle(SmInput.HomeWifiChanged(10_000, false))
        val o = sm.handle(SmInput.HomeWifiChanged(20_000, true))
        assertNull(o.startMic)
    }

    @Test fun doorOpeningWhileAwayFromHomeWifiIsTreatedAsArrival() {
        sm.handle(SmInput.HomeWifiChanged(0, true))
        sm.handle(SmInput.HomeWifiChanged(1_000, false))
        sm.handle(SmInput.DoorOpeningOnset(30_000, "barometer"))
        assertEquals(EpisodeKind.ARRIVAL, sm.episode!!.kind)
    }

    @Test fun wifiDoesNotSuppressClearDoorEvent() {
        // Unknown Wi-Fi state: the door trigger still starts the microphone.
        sm.handle(SmInput.HomeWifiChanged(0, null))
        val o = sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        assertNotNull(o.startMic)
    }

    @Test fun manualArrivalStartsMicAndSensorCloseStartsLockWindow() {
        sm.handle(SmInput.HomeWifiChanged(0, true))
        val o = sm.handle(SmInput.ManualArrival(1_000))
        assertNotNull(o.startMic)
        val c = sm.handle(SmInput.DoorClosedBySensor(5_000, "barometer"))
        assertEquals(listOf(LoggedEventType.DOOR_CLOSED), types(c))
        assertEquals(DoorEventState.WAITING_FOR_LOCK_SOUND, sm.state)
        val t = sm.handle(SmInput.Tick(15_000))
        // arrival: missing auto-lock is logged but not an alert-type departure
        assertEquals(EpisodeKind.ARRIVAL, t.events.single().kind)
    }

    @Test fun microphoneFailureEndsEpisodeHonestly() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        val o = sm.handle(SmInput.MicrophoneFailed(1_100, "denied"))
        assertEquals(DoorEventState.UNKNOWN, sm.state)
        assertFalse(sm.micOn)
        assertEquals(LoggedEventType.DEPARTURE_NOT_VERIFIED, o.events.single().type)
    }

    @Test fun armedBecomesBaselineAndCompletedReturnsToBaseline() {
        sm.handle(SmInput.Tick(0))
        assertEquals(DoorEventState.ARMED, sm.state)
        sm.handle(SmInput.Tick(3_000))
        assertEquals(DoorEventState.BASELINE, sm.state)
        sm.handle(SmInput.DoorOpeningOnset(4_000, "barometer"))
        sm.handle(SmInput.SoundDetected(6_000, "lock", 0.9f))
        assertEquals(DoorEventState.EVENT_COMPLETE, sm.state)
        sm.handle(SmInput.Tick(8_000)); assertEquals(DoorEventState.EVENT_COMPLETE, sm.state)
        sm.handle(SmInput.Tick(11_500)); assertEquals(DoorEventState.BASELINE, sm.state)
    }
}
