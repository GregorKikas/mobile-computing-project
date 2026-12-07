package com.heardelock.events

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Binary lock / not_lock event logic (2026-12-06). SoundDetected("lock") = a confirmed lock event from LockEventDetector. */
class EventStateMachineTest {
    private val sm = EventStateMachine()
    private fun types(o: SmOutput) = o.events.map { it.type }
    private fun ticks(m: EventStateMachine, from: Long, to: Long): List<SmOutput> = (from..to step 500).map { m.handle(SmInput.Tick(it)) }
    private fun ticks(from: Long, to: Long) = ticks(sm, from, to)

    private fun armedAtHome() { sm.handle(SmInput.HomeWifiChanged(0, true)) }

    @Test fun departureDoorOpenStartsMicImmediately() {
        armedAtHome()
        val o = sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        assertNotNull(o.startMic)
        assertTrue(sm.micOn)
        assertEquals(EpisodeKind.DEPARTURE, sm.episode!!.kind)
        assertEquals(DoorEventState.POSSIBLE_DOOR_EVENT, sm.state)
    }

    @Test fun lockEventWithoutAnyDoorCloseLogsLockSoundAndStopsMic() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(4_500, "magnetometer", "OUT"))
        val l = sm.handle(SmInput.SoundDetected(8_000, "lock", 0.95f, mapOf("lock" to 0.95f, "not_lock" to 0.05f), "confirmed by 1 window(s)"))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(l))
        assertNotNull(l.stopMic); assertEquals("Lock sound detected", l.stopMic)
        assertFalse(sm.micOn)
        assertEquals(DoorEventState.EVENT_COMPLETE, sm.state)
        assertEquals(0.95f, l.events[0].confidence)
        assertTrue(l.events[0].detail, l.events[0].detail.contains("7.0 s after the microphone started"))
    }

    @Test fun notLockAndLegacyLabelsNeverEndTheEpisode() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(4_000, "magnetometer", "OUT"))
        for ((t, lab) in listOf(5_000L to "not_lock", 6_000L to "door_close", 7_000L to "door_open", 8_000L to "other", 9_000L to "unlock"))
            assertTrue(lab, sm.handle(SmInput.SoundDetected(t, lab, 0.99f)).events.isEmpty())
        assertTrue(sm.micOn)
    }

    @Test fun doorCloseSignalDoesNotStopTheMicrophoneEarly() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(1_800, "barometer"))
        val c = sm.handle(SmInput.DoorClosedBySensor(5_000, "barometer"))
        assertEquals(listOf(LoggedEventType.DOOR_CLOSED), types(c))
        assertEquals(DoorEventState.WAITING_FOR_LOCK_SOUND, sm.state)
        val quiet = ticks(5_500, 120_000)
        assertTrue("no early stop / alert before the 3-minute timeout", quiet.all { it.events.isEmpty() && it.stopMic == null })
        assertTrue(sm.micOn)
        val l = sm.handle(SmInput.SoundDetected(121_000, "lock", 0.9f))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(l))
        assertTrue(l.events[0].detail.contains("after the door-close signal"))
    }

    @Test fun everyConfirmedLockEventIsAcceptedTheModelMetadataAloneDefinesTheRule() {
        // LockEventDetector already applied the metadata rule (e.g. E0: p(lock) >= 0.50 in 1 window); no second gate.
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        val o = sm.handle(SmInput.SoundDetected(3_000, "lock", 0.51f))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(o))
        assertNotNull(o.stopMic); assertFalse(sm.micOn)
    }

    @Test fun threeMinuteTimeoutWithoutLockIsLockNotDetected() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(1_500, "magnetometer", "OUT"))
        val outs = ticks(2_000, 181_500)
        val stop = outs.indexOfFirst { it.stopMic != null }
        assertTrue(stop >= 0)
        assertEquals("3-minute listening timeout", outs[stop].stopMic)
        assertEquals(listOf(LoggedEventType.LOCK_NOT_DETECTED), types(outs[stop]))
        assertTrue(LoggedEventType.LOCK_NOT_DETECTED.alert)
        assertTrue(outs[stop].events[0].detail.contains("No lock sound detected within 180 s after the outward crossing"))
        assertFalse(sm.micOn)
        assertTrue("no stop before the timeout", outs.take(stop).all { it.stopMic == null })
    }

    @Test fun withoutAModelTheResultIsVerificationUnavailableNeverANegativeClaim() {
        val m = EventStateMachine(EventStateMachine.Config(modelAvailable = false))
        m.handle(SmInput.HomeWifiChanged(0, true))
        m.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        m.handle(SmInput.DoorOpeningConfirmed(1_500, "magnetometer", "OUT"))
        val all = ticks(m, 2_000, 181_500).flatMap { it.events }
        assertEquals(listOf(LoggedEventType.VERIFICATION_UNAVAILABLE), all.map { it.type })
        assertTrue(all[0].detail.contains("MODEL NOT AVAILABLE"))
        assertFalse(LoggedEventType.VERIFICATION_UNAVAILABLE.alert)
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

    @Test fun lateCrossingConfirmationRestoresTheFullObservationPeriod() {
        // dip detector: onset then "not a crossing"; level-change detector confirms OUT ~3 s later (combined trigger)
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorTriggerCancelled(3_500, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(4_500, "magnetometer", "OUT"))
        val outs = ticks(5_000, 60_000)
        assertTrue(outs.all { it.stopMic == null }); assertTrue(sm.micOn)
        assertEquals(1_000L + 180_000, sm.episode!!.endByMs)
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
        sm.handle(SmInput.SoundDetected(6_000, "lock", 0.9f))
        val o = sm.handle(SmInput.HomeWifiChanged(90_000, false))
        assertTrue(o.events.isEmpty())
    }

    @Test fun wifiReconnectionStartsArrivalWhichEndsOnTheLockSound() {
        armedAtHome()
        sm.handle(SmInput.HomeWifiChanged(10_000, false))
        val start = 10_000L + 30 * 60_000
        val o = sm.handle(SmInput.HomeWifiChanged(start, true))
        assertNotNull(o.startMic)
        assertEquals(EpisodeKind.ARRIVAL, sm.episode!!.kind)
        assertTrue(sm.handle(SmInput.SoundDetected(start + 20_000, "not_lock", 0.9f)).events.isEmpty())   // unlock melody / keypad
        assertTrue(sm.micOn)
        val l = sm.handle(SmInput.SoundDetected(start + 33_000, "lock", 0.9f))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(l))
        assertFalse(sm.micOn)
    }

    @Test fun arrivalWithoutLockSoundIsNotVerifiedNeverInvented() {
        armedAtHome()
        sm.handle(SmInput.HomeWifiChanged(10_000, false))
        val start = 10_000L + 5 * 60_000
        sm.handle(SmInput.HomeWifiChanged(start, true))
        val all = ticks(start + 500, start + 181_000).flatMap { it.events }.map { it.type }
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
        sm.handle(SmInput.HomeWifiChanged(0, null))
        val o = sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        assertNotNull(o.startMic)
    }

    @Test fun manualArrivalStartsMicAndSensorCloseDoesNotEndIt() {
        sm.handle(SmInput.HomeWifiChanged(0, true))
        val o = sm.handle(SmInput.ManualArrival(1_000))
        assertNotNull(o.startMic)
        val c = sm.handle(SmInput.DoorClosedBySensor(5_000, "barometer"))
        assertEquals(listOf(LoggedEventType.DOOR_CLOSED), types(c))
        assertEquals(DoorEventState.WAITING_FOR_LOCK_SOUND, sm.state)
        assertTrue(sm.handle(SmInput.Tick(15_000)).events.isEmpty())
        val end = ticks(15_500, 181_500).flatMap { it.events }
        assertEquals(listOf(LoggedEventType.ARRIVAL_NOT_VERIFIED), end.map { it.type })
        assertEquals(EpisodeKind.ARRIVAL, end.single().kind)
    }

    // ---- door-frame crossings: both directions start the microphone and listen for the LOCK sound ----

    @Test fun inwardCrossingAloneStartsMicAndLogsLockSound() {
        // No Wi-Fi reconnection, no manual button: the inward crossing itself starts the microphone.
        for (wifi in listOf(null, true, false)) {
            val m = EventStateMachine()
            fun h(i: SmInput) = m.handle(i)
            if (wifi != null) h(SmInput.HomeWifiChanged(0, wifi))
            val onset = h(SmInput.DoorOpeningOnset(10_000, "magnetometer"))
            assertNotNull("wifi=$wifi", onset.startMic); assertTrue(m.micOn)
            h(SmInput.DoorOpeningConfirmed(13_000, "magnetometer", "IN"))
            assertEquals(EpisodeKind.ARRIVAL, m.episode!!.kind); assertTrue("mic stays on after the IN decision", m.micOn)
            val lock = h(SmInput.SoundDetected(16_500, "lock", 0.9f))
            assertEquals(LoggedEventType.LOCK_SOUND_DETECTED, lock.events.single().type)
            assertEquals(EpisodeKind.ARRIVAL, lock.events.single().kind)
            assertNotNull(lock.stopMic); assertFalse(m.micOn)
        }
    }

    @Test fun outwardCrossingStartsMicAndLogsLockSound() {
        sm.handle(SmInput.HomeWifiChanged(0, true))
        val onset = sm.handle(SmInput.DoorOpeningOnset(10_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(13_000, "magnetometer", "OUT"))
        val lock = sm.handle(SmInput.SoundDetected(16_500, "lock", 0.9f))
        assertNotNull(onset.startMic)
        assertEquals(LoggedEventType.LOCK_SOUND_DETECTED, lock.events.single().type)
        assertEquals(EpisodeKind.DEPARTURE, lock.events.single().kind)
        assertFalse(sm.micOn)
    }

    @Test fun inwardCrossingWithoutLockSoundIsReportedNotUnlockBased() {
        val m = EventStateMachine()
        m.handle(SmInput.DoorOpeningOnset(10_000, "magnetometer"))
        m.handle(SmInput.DoorOpeningConfirmed(13_000, "magnetometer", "IN"))
        val outs = ticks(m, 13_500, 200_000)
        val ev = outs.flatMap { it.events }.single()
        assertEquals(LoggedEventType.ARRIVAL_NOT_VERIFIED, ev.type)
        assertTrue(ev.detail, ev.detail.contains("No lock sound heard within 180 s after the inward crossing"))
        assertFalse(ev.detail.contains("unlock"))
    }

    @Test fun uncertainDirectionIsNeverClassifiedAsArrival() {
        sm.handle(SmInput.HomeWifiChanged(0, true)); sm.handle(SmInput.HomeWifiChanged(1_000, false))
        sm.handle(SmInput.DoorOpeningOnset(10_000, "magnetometer"))
        assertEquals(EpisodeKind.ARRIVAL, sm.episode!!.kind)
        val c = sm.handle(SmInput.DoorOpeningConfirmed(13_000, "magnetometer", "UNCERTAIN"))
        assertEquals(EpisodeKind.DEPARTURE, sm.episode!!.kind)
        assertEquals("UNCERTAIN", sm.episode!!.direction)
        assertTrue(c.events.single().detail.contains("uncertain"))
        assertTrue(sm.micOn)
        val lock = sm.handle(SmInput.SoundDetected(16_000, "lock", 0.9f))
        assertEquals(LoggedEventType.LOCK_SOUND_DETECTED, lock.events.single().type)
    }

    @Test fun detectorWithoutDirectionKeepsOnsetGuess() {
        sm.handle(SmInput.HomeWifiChanged(0, true)); sm.handle(SmInput.HomeWifiChanged(1_000, false))
        sm.handle(SmInput.DoorOpeningOnset(10_000, "barometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(11_000, "barometer", null))
        assertEquals(EpisodeKind.ARRIVAL, sm.episode!!.kind)
        assertNull(sm.episode!!.direction)
    }

    @Test fun microphoneFailureIsVerificationUnavailable() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "barometer"))
        val o = sm.handle(SmInput.MicrophoneFailed(1_100, "denied"))
        assertEquals(DoorEventState.UNKNOWN, sm.state)
        assertFalse(sm.micOn)
        assertEquals(LoggedEventType.VERIFICATION_UNAVAILABLE, o.events.single().type)
        assertTrue(o.events.single().detail.contains("Microphone unavailable"))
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

    // ---- Android microphone silencing during an observation period (2026-12-06) ----

    private fun departureEpisode() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(4_000, "magnetometer", "OUT"))
    }

    @Test fun silencedDepartureWithoutLockIsVerificationUnavailableNotNotDetected() {
        departureEpisode()
        val s = sm.handle(SmInput.MicrophoneSilenced(10_000, true))
        assertTrue("silencing alone neither stops the microphone nor logs a result", s.events.isEmpty() && s.stopMic == null)
        assertTrue(sm.micOn)
        sm.handle(SmInput.MicrophoneSilenced(18_500, false))
        val all = ticks(19_000, 182_000).flatMap { it.events }.map { it.type }
        assertEquals(listOf(LoggedEventType.VERIFICATION_UNAVAILABLE), all)
        assertFalse(LoggedEventType.LOCK_NOT_DETECTED in all)
        assertFalse(sm.micOn)
    }

    @Test fun silencingStillOngoingAtTimeoutIsCountedAndReported() {
        departureEpisode()
        sm.handle(SmInput.MicrophoneSilenced(100_000, true))
        val ev = ticks(100_500, 182_000).flatMap { it.events }
        assertEquals(listOf(LoggedEventType.VERIFICATION_UNAVAILABLE), ev.map { it.type })
        assertTrue(ev[0].detail, ev[0].detail.contains("Android silenced the microphone for 81.0 s"))
    }

    @Test fun lockHeardInRealAudioAfterUnsilencingStillCounts() {
        departureEpisode()
        sm.handle(SmInput.MicrophoneSilenced(6_000, true))
        sm.handle(SmInput.MicrophoneSilenced(9_000, false))
        val l = sm.handle(SmInput.SoundDetected(12_000, "lock", 0.9f))
        assertEquals(listOf(LoggedEventType.LOCK_SOUND_DETECTED), types(l))
        assertNotNull(l.stopMic)
    }

    @Test fun silencedArrivalIsVerificationUnavailableNotArrivalNoLock() {
        armedAtHome()
        sm.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer"))
        sm.handle(SmInput.DoorOpeningConfirmed(4_000, "magnetometer", "IN"))
        sm.handle(SmInput.MicrophoneSilenced(5_000, true)); sm.handle(SmInput.MicrophoneSilenced(5_400, false))
        val types = ticks(5_500, 182_000).flatMap { it.events }.map { it.type }
        assertEquals(listOf(LoggedEventType.VERIFICATION_UNAVAILABLE), types)
    }

    @Test fun silencingOutsideAnEpisodeIsIgnoredAndNotCarriedIntoTheNextOne() {
        armedAtHome()
        assertTrue(sm.handle(SmInput.MicrophoneSilenced(500, true)).events.isEmpty())
        sm.handle(SmInput.MicrophoneSilenced(700, false))
        departureEpisode()
        val types = ticks(4_500, 182_000).flatMap { it.events }.map { it.type }
        assertEquals(listOf(LoggedEventType.LOCK_NOT_DETECTED), types)
    }

    @Test fun silencingDoesNotChangeTheModelNotAvailableResult() {
        val m = EventStateMachine(EventStateMachine.Config(modelAvailable = false))
        m.handle(SmInput.HomeWifiChanged(0, true))
        m.handle(SmInput.DoorOpeningOnset(1_000, "magnetometer")); m.handle(SmInput.DoorOpeningConfirmed(4_000, "magnetometer", "OUT"))
        m.handle(SmInput.MicrophoneSilenced(5_000, true))
        val ev = ticks(m, 5_500, 182_000).flatMap { it.events }
        assertEquals(listOf(LoggedEventType.VERIFICATION_UNAVAILABLE), ev.map { it.type })
        assertTrue(ev[0].detail.startsWith("MODEL NOT AVAILABLE"))
    }
}
