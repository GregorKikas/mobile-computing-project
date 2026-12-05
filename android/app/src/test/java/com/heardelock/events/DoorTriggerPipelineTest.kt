package com.heardelock.events

import com.heardelock.sensors.DoorSensorEventType
import com.heardelock.sensors.MagneticFrameDetector
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

/**
 * End to end through the code MonitoringEngine uses: magnetometer samples → MagneticFrameDetector →
 * DoorTriggerMapper → EventStateMachine. Synthetic |B| traces (not real data): a 15 µT V-shaped dip at 10.0–10.8 s
 * followed by a level step whose sign encodes the crossing direction. No Wi-Fi input is given at all.
 */
class DoorTriggerPipelineTest {
    private data class Run(
        val sm: EventStateMachine,
        val micStartMs: Long?,
        val confirmMs: Long?,
        val direction: String?,
        val kindAtConfirm: EpisodeKind?,
        val outputs: List<SmOutput>,
    )

    private fun run(stepUt: Double, params: MagneticFrameDetector.Params = MagneticFrameDetector.Params()): Run {
        val rnd = Random(7)
        val det = MagneticFrameDetector(params)
        val sm = EventStateMachine()
        val outs = ArrayList<SmOutput>()
        var micStart: Long? = null; var confirm: Long? = null; var dir: String? = null; var kind: EpisodeKind? = null
        var t = 0.0
        while (t < 20.0) {
            var m = 36.0 + rnd.nextDouble(-0.3, 0.3)
            if (t in 10.0..10.8) m -= 15 * (1 - abs(t - 10.4) / 0.4)
            if (t > 10.8) m += stepUt
            for (e in det.onSample((t * 1e9).toLong(), floatArrayOf(m.toFloat(), 0f, 0f))) {
                val input = DoorTriggerMapper.toInput(e) ?: continue
                val o = sm.handle(input); outs += o
                if (o.startMic != null) micStart = input.tMs
                if (e.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED) { confirm = input.tMs; dir = e.direction; kind = sm.episode?.kind }
            }
            t += 0.05
        }
        return Run(sm, micStart, confirm, dir, kind, outs)
    }

    private fun assertMicStartsAtOnsetAndListensForLock(r: Run, expectDir: String, expectKind: EpisodeKind) {
        assertNotNull("microphone must start on the onset", r.micStartMs)
        assertEquals(10.2, r.micStartMs!! / 1000.0, 0.3)
        assertTrue("mic starts before the direction is known", r.micStartMs < r.confirmMs!!)
        assertEquals(expectDir, r.direction)
        assertEquals(expectKind, r.kindAtConfirm)
        assertTrue(r.sm.micOn)
        // the lock melody follows ~6 s after the crossing (feasibility sessions 2026-12-05)
        val lock = r.sm.handle(SmInput.SoundDetected(r.micStartMs + 6_500, "lock", 0.9f))
        assertEquals(LoggedEventType.LOCK_SOUND_DETECTED, lock.events.single().type)
        assertEquals(expectKind, lock.events.single().kind)
        assertNotNull(lock.stopMic); assertFalse(r.sm.micOn)
    }

    @Test fun outwardCrossingStartsMicAndListensForLock() =
        assertMicStartsAtOnsetAndListensForLock(run(+6.0), "OUT", EpisodeKind.DEPARTURE)

    @Test fun inwardCrossingStartsMicAndListensForLockWithoutWifiOrManualButton() =
        assertMicStartsAtOnsetAndListensForLock(run(-5.0), "IN", EpisodeKind.ARRIVAL)

    @Test fun stepInsideDeadBandIsUncertainAndHandledAsDeparture() {
        // default threshold +1.8 µT ± 1.0 µT: +1.5 µT is ambiguous
        val r = run(+1.5)
        assertEquals(MagneticFrameDetector.UNCERTAIN, r.direction)
        assertEquals(EpisodeKind.DEPARTURE, r.kindAtConfirm)
        assertNotNull(r.micStartMs); assertTrue(r.sm.micOn)
        assertEquals(MagneticFrameDetector.UNCERTAIN, r.sm.episode!!.direction)
    }

    @Test fun deadBandEdgesClassify() {
        val p = MagneticFrameDetector.Params(directionThresholdUt = 1.3, directionMarginUt = 1.0)
        assertEquals(MagneticFrameDetector.Direction.OUT, MagneticFrameDetector.classify(2.3, p))
        assertEquals(MagneticFrameDetector.Direction.IN, MagneticFrameDetector.classify(0.3, p))
        assertNull(MagneticFrameDetector.classify(1.3, p))
        assertNull(MagneticFrameDetector.classify(0.31, p))
        assertNull(MagneticFrameDetector.classify(2.29, p))
    }
}
