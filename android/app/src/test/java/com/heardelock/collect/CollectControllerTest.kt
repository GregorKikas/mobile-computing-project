package com.heardelock.collect

import com.heardelock.audio.AudioCapture
import com.heardelock.audio.AudioConfig
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.yield
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Collect recording flow run by CollectRecordingService (recorder and delay injected; no Android). */
class CollectControllerTest {
    private val sr = AudioConfig.SAMPLE_RATE
    private val noise = ShortArray(5 * sr) { ((it % 37) - 18).toShort().let { v -> if (v.toInt() == 0) 1 else v } }

    /** Delivers 0.1 s chunks until Stop; reports Android silencing for [silenced] chunk indices. */
    private class FakeRecorder(val source: ShortArray, val silenced: Set<Int> = emptySet()) {
        var calls = 0
        val fn: CollectRecorderFn = { shouldStop, progress, onSilence ->
            calls++
            var n = 0; var chunk = 0; val frames = ArrayList<Pair<Long, Long>>()
            val out = source.copyOf()
            while (!shouldStop() && n < source.size) {
                val sil = chunk in silenced
                if (sil) { for (i in n until n + 1600) out[i] = 0; frames += n.toLong() to (n + 1600).toLong() }
                onSilence(sil)
                n += 1600; chunk++; progress(n); yield()
            }
            AudioCapture(out.copyOf(n), frames, "UNPROCESSED")
        }
    }

    private fun stopAfter(c: CollectController, samples: Int) = runBlocking {
        val job = launch(start = CoroutineStart.UNDISPATCHED) { c.run() }
        while ((c.state.value as? CollectState.Recording)?.samples?.let { it < samples } != false) yield()
        c.requestStop()
        job.join()
    }

    @Test fun requestThenRunRecordsUntilStopAndReturnsAContinuousCapture() {
        val rec = FakeRecorder(noise)
        val c = CollectController(rec.fn, delayFn = {})
        assertEquals(null, c.request(CollectRequest(AudioConfig.LOCK, 3)))
        assertEquals(CollectState.Countdown(AudioConfig.LOCK, 3), c.state.value)
        assertTrue(c.active); assertEquals(AudioConfig.LOCK, c.currentLabel)
        assertNotNull("a second request is refused while one is pending", c.request(CollectRequest(AudioConfig.NOT_LOCK, 0)))
        stopAfter(c, 2 * sr)
        val f = c.state.value as CollectState.Finished
        assertEquals(2 * sr, f.samples.size)
        assertTrue(f.integrity.summary(), f.integrity.ok)
        assertFalse(c.active)
        c.consume(); assertEquals(CollectState.Idle, c.state.value)
        assertEquals(1, rec.calls)
    }

    @Test fun silencedCaptureFinishesButIsMarkedNotSaveable() {
        val c = CollectController(FakeRecorder(noise, silenced = (10 until 20).toSet()).fn, delayFn = {})
        c.request(CollectRequest(AudioConfig.NOT_LOCK, 0))
        stopAfter(c, 3 * sr)
        val f = c.state.value as CollectState.Finished
        assertFalse(f.integrity.ok)
        assertTrue(f.integrity.androidSilenced)
        assertEquals(1.0, f.integrity.silencedTotalS, 1e-9)
    }

    @Test fun stopDuringTheCountdownCancelsWithoutRecording() = runBlocking {
        val rec = FakeRecorder(noise)
        lateinit var c: CollectController
        c = CollectController(rec.fn, delayFn = { c.requestStop(); yield() })
        c.request(CollectRequest(AudioConfig.LOCK, 3))
        val job = launch { c.run() }
        job.join()
        assertEquals(CollectState.Idle, c.state.value)
        assertEquals("the microphone was never opened", 0, rec.calls)
        assertFalse(c.active)
        assertEquals("a new recording can be requested", null, c.request(CollectRequest(AudioConfig.LOCK, 0)))
    }

    @Test fun recordingsShorterThanOneSecondAreDiscarded() {
        val c = CollectController(FakeRecorder(noise).fn, delayFn = {})
        c.request(CollectRequest(AudioConfig.LOCK, 0))
        stopAfter(c, 1600)
        assertTrue(c.state.value is CollectState.Failed)
    }

    @Test fun serviceRefusalIsReportedAndNothingRecorded() = runBlocking {
        val rec = FakeRecorder(noise)
        val c = CollectController(rec.fn, delayFn = {})
        c.request(CollectRequest(AudioConfig.LOCK, 1))
        c.fail("Android refused the recording service")
        c.run()                                                   // no pending request: returns immediately
        assertEquals(0, rec.calls)
        assertTrue(c.state.value is CollectState.Failed)
        c.consume(); assertEquals(CollectState.Idle, c.state.value)
    }

    @Test fun recorderErrorsBecomeAFailedState() = runBlocking {
        val c = CollectController({ _, _, _ -> throw IllegalStateException("Microphone read error -3") }, delayFn = {})
        c.request(CollectRequest(AudioConfig.NOT_LOCK, 0))
        c.run()
        assertEquals(CollectState.Failed("Recording failed: Microphone read error -3"), c.state.value)
    }

    @Test fun unknownLabelsAreRefused() {
        val c = CollectController(FakeRecorder(noise).fn, delayFn = {})
        assertNotNull(c.request(CollectRequest("door_close", 0)))
        assertFalse(c.active)
    }
}
