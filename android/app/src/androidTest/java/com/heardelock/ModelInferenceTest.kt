package com.heardelock

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.LogMelProcessor
import com.heardelock.audio.WavIO
import com.heardelock.ml.ModelStatus
import com.heardelock.ml.TfliteSoundClassifier
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import kotlin.math.abs

/**
 * Runs on a device/emulator. Uses a model that exists ONLY in the test APK's assets
 * (src/androidTest/assets) to check the real LiteRT int8 inference path against Python.
 */
@RunWith(AndroidJUnit4::class)
class ModelInferenceTest {
    private val testCtx = InstrumentationRegistry.getInstrumentation().context

    @Test fun int8InferenceMatchesPython() {
        val classifier = TfliteSoundClassifier.load(testCtx)
        assertTrue(classifier.status.text, classifier.status is ModelStatus.Loaded)
        val tmp = File.createTempFile("parity", ".wav")
        testCtx.assets.open("parity_input.wav").use { i -> tmp.outputStream().use { i.copyTo(it) } }
        val wav = WavIO.read(tmp)
        val x = FloatArray(wav.samples.size) { wav.samples[it] / 32768f }
        val pred = classifier.classify(LogMelProcessor().process(x, 0, AudioConfig.WINDOW_SAMPLES))!!
        val exp = JSONObject(testCtx.assets.open("expected_probs.json").bufferedReader().readText()).getJSONArray("probs")
        AudioConfig.CLASS_LABELS.forEachIndexed { i, l ->
            assertEquals("prob[$l]", exp.getDouble(i).toFloat(), pred.probabilities[l]!!, 0.01f)
        }
        val lat = classifier.benchmark(200)!!.sorted()
        println("HearDeLock on-device int8 latency: median=${lat[lat.size / 2]} ms p95=${lat[(lat.size * 0.95).toInt()]} ms")
    }

    @Test fun appWithoutModelReportsNotAvailable() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        val c = TfliteSoundClassifier.load(appCtx)
        // The shipped app only has a model once a real one is exported; either state is valid, but never a fake.
        assertTrue(c.status is ModelStatus.NotAvailable || c.status is ModelStatus.Loaded)
        if (c.status is ModelStatus.NotAvailable) assertEquals(null, c.classify(FloatArray(98 * 64)))
    }
}
