package com.heardelock

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.heardelock.experiment.ExperimentAssets
import com.heardelock.experiment.ExperimentBenchmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On-device FP32 vs INT8 benchmark of the EXPERIMENT models packaged in the app (assets/experiments, written by
 * ml/src/export/export_experiment.py): identical held-out test windows, 20 warm-up runs, 300 timed runs per model,
 * preprocessing (log-mel) and inference measured separately. Also checks that on-device p(lock) matches Python.
 * Skipped when the build has no experiment assets. The result is saved like the in-app benchmark
 * (files/experiments/device_benchmark.json and Android/data/com.heardelock/files/exports/device_benchmark_<time>.json).
 */
@RunWith(AndroidJUnit4::class)
class ExperimentBenchmarkTest {
    @Test fun fp32VersusInt8OnThisPhone() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue("no experiment assets in this build", ExperimentAssets.present(ctx))
        val b = ExperimentBenchmark.run(ctx)
        assertNotNull(b)
        assertEquals(setOf("fp32", "int8"), b!!.models.keys)
        for ((v, m) in b.models) {
            assertTrue("$v: on-device p(lock) differs from Python by ${m.maxAbsDiffVsPython}", (m.maxAbsDiffVsPython ?: 1.0) < 0.02)
            assertTrue(m.inference.runs == ExperimentBenchmark.RUNS && m.inference.medianMs > 0)
        }
        assertTrue(b.models.getValue("int8").sizeBytes < b.models.getValue("fp32").sizeBytes)
        val f = ExperimentBenchmark.save(ctx, b)
        println("HearDeLock experiment benchmark (${f.name}): ${b.toJson()}")
    }
}
