package com.heardelock.experiment

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Parsing of the pipeline's evaluation JSON and the on-device benchmark result (no fabricated values). */
class ExperimentDataTest {
    private fun win(acc: Double, tp: Int) = """{"accuracy": $acc, "precision": 1.0, "recall": ${tp / 3.0}, "f1": 0.8, "macro_f1": 0.9,
        "confusion_matrix": [[$tp, ${3 - tp}], [0, 40]], "false_positives": 0, "false_negatives": ${3 - tp}, "n_lock": 3, "n_not_lock": 40,
        "by_subtype": {"": {"windows": 3, "false_positives": 0}, "keypad": {"windows": 4, "false_positives": 0}}}"""
    private val session = """{"detected": 3, "positive_recordings": 3, "missed": 0, "false_early_events": 0, "negative_recordings_with_false_event": 0,
        "negative_recordings": 7, "negative_audio_s": 21.0, "false_alarms_per_hour": 0.0, "false_alarms_per_hour_note": "only 0.3 min", "delay_s": {"median": 0.4, "max": 0.5, "min": 0.3}}"""
    private val json = """{"run": "bin1", "selected_model": "cnn", "split_type": "test = occasion occ2",
        "cv": {"linear": {"params": 258, "cv_macro_f1": 0.71}, "cnn": {"params": 98130, "cv_macro_f1": 1.0}},
        "decision": {"threshold": 0.7, "consecutive": 1}, "dataset": {"excluded": {"a": "x", "b": "y"}},
        "fp32": {"window": ${win(1.0, 3)}, "session": $session, "test_recordings": {"lock": 3, "not_lock": 7}},
        "int8": {"window": ${win(0.98, 2)}, "session": $session},
        "optimization": {"size_reduction_percent": 72.3,
          "fp32": {"size_bytes": 393920, "host_latency": {"model_only": {"median_ms": 0.31, "p95_ms": 0.4}, "preprocessing_plus_model": {"median_ms": 0.94, "p95_ms": 1.3}}},
          "int8": {"size_bytes": 108944, "host_latency": {"model_only": {"median_ms": 0.19, "p95_ms": 0.23}, "preprocessing_plus_model": {"median_ms": 0.83, "p95_ms": 1.0}}}},
        "device_latency": null}"""

    @Test fun parsesTheExportedEvaluation() {
        val r = ExperimentResults.parse(json)
        assertEquals("cnn", r.selectedModel); assertEquals(0.7f, r.threshold, 1e-6f); assertEquals(1, r.consecutive); assertEquals(2, r.excluded)
        assertEquals(listOf(listOf(2, 1), listOf(0, 40)), r.window.getValue("int8").cm)
        assertEquals(0 to 4, r.window.getValue("fp32").bySubtype["keypad"]?.let { it.second to it.first })
        assertEquals(108944L, r.sizeBytes["int8"]); assertEquals(72.3, r.sizeReductionPercent!!, 1e-9)
        assertEquals(0.19, r.host.getValue("int8").modelMedianMs!!, 1e-9)
        assertEquals("only 0.3 min", r.session.getValue("fp32").falseAlarmNote)
        assertEquals("lock 3 · not_lock 7", r.testRecordings)
    }

    @Test fun parsesTheRealExportWhenPresent() {
        val f = File("experiment-assets/experiments/evaluation.json")
        if (!f.exists()) return                                    // only in local builds with exported experiment assets
        val r = ExperimentResults.parse(f.readText())
        assertTrue(r.sizeBytes.getValue("int8") < r.sizeBytes.getValue("fp32"))
    }

    @Test fun binaryMetricsAndBenchmarkRoundTrip() {
        val cm = BinaryMetrics.confusion(listOf("lock", "lock", "not_lock", "not_lock"), listOf(0.9f, 0.2f, 0.8f, 0.1f), 0.7f)
        assertEquals(listOf(listOf(1, 1), listOf(1, 1)), cm)
        assertEquals(0.5, BinaryMetrics.precision(cm)!!, 1e-9); assertEquals(0.5, BinaryMetrics.accuracy(cm), 1e-9)
        assertNull(BinaryMetrics.precision(listOf(listOf(0, 1), listOf(0, 5))))
        val l = LatencyStats.of((1..100).map { it.toDouble() })
        assertEquals(51.0, l.medianMs, 1e-9); assertEquals(95.0, l.p95Ms, 1e-9)
        val b = DeviceBenchmark("t", "Google Pixel 7a", 2, 20, mapOf("int8" to ModelBenchmark("int8", 100, l, l, l, 1.0, 1.0, 1.0, 1.0, cm, 0.004, 43)))
        assertEquals(b, DeviceBenchmark.parse(b.toJson().toString()))
    }

    @Test fun parsesTestWindows() {
        val bb = ByteBuffer.allocate(2 * 2 * 3).order(ByteOrder.LITTLE_ENDIAN); shortArrayOf(1, 2, 3, -1, -2, -3).forEach { bb.putShort(it) }
        val tw = TestWindows.parse("""{"count": 2, "samples_per_window": 3, "labels": ["lock", "not_lock"], "subtype": ["", "keypad"],
            "python_p_lock_fp32": [0.9, 0.1], "python_p_lock_int8": [0.89, 0.11]}""", bb.array())
        assertEquals(listOf(1.toShort(), 2, 3), tw.windows[0].toList()); assertEquals(-3, tw.windows[1][2].toInt())
        assertEquals(listOf(0.89, 0.11), tw.pythonP["int8"])
    }
}
