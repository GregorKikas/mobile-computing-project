package com.heardelock.audio

import com.heardelock.data.DatasetRepository
import com.heardelock.ml.TfliteSoundClassifier
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Binary classes (2026-12-06): the model answers "is the locking melody in this window?" -> lock / not_lock. */
class SoundClassesTest {
    private val py = File("../../ml/src/preprocessing/features.py").readText()
    private val labelsPy = File("../../ml/src/dataset/labels.py").readText()

    @Test fun classOrderIsBinary() {
        assertEquals(listOf("lock", "not_lock"), AudioConfig.CLASS_LABELS)
        assertTrue(AudioConfig.NEGATIVE_SUBTYPES.none { it in AudioConfig.CLASS_LABELS })   // subtypes are metadata only
        assertEquals(AudioConfig.CLASS_LABELS.toSet(), AudioConfig.COLLECTION_TARGETS.keys)
    }

    @Test fun classOrderWindowGridAndDurationsMatchThePythonPipeline() {
        val line = Regex("""(?m)^CLASS_LABELS\s*=\s*\[(.*)]""").find(py)!!.groupValues[1]
        assertEquals(AudioConfig.CLASS_LABELS, Regex("\"([a-z_]+)\"").findAll(line).map { it.groupValues[1] }.toList())
        assertTrue(Regex("""(?m)^STREAM_HOP_SAMPLES\s*=\s*SAMPLE_RATE\s*//\s*2""").containsMatchIn(py))
        assertEquals(AudioConfig.SAMPLE_RATE / 2, AudioConfig.STREAM_HOP_SAMPLES)
        assertTrue(Regex("""(?m)^MAX_RECORDING_SECONDS\s*=\s*${AudioConfig.MAX_RECORDING_SECONDS}\b""").containsMatchIn(py))
    }

    @Test fun originalLabelMappingMatchesThePythonPipeline() {
        val py = Regex(""""([a-z_]+)":\s*\("([a-z_]+)",\s*(None|"([a-z_]+)")\)""").findAll(labelsPy)
            .associate { m -> m.groupValues[1] to (m.groupValues[2] to m.groupValues[4].ifEmpty { null }) }
        assertEquals(AudioConfig.ORIGINAL_LABELS, py)
        assertEquals("lock", AudioConfig.binaryLabel("lock"))
        listOf("door_open", "door_close", "other", "unlock", "not_lock").forEach { assertEquals("not_lock", AudioConfig.binaryLabel(it)) }
        assertNull(AudioConfig.binaryLabel("mystery"))
        val subs = Regex("""NEGATIVE_SUBTYPES\s*=\s*\[(.*)]""").find(labelsPy)!!.groupValues[1]
        assertEquals(AudioConfig.NEGATIVE_SUBTYPES, Regex("\"([a-z_]+)\"").findAll(subs).map { it.groupValues[1] }.toList())
    }

    @Test fun modelsWithAnotherClassOrderAreRefused() {
        assertNull(TfliteSoundClassifier.classOrderProblem(AudioConfig.CLASS_LABELS))
        assertNotNull(TfliteSoundClassifier.classOrderProblem(listOf("lock", "unlock", "door_open", "door_close", "other")))
        assertNotNull(TfliteSoundClassifier.classOrderProblem(listOf("lock", "door_open", "door_close", "other")))
        assertNotNull(TfliteSoundClassifier.classOrderProblem(listOf("not_lock", "lock")))
    }

    @Test fun decisionRuleComesFromModelMetadata() {
        val d = TfliteSoundClassifier.decisionOf(JSONObject("""{"decision": {"threshold": 0.7, "consecutive": 2}}"""))
        assertEquals(0.7f, d.threshold, 1e-6f); assertEquals(2, d.consecutive); assertTrue(d.fromMetadata)
        val none = TfliteSoundClassifier.decisionOf(JSONObject("{}"))
        assertEquals(LockEventDetector.DEFAULT_THRESHOLD, none.threshold); assertEquals(false, none.fromMetadata)
    }

    @Test fun unknownLabelsAreCountedSeparatelyNotRelabelled() {
        assertEquals(mapOf("mystery" to 2), DatasetRepository.legacyCounts(listOf("lock", "mystery", "other", "mystery", "unlock")))
        assertTrue(DatasetRepository.legacyCounts(AudioConfig.ORIGINAL_LABELS.keys.toList()).isEmpty())
    }
}
