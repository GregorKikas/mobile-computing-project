package com.heardelock.audio

import com.heardelock.data.DatasetRepository
import com.heardelock.ml.TfliteSoundClassifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The four sound classes (2026-12-06: `unlock` removed; unlock melodies and keypad tones are `other`). */
class SoundClassesTest {
    @Test fun classOrderIsFourClassesWithoutUnlock() {
        assertEquals(listOf("lock", "door_open", "door_close", "other"), AudioConfig.CLASS_LABELS)
        assertTrue("unlock" in AudioConfig.LEGACY_LABELS)
        assertEquals(AudioConfig.CLASS_LABELS.toSet(), AudioConfig.DEMO_TARGETS.keys)
    }

    @Test fun classOrderMatchesThePythonPipeline() {
        val py = File("../../ml/src/preprocessing/features.py").readText()
        val line = Regex("""(?m)^CLASS_LABELS\s*=\s*\[(.*)]""").find(py)!!.groupValues[1]
        assertEquals(AudioConfig.CLASS_LABELS, Regex("\"([a-z_]+)\"").findAll(line).map { it.groupValues[1] }.toList())
    }

    @Test fun modelsWithAnotherClassOrderAreRefused() {
        assertNull(TfliteSoundClassifier.classOrderProblem(AudioConfig.CLASS_LABELS))
        val old = listOf("lock", "unlock", "door_open", "door_close", "other")
        assertNotNull(TfliteSoundClassifier.classOrderProblem(old))
        assertNotNull(TfliteSoundClassifier.classOrderProblem(listOf("lock", "door_close", "door_open", "other")))   // same set, other order
    }

    @Test fun legacyUnlockClipsAreCountedSeparatelyNotRelabelled() {
        val labels = listOf("lock", "unlock", "other", "unlock", "door_close")
        assertEquals(mapOf("unlock" to 2), DatasetRepository.legacyCounts(labels))
        assertTrue(DatasetRepository.legacyCounts(AudioConfig.CLASS_LABELS).isEmpty())
    }
}
