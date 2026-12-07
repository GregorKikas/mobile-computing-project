package com.heardelock.data

import com.heardelock.audio.AudioConfig
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

/** Non-destructive binary mapping, annotations and statistics of collected recordings. */
class DatasetModelTest {
    private fun clip(label: String, seconds: Double, position: String = "pocket", sub: String? = null, melody: Pair<Double, Double>? = null, src: String? = null) =
        ClipMeta("id$label$seconds", "clips/$label/x_$seconds.wav", label, 0, "door_A", position, "s1", 16000, (seconds * 16000).toInt(), JSONObject(),
            sub, melody?.first, melody?.second, src)

    @Test fun originalLabelsMapToBinaryWithDefaultSubtypes() {
        val e = listOf("lock", "door_open", "door_close", "other", "unlock", "not_lock").map { EffectiveClip.of(clip(it, 3.0), null) }
        assertEquals(listOf("lock", "not_lock", "not_lock", "not_lock", "not_lock", "not_lock"), e.map { it.binary })
        assertEquals(listOf(null, "door_open", "door_close", null, "unlock_melody", null), e.map { it.subtype })
        assertEquals("other", e[3].meta.label)                                         // original label untouched
    }

    @Test fun laterAnnotationsWinButNeverChangeTheLabel() {
        val m = clip("lock", 3.0)
        assertNull(EffectiveClip.of(m, null).melody)
        val a = EffectiveClip.of(m, ClipAnnotation(1.2, 1.7, "manual"))
        assertEquals(1.2 to 1.7, a.melody); assertEquals("manual", a.melodySource); assertEquals("lock", a.meta.label)
        val neg = EffectiveClip.of(clip("other", 3.0), ClipAnnotation(negativeSubtype = "keypad"))
        assertEquals("keypad", neg.subtype); assertNull(neg.melody)
        val withRow = EffectiveClip.of(clip("lock", 3.0, melody = 0.5 to 1.0, src = "app_confirmed"), null)
        assertEquals(0.5 to 1.0, withRow.melody); assertEquals("app_confirmed", withRow.melodySource)
    }

    @Test fun statsCountRecordingsDurationsAndSources() {
        val s = DatasetStats.of(listOf(
            EffectiveClip.of(clip("lock", 3.0, melody = 1.0 to 1.5), null), EffectiveClip.of(clip("lock", 12.0, "hand"), null),
            EffectiveClip.of(clip("not_lock", 180.0, sub = "keypad"), null), EffectiveClip.of(clip("door_close", 3.0), null),
            EffectiveClip.of(clip("other", 3.0), null)))
        assertEquals(2, s.positives); assertEquals(3, s.negatives); assertEquals(1, s.positivesAnnotated)
        assertEquals(15.0, s.positiveSeconds, 1e-9); assertEquals(186.0, s.negativeSeconds, 1e-9); assertEquals(180.0, s.longestSeconds, 1e-9)
        assertEquals(mapOf("keypad" to 1, "door_close" to 1, "unspecified" to 1), s.subtypes)
        assertEquals(1, s.positions["lock/hand"])
    }

    @Test fun newRecordingRules() {
        DatasetRepository.validateNew("lock", 48_000, null, 1.0 to 1.5)
        DatasetRepository.validateNew("not_lock", AudioConfig.MAX_RECORDING_SAMPLES, "unlock_melody", null)
        listOf<() -> Unit>(
            { DatasetRepository.validateNew("door_close", 48_000, null, null) },                     // old labels are not collected any more
            { DatasetRepository.validateNew("lock", 15_999, null, null) },                           // < 1 s
            { DatasetRepository.validateNew("not_lock", AudioConfig.MAX_RECORDING_SAMPLES + 1, null, null) },
            { DatasetRepository.validateNew("lock", 48_000, "keypad", null) },                       // subtype only for negatives
            { DatasetRepository.validateNew("not_lock", 48_000, "lock", null) },                     // subtype must be a known source
            { DatasetRepository.validateNew("not_lock", 48_000, null, 1.0 to 1.5) },                 // melody only for lock
            { DatasetRepository.validateNew("lock", 48_000, null, 2.5 to 3.5) },                     // melody beyond the end
        ).forEach { assertThrows(IllegalArgumentException::class.java) { it() } }
    }

    @Test fun metadataRoundTripKeepsNewFieldsAndReadsOldRows() {
        val m = clip("lock", 3.0, melody = 1.0 to 1.5, src = "manual")
        val back = ClipMeta.fromJson(JSONObject(m.toJson().toString()))
        assertEquals(1.0, back.melodyStartS!!, 1e-9); assertEquals("manual", back.annotationSource)
        val old = ClipMeta.fromJson(JSONObject("""{"id":"a","filename":"clips/other/o.wav","label":"other","timestamp_ms":1,"num_samples":48000,"sample_rate":16000}"""))
        assertNull(old.negativeSubtype); assertNull(old.melodyStartS); assertEquals("not_lock", old.binaryLabel)
        val ann = ClipAnnotation.fromJson(JSONObject(ClipAnnotation(0.5, 0.9, "manual", note = "n").toJson().toString()))
        assertEquals(ClipAnnotation(0.5, 0.9, "manual", null, "n"), ann)
    }
}
