package com.heardelock

import com.heardelock.data.ClipMeta
import com.heardelock.data.DatasetStats
import com.heardelock.data.EffectiveClip
import com.heardelock.data.PhonePosition
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Bag was removed from the phone-position options on 2026-12-07 (Hand and Pocket remain). Recordings that already say
 * "bag" in their metadata stay readable, countable and exportable unchanged.
 * (Lives outside test/.../data/ because the repository's .gitignore pattern `data/` would hide it.)
 */
class PhonePositionTest {
    @Test fun onlyHandAndPocketAreOfferedForNewRecordings() {
        assertEquals(listOf("hand", "pocket"), PhonePosition.SELECTABLE)
        assertEquals("hand", PhonePosition.forNewRecordings("hand"))
        assertEquals("pocket", PhonePosition.forNewRecordings("pocket"))
        // a stored "bag" (or missing / unknown) selection is never used for a new recording
        for (s in listOf("bag", null, "", "garbage")) assertEquals("$s", "pocket", PhonePosition.forNewRecordings(s))
    }

    @Test fun existingBagRecordingsStayReadableAndExportable() {
        val row = """{"id":"b1","filename":"clips/lock/lock_door_A_bag_20261205_120000_000_abcd1234.wav","label":"lock","timestamp_ms":1,""" +
            """"door_id":"door_A","phone_position":"bag","session_id":"r_door_A_bag","sample_rate":16000,"num_samples":48000,"sensors":{"pressure_hpa":1013.2,"walking":false}}"""
        val m = ClipMeta.fromJson(JSONObject(row))
        assertEquals("bag", m.phonePosition)
        assertEquals(1013.2, m.sensors.getDouble("pressure_hpa"), 1e-9)   // legacy sensor context kept for the CSV export
        val back = ClipMeta.fromJson(JSONObject(m.toJson().toString()))
        assertEquals("bag", back.phonePosition); assertEquals(m.filename, back.filename)
        val stats = DatasetStats.of(listOf(EffectiveClip.of(m, null)))
        assertEquals(1, stats.positions["lock/bag"])
    }
}
