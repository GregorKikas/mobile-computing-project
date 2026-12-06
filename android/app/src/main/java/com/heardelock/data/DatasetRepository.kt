package com.heardelock.data

import android.content.Context
import android.os.Build
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.WavIO
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class ClipMeta(
    val id: String,
    val filename: String,
    val label: String,
    val timestampMs: Long,
    val doorId: String,
    val phonePosition: String,
    val sessionId: String,
    val sampleRate: Int,
    val numSamples: Int,
    val sensors: JSONObject,
) {
    fun toJson() = JSONObject().apply {
        put("id", id); put("filename", filename); put("label", label)
        put("timestamp_ms", timestampMs); put("timestamp_iso", iso(timestampMs))
        put("door_id", doorId); put("phone_position", phonePosition); put("session_id", sessionId)
        put("sample_rate", sampleRate); put("num_samples", numSamples); put("duration_s", numSamples.toDouble() / sampleRate)
        put("device", "${Build.MANUFACTURER} ${Build.MODEL}"); put("sensors", sensors)
    }

    companion object {
        fun iso(ms: Long): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSXXX", Locale.US).format(Date(ms))
        fun fromJson(o: JSONObject) = ClipMeta(
            o.getString("id"), o.getString("filename"), o.getString("label"), o.getLong("timestamp_ms"),
            o.optString("door_id"), o.optString("phone_position"), o.optString("session_id"),
            o.optInt("sample_rate"), o.optInt("num_samples"), o.optJSONObject("sensors") ?: JSONObject(),
        )
    }
}

/**
 * Labelled audio dataset in app-specific external storage (adb-accessible, no storage permission):
 *   /sdcard/Android/data/com.heardelock/files/dataset/clips/<label>/<file>.wav
 *   /sdcard/Android/data/com.heardelock/files/dataset/metadata.jsonl
 * Only the explicit data-collection mode writes audio to disk.
 */
class DatasetRepository(private val context: Context) {
    val root: File get() = File(context.getExternalFilesDir(null) ?: context.filesDir, "dataset")
    private val metaFile get() = File(root, "metadata.jsonl")
    private val _clips = MutableStateFlow(loadAll())
    val clips: StateFlow<List<ClipMeta>> = _clips

    /** A session groups clips recorded together (same app run, door and phone position) for grouped splits. */
    private val runId = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
    fun sessionId(doorId: String, position: String) = "${runId}_${doorId}_$position"

    private fun loadAll(): List<ClipMeta> {
        if (!metaFile.exists()) return emptyList()
        return metaFile.readLines().filter { it.isNotBlank() }.mapNotNull { runCatching { ClipMeta.fromJson(JSONObject(it)) }.getOrNull() }
            .filter { File(root, it.filename).exists() }
    }

    fun counts(): Map<String, Int> = AudioConfig.CLASS_LABELS.associateWith { l -> _clips.value.count { it.label == l } }

    /** Clips whose label is not a current class (e.g. legacy `unlock`): kept and exported unchanged, never relabelled. */
    fun legacyCounts(): Map<String, Int> = legacyCounts(_clips.value.map { it.label })

    companion object {
        fun legacyCounts(labels: List<String>): Map<String, Int> =
            labels.filter { it !in AudioConfig.CLASS_LABELS }.groupingBy { it }.eachCount()
    }

    @Synchronized
    fun save(label: String, samples: ShortArray, doorId: String, position: String, sensors: JSONObject): ClipMeta {
        require(label in AudioConfig.CLASS_LABELS)
        val now = System.currentTimeMillis()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).apply { timeZone = TimeZone.getDefault() }.format(Date(now))
        val id = UUID.randomUUID().toString().substring(0, 8)
        val rel = "clips/$label/${label}_${doorId}_${position}_${stamp}_$id.wav"
        val f = File(root, rel); f.parentFile?.mkdirs()
        WavIO.write(f, samples)
        val meta = ClipMeta(id, rel, label, now, doorId, position, sessionId(doorId, position), AudioConfig.SAMPLE_RATE, samples.size, sensors)
        root.mkdirs()
        metaFile.appendText(meta.toJson().toString() + "\n")
        _clips.value = _clips.value + meta
        return meta
    }

    @Synchronized
    fun delete(meta: ClipMeta) {
        File(root, meta.filename).delete()
        val remaining = _clips.value.filter { it.id != meta.id }
        metaFile.writeText(remaining.joinToString("") { it.toJson().toString() + "\n" })
        _clips.value = remaining
    }

    fun fileOf(meta: ClipMeta) = File(root, meta.filename)

    /** Writes metadata.json, metadata.csv and a ZIP with all clips into files/exports; returns the ZIP. */
    fun exportZip(): File {
        val exports = File(context.getExternalFilesDir(null) ?: context.filesDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val list = _clips.value
        val json = JSONArray().apply { list.forEach { put(it.toJson()) } }.toString(2)
        val csv = buildString {
            appendLine("id,filename,label,timestamp_iso,timestamp_ms,door_id,phone_position,session_id,sample_rate,num_samples,pressure_hpa,mag_ut,wifi_connected,walking")
            list.forEach { m ->
                val s = m.sensors
                appendLine(listOf(m.id, m.filename, m.label, ClipMeta.iso(m.timestampMs), m.timestampMs, m.doorId, m.phonePosition, m.sessionId,
                    m.sampleRate, m.numSamples, s.opt("pressure_hpa") ?: "", s.opt("mag_ut") ?: "", s.opt("wifi_connected") ?: "", s.opt("walking") ?: "").joinToString(","))
            }
        }
        File(root, "metadata.json").writeText(json)
        File(root, "metadata.csv").writeText(csv)
        val zip = File(exports, "heardelock_dataset_$stamp.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            fun add(name: String, f: File) { z.putNextEntry(ZipEntry(name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
            add("metadata.json", File(root, "metadata.json"))
            add("metadata.csv", File(root, "metadata.csv"))
            list.forEach { m -> val f = File(root, m.filename); if (f.exists()) add(m.filename, f) }
        }
        return zip
    }
}
