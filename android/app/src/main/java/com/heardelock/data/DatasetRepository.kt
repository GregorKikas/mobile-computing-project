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

/**
 * One collected recording. [label] is the ORIGINAL label as written when the recording was made (lock / not_lock for
 * the current app; door_open / door_close / other / unlock for older recordings) and is never rewritten; the binary
 * training label is derived (AudioConfig.ORIGINAL_LABELS). Melody interval and negative subtype are optional.
 */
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
    val negativeSubtype: String? = null,
    val melodyStartS: Double? = null,
    val melodyEndS: Double? = null,
    val annotationSource: String? = null,
) {
    val durationS: Double get() = numSamples.toDouble() / sampleRate.coerceAtLeast(1)
    val binaryLabel: String? get() = AudioConfig.binaryLabel(label)

    fun toJson() = JSONObject().apply {
        put("id", id); put("filename", filename); put("label", label)
        put("timestamp_ms", timestampMs); put("timestamp_iso", iso(timestampMs))
        put("door_id", doorId); put("phone_position", phonePosition); put("session_id", sessionId)
        put("sample_rate", sampleRate); put("num_samples", numSamples); put("duration_s", numSamples.toDouble() / sampleRate)
        negativeSubtype?.let { put("negative_subtype", it) }
        melodyStartS?.let { put("melody_start_s", it) }
        melodyEndS?.let { put("melody_end_s", it) }
        annotationSource?.let { put("annotation_source", it) }
        put("device", "${Build.MANUFACTURER} ${Build.MODEL}"); put("sensors", sensors)
    }

    companion object {
        fun iso(ms: Long): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSXXX", Locale.US).format(Date(ms))
        private fun JSONObject.optDoubleOrNull(k: String) = if (has(k) && !isNull(k)) optDouble(k) else null
        private fun JSONObject.optStringOrNull(k: String) = if (has(k) && !isNull(k)) optString(k) else null
        fun fromJson(o: JSONObject) = ClipMeta(
            o.getString("id"), o.getString("filename"), o.getString("label"), o.getLong("timestamp_ms"),
            o.optString("door_id"), o.optString("phone_position"), o.optString("session_id"),
            o.optInt("sample_rate"), o.optInt("num_samples"), o.optJSONObject("sensors") ?: JSONObject(),
            o.optStringOrNull("negative_subtype"), o.optDoubleOrNull("melody_start_s"), o.optDoubleOrNull("melody_end_s"),
            o.optStringOrNull("annotation_source"),
        )
    }
}

/** A later annotation of an existing recording (stored in annotations.json; the metadata row stays unchanged). */
data class ClipAnnotation(val melodyStartS: Double? = null, val melodyEndS: Double? = null, val source: String? = null,
                          val negativeSubtype: String? = null, val note: String? = null) {
    fun toJson() = JSONObject().apply {
        melodyStartS?.let { put("melody_start_s", it) }; melodyEndS?.let { put("melody_end_s", it) }
        source?.let { put("melody_source", it) }; negativeSubtype?.let { put("negative_subtype", it) }; note?.let { put("note", it) }
    }

    companion object {
        fun fromJson(o: JSONObject) = ClipAnnotation(
            if (o.has("melody_start_s")) o.getDouble("melody_start_s") else null, if (o.has("melody_end_s")) o.getDouble("melody_end_s") else null,
            o.optString("melody_source").ifEmpty { null }, o.optString("negative_subtype").ifEmpty { null }, o.optString("note").ifEmpty { null })
    }
}

/** The recording as used for training/statistics: metadata + annotations (annotations win), binary label derived. */
data class EffectiveClip(val meta: ClipMeta, val binary: String?, val subtype: String?, val melody: Pair<Double, Double>?, val melodySource: String?) {
    companion object {
        fun of(m: ClipMeta, a: ClipAnnotation?): EffectiveClip {
            val (bin, defSub) = AudioConfig.ORIGINAL_LABELS[m.label] ?: (null to null)
            val start = a?.melodyStartS ?: m.melodyStartS
            val end = a?.melodyEndS ?: m.melodyEndS
            val melody = if (start != null && end != null && end > start) start to end else null
            val sub = if (bin == AudioConfig.NOT_LOCK) a?.negativeSubtype ?: m.negativeSubtype ?: defSub else null
            return EffectiveClip(m, bin, sub, if (bin == AudioConfig.LOCK) melody else null,
                if (bin == AudioConfig.LOCK && melody != null) a?.source ?: m.annotationSource else null)
        }
    }
}

/** Counts shown on the Collect screen (pure; unit-tested). */
data class DatasetStats(
    val recordings: Int, val positives: Int, val negatives: Int, val unknownLabel: Int,
    val positiveSeconds: Double, val negativeSeconds: Double,
    val subtypes: Map<String, Int>, val originalLabels: Map<String, Int>,
    val positivesAnnotated: Int, val longestSeconds: Double, val sessions: Int, val positions: Map<String, Int>,
) {
    companion object {
        fun of(clips: List<EffectiveClip>) = DatasetStats(
            recordings = clips.size,
            positives = clips.count { it.binary == AudioConfig.LOCK },
            negatives = clips.count { it.binary == AudioConfig.NOT_LOCK },
            unknownLabel = clips.count { it.binary == null },
            positiveSeconds = clips.filter { it.binary == AudioConfig.LOCK }.sumOf { it.meta.durationS },
            negativeSeconds = clips.filter { it.binary == AudioConfig.NOT_LOCK }.sumOf { it.meta.durationS },
            subtypes = clips.filter { it.binary == AudioConfig.NOT_LOCK }.groupingBy { it.subtype ?: "unspecified" }.eachCount(),
            originalLabels = clips.groupingBy { it.meta.label }.eachCount(),
            positivesAnnotated = clips.count { it.binary == AudioConfig.LOCK && it.melody != null },
            longestSeconds = clips.maxOfOrNull { it.meta.durationS } ?: 0.0,
            sessions = clips.map { it.meta.sessionId }.distinct().size,
            positions = clips.groupingBy { "${it.binary}/${it.meta.phonePosition}" }.eachCount(),
        )
    }
}

/**
 * Labelled audio dataset in app-specific external storage (adb-accessible, no storage permission):
 *   /sdcard/Android/data/com.heardelock/files/dataset/clips/<label>/<file>.wav
 *   /sdcard/Android/data/com.heardelock/files/dataset/metadata.jsonl   (one row per recording, written once)
 *   /sdcard/Android/data/com.heardelock/files/dataset/annotations.json (later annotations; never rewrites metadata)
 * Only the explicit data-collection mode writes audio to disk.
 */
class DatasetRepository(private val context: Context) {
    val root: File get() = File(context.getExternalFilesDir(null) ?: context.filesDir, "dataset")
    private val metaFile get() = File(root, "metadata.jsonl")
    private val annFile get() = File(root, "annotations.json")
    private val _clips = MutableStateFlow(loadAll())
    val clips: StateFlow<List<ClipMeta>> = _clips
    private val _annotations = MutableStateFlow(loadAnnotations())
    val annotations: StateFlow<Map<String, ClipAnnotation>> = _annotations

    /** A session groups clips recorded together (same app run, door and phone position) for grouped splits. */
    private val runId = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
    fun sessionId(doorId: String, position: String) = "${runId}_${doorId}_$position"

    private fun loadAll(): List<ClipMeta> {
        if (!metaFile.exists()) return emptyList()
        return metaFile.readLines().filter { it.isNotBlank() }.mapNotNull { runCatching { ClipMeta.fromJson(JSONObject(it)) }.getOrNull() }
            .filter { File(root, it.filename).exists() }
    }

    private fun loadAnnotations(): Map<String, ClipAnnotation> = runCatching {
        val o = JSONObject(annFile.readText())
        o.keys().asSequence().associateWith { ClipAnnotation.fromJson(o.getJSONObject(it)) }
    }.getOrDefault(emptyMap())

    fun effective(): List<EffectiveClip> = _clips.value.map { EffectiveClip.of(it, _annotations.value[it.filename]) }
    fun stats(): DatasetStats = DatasetStats.of(effective())

    /** Clips whose label is unknown to this app version: kept and exported unchanged, never relabelled. */
    fun legacyCounts(): Map<String, Int> = legacyCounts(_clips.value.map { it.label })

    @Synchronized
    fun save(label: String, samples: ShortArray, doorId: String, position: String, sensors: JSONObject,
             negativeSubtype: String? = null, melody: Pair<Double, Double>? = null, annotationSource: String? = null): ClipMeta {
        validateNew(label, samples.size, negativeSubtype, melody)
        val now = System.currentTimeMillis()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).apply { timeZone = TimeZone.getDefault() }.format(Date(now))
        val id = UUID.randomUUID().toString().substring(0, 8)
        val rel = "clips/$label/${label}_${doorId}_${position}_${stamp}_$id.wav"
        val f = File(root, rel); f.parentFile?.mkdirs()
        WavIO.write(f, samples)
        val meta = ClipMeta(id, rel, label, now, doorId, position, sessionId(doorId, position), AudioConfig.SAMPLE_RATE, samples.size, sensors,
            negativeSubtype, melody?.first, melody?.second, if (melody != null) annotationSource else null)
        root.mkdirs()
        metaFile.appendText(meta.toJson().toString() + "\n")
        _clips.value = _clips.value + meta
        return meta
    }

    /** Annotates an EXISTING recording (melody interval and/or subtype) in annotations.json; metadata stays unchanged. */
    @Synchronized
    fun annotate(meta: ClipMeta, annotation: ClipAnnotation) {
        val next = _annotations.value + (meta.filename to annotation)
        root.mkdirs()
        annFile.writeText(JSONObject().apply { next.forEach { (k, v) -> put(k, v.toJson()) } }.toString(1))
        _annotations.value = next
    }

    @Synchronized
    fun delete(meta: ClipMeta) {
        File(root, meta.filename).delete()
        val remaining = _clips.value.filter { it.id != meta.id }
        metaFile.writeText(remaining.joinToString("") { it.toJson().toString() + "\n" })
        _clips.value = remaining
        if (meta.filename in _annotations.value) {
            val next = _annotations.value - meta.filename
            annFile.writeText(JSONObject().apply { next.forEach { (k, v) -> put(k, v.toJson()) } }.toString(1))
            _annotations.value = next
        }
    }

    fun fileOf(meta: ClipMeta) = File(root, meta.filename)

    /** Writes metadata.json, metadata.csv and a ZIP with all clips (+ annotations.json) into files/exports; returns the ZIP. */
    fun exportZip(): File {
        val exports = File(context.getExternalFilesDir(null) ?: context.filesDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val list = _clips.value
        val json = JSONArray().apply { list.forEach { put(it.toJson()) } }.toString(2)
        // pressure_hpa / walking columns are kept for recordings made before 2026-12-07 (empty for newer ones).
        val csv = buildString {
            appendLine("id,filename,label,binary_label,negative_subtype,timestamp_iso,timestamp_ms,door_id,phone_position,session_id,sample_rate,num_samples,duration_s,melody_start_s,melody_end_s,annotation_source,pressure_hpa,mag_ut,wifi_connected,walking")
            list.forEach { m ->
                val s = m.sensors
                appendLine(listOf(m.id, m.filename, m.label, m.binaryLabel ?: "", m.negativeSubtype ?: "", ClipMeta.iso(m.timestampMs), m.timestampMs, m.doorId,
                    m.phonePosition, m.sessionId, m.sampleRate, m.numSamples, "%.3f".format(Locale.US, m.durationS), m.melodyStartS ?: "", m.melodyEndS ?: "",
                    m.annotationSource ?: "", s.opt("pressure_hpa") ?: "", s.opt("mag_ut") ?: "", s.opt("wifi_connected") ?: "", s.opt("walking") ?: "").joinToString(","))
            }
        }
        File(root, "metadata.json").writeText(json)
        File(root, "metadata.csv").writeText(csv)
        val zip = File(exports, "heardelock_dataset_$stamp.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            fun add(name: String, f: File) { z.putNextEntry(ZipEntry(name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
            add("metadata.json", File(root, "metadata.json"))
            add("metadata.csv", File(root, "metadata.csv"))
            if (annFile.exists()) add("annotations.json", annFile)
            list.forEach { m -> val f = File(root, m.filename); if (f.exists()) add(m.filename, f) }
        }
        return zip
    }

    companion object {
        fun legacyCounts(labels: List<String>): Map<String, Int> =
            labels.filter { it !in AudioConfig.ORIGINAL_LABELS }.groupingBy { it }.eachCount()

        /** Rules for a NEW recording (throws IllegalArgumentException with a user-readable message). */
        fun validateNew(label: String, samples: Int, negativeSubtype: String?, melody: Pair<Double, Double>?) {
            require(label in AudioConfig.CLASS_LABELS) { "label must be one of ${AudioConfig.CLASS_LABELS}" }
            require(samples >= AudioConfig.WINDOW_SAMPLES) { "recording shorter than 1 s" }
            require(samples <= AudioConfig.MAX_RECORDING_SAMPLES) { "recording longer than ${AudioConfig.MAX_RECORDING_SECONDS} s" }
            require(negativeSubtype == null || (label == AudioConfig.NOT_LOCK && negativeSubtype in AudioConfig.NEGATIVE_SUBTYPES)) { "subtype only for not_lock: ${AudioConfig.NEGATIVE_SUBTYPES}" }
            require(melody == null || (label == AudioConfig.LOCK && melody.first >= 0 && melody.second > melody.first &&
                melody.second <= samples.toDouble() / AudioConfig.SAMPLE_RATE + 1e-6)) { "melody interval invalid" }
        }
    }
}
