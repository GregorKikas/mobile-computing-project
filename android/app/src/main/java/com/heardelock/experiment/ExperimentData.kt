package com.heardelock.experiment

import android.content.Context
import android.os.Build
import com.heardelock.audio.AudioConfig
import com.heardelock.audio.AudioEventProcessor
import com.heardelock.audio.LockEventDetector
import com.heardelock.audio.LogMelProcessor
import com.heardelock.ml.ModelStatus
import com.heardelock.ml.TfliteSoundClassifier
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Experiment / model-evaluation data for the Experiments screen. Everything shown comes from files produced by the
 * actual pipeline (ml/src/export/export_experiment.py -> assets/experiments/) or from the on-device benchmark below;
 * nothing is hard-coded. Missing values stay null and are shown as "not yet measured".
 */
object ExperimentAssets {
    const val DIR = "experiments"
    const val EVALUATION = "$DIR/evaluation.json"
    const val METADATA = "$DIR/model_metadata.json"
    const val WINDOWS_JSON = "$DIR/test_windows.json"
    const val WINDOWS_BIN = "$DIR/test_windows.bin"
    /** The MEASURED Pixel benchmark of the packaged models (ml/src/export/export_experiment_final.py); null if absent. */
    const val BENCHMARK = "$DIR/device_benchmark_pixel7a.json"
    fun model(variant: String) = "$DIR/model_$variant.tflite"
    val VARIANTS = listOf("fp32", "int8")

    fun present(ctx: Context) = runCatching { ctx.assets.list(DIR)?.contains("evaluation.json") == true }.getOrDefault(false)
    fun results(ctx: Context): ExperimentResults? = runCatching { ExperimentResults.parse(ctx.assets.open(EVALUATION).bufferedReader().readText()) }.getOrNull()
    fun classifier(ctx: Context, variant: String, threads: Int = 2) = TfliteSoundClassifier.load(ctx, model(variant), METADATA, threads)
    fun packagedBenchmark(ctx: Context): DeviceBenchmark? = runCatching { DeviceBenchmark.parse(ctx.assets.open(BENCHMARK).bufferedReader().readText()) }.getOrNull()
    fun testWindows(ctx: Context): TestWindows? = runCatching {
        TestWindows.parse(ctx.assets.open(WINDOWS_JSON).bufferedReader().readText(), ctx.assets.open(WINDOWS_BIN).use { it.readBytes() })
    }.getOrNull()
}

private fun JSONObject.d(k: String): Double? = if (has(k) && !isNull(k)) optDouble(k).takeIf { !it.isNaN() } else null
private fun JSONObject.i(k: String): Int? = if (has(k) && !isNull(k)) optInt(k) else null

data class WindowMetrics(val accuracy: Double?, val precision: Double?, val recall: Double?, val f1: Double?, val macroF1: Double?,
                         val cm: List<List<Int>>, val falsePositives: Int, val falseNegatives: Int, val nLock: Int, val nNotLock: Int,
                         val bySubtype: Map<String, Pair<Int, Int>>) {
    companion object {
        fun parse(o: JSONObject): WindowMetrics {
            val cmj = o.getJSONArray("confusion_matrix")
            val subs = o.optJSONObject("by_subtype")
            return WindowMetrics(o.d("accuracy"), o.d("precision"), o.d("recall"), o.d("f1"), o.d("macro_f1"),
                List(cmj.length()) { r -> cmj.getJSONArray(r).let { a -> List(a.length()) { a.getInt(it) } } },
                o.optInt("false_positives"), o.optInt("false_negatives"), o.optInt("n_lock"), o.optInt("n_not_lock"),
                subs?.keys()?.asSequence()?.filter { it.isNotEmpty() }?.associateWith { k -> subs.getJSONObject(k).let { it.optInt("windows") to it.optInt("false_positives") } } ?: emptyMap())
        }
    }
}

data class SessionMetrics(val detected: Int, val positives: Int, val missed: Int, val falseEarly: Int, val negativesWithFalseEvent: Int,
                          val negatives: Int, val negativeAudioS: Double?, val falseAlarmsPerHour: Double?, val falseAlarmNote: String?,
                          val delayMedianS: Double?, val delayMaxS: Double?, val falseLockEvents: Int? = null) {
    companion object {
        fun parse(o: JSONObject) = SessionMetrics(o.optInt("detected"), o.optInt("positive_recordings"), o.optInt("missed"), o.optInt("false_early_events"),
            o.optInt("negative_recordings_with_false_event"), o.optInt("negative_recordings"), o.d("negative_audio_s"), o.d("false_alarms_per_hour"),
            o.optString("false_alarms_per_hour_note").ifEmpty { null }.takeIf { o.has("false_alarms_per_hour_note") && !o.isNull("false_alarms_per_hour_note") },
            o.optJSONObject("delay_s")?.d("median"), o.optJSONObject("delay_s")?.d("max"), o.i("false_lock_events"))
    }
}

data class HostLatency(val modelMedianMs: Double?, val modelP95Ms: Double?, val totalMedianMs: Double?, val totalP95Ms: Double?)

data class ExperimentResults(
    val run: String, val selectedModel: String, val splitType: String, val threshold: Float, val consecutive: Int,
    val cv: List<Triple<String, Int, Double>>, val testRecordings: String, val excluded: Int,
    val window: Map<String, WindowMetrics>, val session: Map<String, SessionMetrics>,
    val sizeBytes: Map<String, Long>, val sizeReductionPercent: Double?, val host: Map<String, HostLatency>,
    /** How the model / epoch / threshold were selected, when there is no CV table (final_combined runs). */
    val selectionNote: String? = null,
) {
    companion object {
        fun parse(text: String): ExperimentResults {
            val o = JSONObject(text)
            val cv = o.optJSONObject("cv")?.let { c -> c.keys().asSequence().map { k -> c.getJSONObject(k).let { Triple(k, it.optInt("params"), it.optDouble("cv_macro_f1")) } }.toList() } ?: emptyList()
            val opt = o.getJSONObject("optimization")
            val variants = ExperimentAssets.VARIANTS
            return ExperimentResults(
                o.getString("run"), o.getString("selected_model"), o.optString("split_type"),
                o.getJSONObject("decision").getDouble("threshold").toFloat(), o.getJSONObject("decision").getInt("consecutive"), cv,
                o.getJSONObject("fp32").optJSONObject("test_recordings")?.let { t -> t.keys().asSequence().sorted().joinToString(" · ") { "$it ${t.optInt(it)}" } } ?: "–", o.optJSONObject("dataset")?.optJSONObject("excluded")?.length() ?: 0,
                variants.associateWith { WindowMetrics.parse(o.getJSONObject(it).getJSONObject("window")) },
                variants.associateWith { SessionMetrics.parse(o.getJSONObject(it).getJSONObject("session")) },
                variants.associateWith { opt.getJSONObject(it).getLong("size_bytes") }, opt.d("size_reduction_percent"),
                variants.mapNotNull { v -> opt.getJSONObject(v).optJSONObject("host_latency")?.let { h ->
                    v to HostLatency(h.getJSONObject("model_only").d("median_ms"), h.getJSONObject("model_only").d("p95_ms"),
                        h.getJSONObject("preprocessing_plus_model").d("median_ms"), h.getJSONObject("preprocessing_plus_model").d("p95_ms")) } }.toMap(),
                o.optString("selection_note").ifEmpty { null },
            )
        }
    }
}

/** The held-out raw 1 s test windows (int16) with labels and the Python p(lock) of both models. */
class TestWindows(val windows: List<ShortArray>, val labels: List<String>, val subtypes: List<String>, val pythonP: Map<String, List<Double>>) {
    companion object {
        fun parse(json: String, bin: ByteArray): TestWindows {
            val o = JSONObject(json)
            val n = o.getInt("count"); val len = o.getInt("samples_per_window")
            val bb = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
            val w = List(n) { ShortArray(len) { bb.short } }
            fun strs(k: String) = o.getJSONArray(k).let { a -> List(a.length()) { a.getString(it) } }
            fun dbl(k: String) = o.optJSONArray(k)?.let { a -> List(a.length()) { a.getDouble(it) } } ?: emptyList()
            return TestWindows(w, strs("labels"), strs("subtype"), mapOf("fp32" to dbl("python_p_lock_fp32"), "int8" to dbl("python_p_lock_int8")))
        }
    }
}

/** Latency statistics (ms) of repeated measurements. */
data class LatencyStats(val medianMs: Double, val p95Ms: Double, val runs: Int) {
    fun toJson() = JSONObject().put("median_ms", medianMs).put("p95_ms", p95Ms).put("runs", runs)
    companion object {
        fun of(v: List<Double>): LatencyStats {
            val s = v.sorted()
            return LatencyStats(if (s.isEmpty()) Double.NaN else s[s.size / 2], if (s.isEmpty()) Double.NaN else s[((s.size - 1) * 0.95).toInt()], s.size)
        }
        fun parse(o: JSONObject) = LatencyStats(o.getDouble("median_ms"), o.getDouble("p95_ms"), o.getInt("runs"))
    }
}

data class ModelBenchmark(val variant: String, val sizeBytes: Long, val preprocessing: LatencyStats, val inference: LatencyStats, val total: LatencyStats,
                          val accuracy: Double, val precision: Double?, val recall: Double?, val f1: Double?, val cm: List<List<Int>>,
                          val maxAbsDiffVsPython: Double?, val windows: Int) {
    fun toJson() = JSONObject().apply {
        put("variant", variant); put("size_bytes", sizeBytes); put("preprocessing", preprocessing.toJson()); put("inference", inference.toJson())
        put("total", total.toJson()); put("accuracy", accuracy); put("precision", precision ?: JSONObject.NULL); put("recall", recall ?: JSONObject.NULL)
        put("f1", f1 ?: JSONObject.NULL); put("confusion_matrix", JSONArray(cm.map { JSONArray(it) }))
        put("max_abs_p_diff_vs_python", maxAbsDiffVsPython ?: JSONObject.NULL); put("windows", windows)
    }
    companion object {
        fun parse(o: JSONObject): ModelBenchmark {
            val cm = o.getJSONArray("confusion_matrix")
            return ModelBenchmark(o.getString("variant"), o.getLong("size_bytes"), LatencyStats.parse(o.getJSONObject("preprocessing")),
                LatencyStats.parse(o.getJSONObject("inference")), LatencyStats.parse(o.getJSONObject("total")), o.getDouble("accuracy"),
                o.d("precision"), o.d("recall"), o.d("f1"), List(cm.length()) { r -> cm.getJSONArray(r).let { a -> List(a.length()) { a.getInt(it) } } },
                o.d("max_abs_p_diff_vs_python"), o.getInt("windows"))
        }
    }
}

/** The benchmark window subset (latency / parity inputs; NOT the accuracy result). */
data class BenchmarkSubset(val windows: Int, val lock: Int, val notLock: Int, val note: String?)

data class DeviceBenchmark(val timestamp: String, val device: String, val threads: Int, val warmup: Int, val models: Map<String, ModelBenchmark>,
                           /** The evaluated run whose models were measured (null for older results: such a result is not shown). */
                           val run: String? = null, val subset: BenchmarkSubset? = null,
                           /** FP32 vs INT8 decisions that agree on the subset (agree, windows). */
                           val agreement: Pair<Int, Int>? = null) {
    fun toJson() = JSONObject().apply {
        put("timestamp", timestamp); put("device", device); put("threads", threads); put("warmup", warmup)
        run?.let { put("run", it) }
        put("note", "measured on this phone: preprocessing = log-mel of a 1 s window; inference = quantise + LiteRT invoke + dequantise")
        put("models", JSONObject().apply { models.forEach { (k, v) -> put(k, v.toJson()) } })
    }
    companion object {
        fun parse(text: String): DeviceBenchmark {
            val o = JSONObject(text); val m = o.getJSONObject("models")
            return DeviceBenchmark(o.getString("timestamp"), o.getString("device"), o.getInt("threads"), o.getInt("warmup"),
                m.keys().asSequence().associateWith { ModelBenchmark.parse(m.getJSONObject(it)) },
                o.optString("run").ifEmpty { null },
                o.optJSONObject("subset")?.let { BenchmarkSubset(it.optInt("windows"), it.optInt("lock"), it.optInt("not_lock"), it.optString("note").ifEmpty { null }) },
                o.optJSONObject("fp32_int8_agreement")?.let { it.optInt("agree") to it.optInt("windows") })
        }
    }
}

/** Binary metrics with lock as the positive class (same definitions as ml/src/evaluation/evaluate.py). */
object BinaryMetrics {
    fun confusion(labels: List<String>, pLock: List<Float>, threshold: Float): List<List<Int>> {
        var tp = 0; var fn = 0; var fp = 0; var tn = 0
        labels.indices.forEach { i ->
            val predLock = pLock[i] >= threshold
            when { labels[i] == AudioConfig.LOCK && predLock -> tp++; labels[i] == AudioConfig.LOCK -> fn++; predLock -> fp++; else -> tn++ }
        }
        return listOf(listOf(tp, fn), listOf(fp, tn))
    }
    fun precision(cm: List<List<Int>>) = (cm[0][0] + cm[1][0]).takeIf { it > 0 }?.let { cm[0][0].toDouble() / it }
    fun recall(cm: List<List<Int>>) = (cm[0][0] + cm[0][1]).takeIf { it > 0 }?.let { cm[0][0].toDouble() / it }
    fun f1(cm: List<List<Int>>) = (2 * cm[0][0] + cm[0][1] + cm[1][0]).takeIf { it > 0 }?.let { 2.0 * cm[0][0] / it }
    fun accuracy(cm: List<List<Int>>) = (cm[0][0] + cm[1][1]).toDouble() / cm.flatten().sum().coerceAtLeast(1)
}

/** Streaming replay of one recording exactly as monitoring processes it (window grid, log-mel, model, lock-event rule). */
object SessionReplay {
    data class Result(val starts: List<Double>, val pLock: List<Float>, val events: List<LockEventDetector.LockEvent>, val inferenceMs: Double)

    fun run(samples: ShortArray, classifier: TfliteSoundClassifier): Result? {
        if (classifier.status !is ModelStatus.Loaded) return null
        val x = FloatArray(samples.size) { samples[it] / 32768f }
        val lm = LogMelProcessor()
        val det = LockEventDetector(classifier.decision.threshold, classifier.decision.consecutive)
        val starts = ArrayList<Double>(); val p = ArrayList<Float>(); val events = ArrayList<LockEventDetector.LockEvent>()
        var ms = 0.0
        for (s in AudioEventProcessor.windowStarts(samples.size.toLong())) {
            val pred = classifier.classify(lm.process(x, s.toInt())) ?: return null
            ms += pred.latencyMs
            val pl = pred.probabilities[AudioConfig.LOCK] ?: 0f
            val t = s.toDouble() / AudioConfig.SAMPLE_RATE
            starts += t; p += pl
            det.feed(t, pl)?.let { events += it }
        }
        return Result(starts, p, events, ms)
    }
}

/** On-device FP32 vs INT8 benchmark on the identical held-out test windows (warm-up, repeated runs, median / p95). */
object ExperimentBenchmark {
    const val WARMUP = 20
    const val RUNS = 300

    fun run(ctx: Context, runs: Int = RUNS, threads: Int = 2): DeviceBenchmark? {
        val tw = ExperimentAssets.testWindows(ctx) ?: return null
        if (tw.windows.isEmpty()) return null
        val lm = LogMelProcessor()
        val floats = tw.windows.map { w -> FloatArray(w.size) { w[it] / 32768f } }
        val models = LinkedHashMap<String, ModelBenchmark>()
        val probs = HashMap<String, List<Float>>(); var decisionT = 0.5f
        for (v in ExperimentAssets.VARIANTS) {
            val clf = ExperimentAssets.classifier(ctx, v, threads)
            val st = clf.status as? ModelStatus.Loaded ?: continue
            val feats = floats.map { lm.process(it) }
            repeat(WARMUP) { clf.classify(feats[it % feats.size]) }
            val pre = ArrayList<Double>(); val inf = ArrayList<Double>(); val tot = ArrayList<Double>()
            for (r in 0 until runs) {
                val x = floats[r % floats.size]
                val t0 = System.nanoTime(); val f = lm.process(x); val t1 = System.nanoTime(); clf.classify(f); val t2 = System.nanoTime()
                pre += (t1 - t0) / 1e6; inf += (t2 - t1) / 1e6; tot += (t2 - t0) / 1e6
            }
            val p = feats.map { clf.classify(it)!!.probabilities[AudioConfig.LOCK] ?: 0f }
            probs[v] = p; decisionT = clf.decision.threshold
            val cm = BinaryMetrics.confusion(tw.labels, p, clf.decision.threshold)
            val py = tw.pythonP[v].orEmpty()
            models[v] = ModelBenchmark(v, st.sizeBytes, LatencyStats.of(pre), LatencyStats.of(inf), LatencyStats.of(tot), BinaryMetrics.accuracy(cm),
                BinaryMetrics.precision(cm), BinaryMetrics.recall(cm), BinaryMetrics.f1(cm), cm,
                if (py.size == p.size) p.indices.maxOf { kotlin.math.abs(p[it] - py[it]) } else null, p.size)
        }
        if (models.isEmpty()) return null
        val ps = ExperimentAssets.VARIANTS.mapNotNull { v -> probs[v] }
        val agree = if (ps.size == 2) ps[0].indices.count { (ps[0][it] >= decisionT) == (ps[1][it] >= decisionT) } to ps[0].size else null
        val subset = BenchmarkSubset(tw.windows.size, tw.labels.count { it == AudioConfig.LOCK }, tw.labels.count { it != AudioConfig.LOCK },
            "latency / parity subset - NOT the accuracy result")
        return DeviceBenchmark(SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date()), "${Build.MANUFACTURER} ${Build.MODEL}", threads, WARMUP, models,
            ExperimentAssets.results(ctx)?.run, subset, agree)
    }

    fun resultFile(ctx: Context) = File(File(ctx.filesDir, "experiments").apply { mkdirs() }, "device_benchmark.json")
    fun save(ctx: Context, b: DeviceBenchmark): File {
        resultFile(ctx).writeText(b.toJson().toString(2))
        val exports = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "exports").apply { mkdirs() }
        return File(exports, "device_benchmark_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.json").apply { writeText(b.toJson().toString(2)) }
    }
    fun load(ctx: Context): DeviceBenchmark? = runCatching { DeviceBenchmark.parse(resultFile(ctx).readText()) }.getOrNull()
}
