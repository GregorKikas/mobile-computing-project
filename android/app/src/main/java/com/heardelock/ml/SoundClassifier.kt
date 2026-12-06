package com.heardelock.ml

import android.content.Context
import android.util.Log
import com.heardelock.audio.AudioConfig
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.roundToInt

data class Prediction(
    val label: String,
    val confidence: Float,
    val probabilities: Map<String, Float>,
    val latencyMs: Double,
)

sealed interface ModelStatus {
    val text: String
    data object NotAvailable : ModelStatus { override val text = "MODEL NOT AVAILABLE" }
    data class Loaded(val name: String, val inputType: String, val sizeBytes: Long, val description: String) : ModelStatus {
        override val text = "Loaded: $name ($inputType, ${sizeBytes / 1024} KiB)"
    }
    data class Error(val message: String) : ModelStatus { override val text = "MODEL ERROR: $message" }
}

/** Abstraction so the pipeline runs (and reports honestly) without a model. */
interface SoundClassifier {
    val status: ModelStatus
    val labels: List<String>
    /** [logMel] is row-major [N_FRAMES][N_MELS]; returns null if no model is available. */
    fun classify(logMel: FloatArray): Prediction?
}

/**
 * LiteRT (TensorFlow Lite) classifier. Expects assets/models/heardelock.tflite and
 * assets/models/model_metadata.json produced by ml/src/export/export_android.py.
 * Input: [1, 98, 64, 1] float32 or int8 (raw log-mel; normalisation is inside the model).
 * Output: [1, 2] softmax probabilities in class_order (lock, not_lock), float32 or int8 (dequantised here).
 * [decision]: the lock-event rule chosen by cross-validation (model_metadata.json "decision").
 */
class TfliteSoundClassifier private constructor(
    private val interpreter: Interpreter?,
    override val status: ModelStatus,
    override val labels: List<String>,
    val decision: Decision = Decision(),
) : SoundClassifier {
    /** p(lock) >= [threshold] in [consecutive] consecutive windows confirms a lock event (LockEventDetector). */
    data class Decision(val threshold: Float = com.heardelock.audio.LockEventDetector.DEFAULT_THRESHOLD,
                        val consecutive: Int = com.heardelock.audio.LockEventDetector.DEFAULT_CONSECUTIVE,
                        val fromMetadata: Boolean = false)

    private val lock = Any()

    override fun classify(logMel: FloatArray): Prediction? {
        val interp = interpreter ?: return null
        synchronized(lock) {
            val t0 = System.nanoTime()
            val inT = interp.getInputTensor(0)
            val outT = interp.getOutputTensor(0)
            val input: ByteBuffer = ByteBuffer.allocateDirect(inT.numBytes()).order(ByteOrder.nativeOrder())
            when (inT.dataType()) {
                DataType.FLOAT32 -> logMel.forEach { input.putFloat(it) }
                DataType.INT8 -> {
                    val q = inT.quantizationParams()
                    logMel.forEach { input.put(((it / q.scale).roundToInt() + q.zeroPoint).coerceIn(-128, 127).toByte()) }
                }
                else -> return null
            }
            input.rewind()
            val output = ByteBuffer.allocateDirect(outT.numBytes()).order(ByteOrder.nativeOrder())
            interp.run(input, output)
            output.rewind()
            val n = outT.shape().last()
            val probs = FloatArray(n)
            when (outT.dataType()) {
                DataType.FLOAT32 -> for (i in 0 until n) probs[i] = output.getFloat()
                DataType.INT8 -> {
                    val q = outT.quantizationParams()
                    for (i in 0 until n) probs[i] = (output.get().toInt() - q.zeroPoint) * q.scale
                }
                else -> return null
            }
            val latency = (System.nanoTime() - t0) / 1e6
            var best = 0
            for (i in 1 until n) if (probs[i] > probs[best]) best = i
            val map = labels.indices.associate { labels[it] to probs.getOrElse(it) { 0f } }
            return Prediction(labels[best], probs[best], map, latency)
        }
    }

    /** Runs [runs] inferences on a fixed input and returns latencies in ms (for the on-device benchmark). */
    fun benchmark(runs: Int): List<Double>? {
        if (interpreter == null) return null
        val input = FloatArray(AudioConfig.N_FRAMES * AudioConfig.N_MELS) { -6f + (it % 13) * 0.5f }
        repeat(10) { classify(input) }
        return List(runs) { classify(input)!!.latencyMs }
    }

    companion object {
        const val MODEL_ASSET = "models/heardelock.tflite"
        const val META_ASSET = "models/model_metadata.json"

        /** Non-null if a model's class order differs from the app's classes (e.g. an old 5-class model with `unlock`). */
        fun classOrderProblem(modelLabels: List<String>): String? =
            if (modelLabels == AudioConfig.CLASS_LABELS) null
            else "Model classes $modelLabels do not match the app classes ${AudioConfig.CLASS_LABELS} — retrain and re-export the model"

        /** Decision rule from model_metadata.json ("decision": {"threshold", "consecutive"}), or the defaults. */
        fun decisionOf(meta: JSONObject): Decision = meta.optJSONObject("decision")?.let {
            Decision(it.optDouble("threshold", LockEventDetectorDefaults.T).toFloat(), it.optInt("consecutive", LockEventDetectorDefaults.K), true)
        } ?: Decision()

        private object LockEventDetectorDefaults {
            val T = com.heardelock.audio.LockEventDetector.DEFAULT_THRESHOLD.toDouble()
            const val K = com.heardelock.audio.LockEventDetector.DEFAULT_CONSECUTIVE
        }

        /** The monitoring model ([MODEL_ASSET]); experiment models are loaded with explicit asset paths. */
        fun load(context: Context, modelAsset: String = MODEL_ASSET, metaAsset: String = META_ASSET, threads: Int = 2): TfliteSoundClassifier {
            val assets = context.assets
            val dir = modelAsset.substringBeforeLast('/', "")
            val present = try { assets.list(dir)?.contains(modelAsset.substringAfterLast('/')) == true } catch (_: Exception) { false }
            if (!present) return TfliteSoundClassifier(null, ModelStatus.NotAvailable, AudioConfig.CLASS_LABELS)
            return try {
                val meta = JSONObject(assets.open(metaAsset).bufferedReader().readText())
                val labelsJson = meta.getJSONArray("class_order")
                val labels = List(labelsJson.length()) { labelsJson.getString(it) }
                classOrderProblem(labels)?.let { throw IllegalStateException(it) }
                val fd = assets.openFd(modelAsset)
                val buffer: MappedByteBuffer = FileInputStream(fd.fileDescriptor).channel
                    .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                val interp = Interpreter(buffer, Interpreter.Options().setNumThreads(threads))
                val inShape = interp.getInputTensor(0).shape()
                require(inShape.contentEquals(intArrayOf(1, AudioConfig.N_FRAMES, AudioConfig.N_MELS, 1))) {
                    "Unexpected input shape ${inShape.contentToString()}"
                }
                val outShape = interp.getOutputTensor(0).shape()
                require(outShape.contentEquals(intArrayOf(1, labels.size))) { "Model output ${outShape.contentToString()} does not match ${labels.size} classes" }
                val status = ModelStatus.Loaded(
                    name = meta.optString("model_name", meta.optString("run", "heardelock")),
                    inputType = interp.getInputTensor(0).dataType().name,
                    sizeBytes = fd.declaredLength,
                    description = meta.optString("description", ""),
                )
                TfliteSoundClassifier(interp, status, labels, decisionOf(meta))
            } catch (e: Exception) {
                Log.e("HearDeLock", "Model load failed", e)
                TfliteSoundClassifier(null, ModelStatus.Error(e.message ?: e.javaClass.simpleName), AudioConfig.CLASS_LABELS)
            }
        }
    }
}
