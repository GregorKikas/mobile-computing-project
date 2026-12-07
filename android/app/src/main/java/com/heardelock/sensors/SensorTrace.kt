package com.heardelock.sensors

import java.io.BufferedWriter
import java.io.File

/**
 * Sensor trace format (CSV, one file per experiment), shared with ml/src/sensors/analyze_trace.py:
 *
 *   # heardelock_trace v1
 *   # key=value             (metadata)
 *   t_ns,kind,a,b,c,d,label
 *
 * kind: M magnetic (a,b,c=µT x,y,z, d=|B|) | W Wi-Fi state (a=connected 0/1, b=home 1/0/-1 unknown, c=RSSI dBm) |
 *       S step-detector event (optional walking context only) |
 *       K manual marker (label, legacy) | PH protocol phase start (label) | CUE vibration cue (label STAGE:x or CYCLE:stage:n) |
 *       AT audio clock pair (a = audio frame, b = boottime ns, c = 1 from AudioRecord.getTimestamp / 0 fallback) |
 *       AE acoustic reference event (a = confidence, b = duration s, label = TYPE|stage|cycle|shape)
 * t_ns is the Android SensorEvent timestamp base (elapsedRealtimeNanos).
 * Legacy kinds, only in traces recorded before 2026-12-07 (no longer recorded; kept so old sessions can be read):
 *       P pressure (a=hPa) | AC accelerometer (a,b,c = m/s² x,y,z, d=|a|)
 */
object TraceKinds {
    const val PRESSURE = "P"; const val MAGNETIC = "M"; const val STEP = "S"; const val WIFI = "W"
    const val MARKER = "K"; const val PHASE = "PH"
    const val ACCEL = "AC"; const val CUE = "CUE"; const val AUDIO_CLOCK = "AT"; const val ACOUSTIC = "AE"
}

object Markers {
    const val ENTRANCE_OPEN = "ENTRANCE_OPEN"
    const val ENTRANCE_CLOSE = "ENTRANCE_CLOSE"
    const val NORMAL_ACTIVITY = "NORMAL_ACTIVITY"
    const val INTERIOR_OPEN = "INTERIOR_OPEN"
    const val INTERIOR_CLOSE = "INTERIOR_CLOSE"
}

data class TraceRow(val tNanos: Long, val kind: String, val a: Double = 0.0, val b: Double = 0.0, val c: Double = 0.0, val d: Double = 0.0, val label: String = "")

class SensorTrace(val metadata: MutableMap<String, String> = linkedMapOf(), val rows: MutableList<TraceRow> = ArrayList()) {
    fun of(kind: String) = rows.filter { it.kind == kind }
    val startNanos get() = rows.firstOrNull()?.tNanos ?: 0L
    val endNanos get() = rows.lastOrNull()?.tNanos ?: 0L
    val durationSec get() = (endNanos - startNanos) / 1e9

    /** Phase label in force at time t (phases are contiguous from each PH row to the next). */
    fun phaseAt(t: Long): String {
        val ph = phaseCache ?: rows.filter { it.kind == TraceKinds.PHASE }.also { phaseCache = it }
        var lo = 0; var hi = ph.size - 1; var ans = -1
        while (lo <= hi) { val mid = (lo + hi) / 2; if (ph[mid].tNanos <= t) { ans = mid; lo = mid + 1 } else hi = mid - 1 }
        return if (ans < 0) "FREE" else ph[ans].label
    }
    private var phaseCache: List<TraceRow>? = null

    fun write(file: File) {
        file.parentFile?.mkdirs()
        file.bufferedWriter().use { w -> writeTo(w) }
    }

    fun writeTo(w: BufferedWriter) {
        w.write("# heardelock_trace v1\n")
        for ((k, v) in metadata) w.write("# $k=${v.replace('\n', ' ')}\n")
        w.write("t_ns,kind,a,b,c,d,label\n")
        for (r in rows) w.write("${r.tNanos},${r.kind},${r.a},${r.b},${r.c},${r.d},${r.label}\n")
    }

    companion object {
        fun parse(lines: Sequence<String>): SensorTrace {
            val tr = SensorTrace()
            for (line in lines) {
                if (line.isBlank()) continue
                if (line.startsWith("#")) {
                    val kv = line.removePrefix("#").trim()
                    val i = kv.indexOf('=')
                    if (i > 0) tr.metadata[kv.substring(0, i)] = kv.substring(i + 1)
                    continue
                }
                if (line.startsWith("t_ns")) continue
                val p = line.split(',')
                if (p.size < 7) continue
                tr.rows += TraceRow(p[0].toLong(), p[1], p[2].toDouble(), p[3].toDouble(), p[4].toDouble(), p[5].toDouble(), p.subList(6, p.size).joinToString(","))
            }
            tr.rows.sortBy { it.tNanos }
            return tr
        }

        fun read(file: File) = file.bufferedReader().useLines { parse(it) }
    }
}
