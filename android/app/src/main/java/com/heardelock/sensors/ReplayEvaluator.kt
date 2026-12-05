package com.heardelock.sensors

/**
 * Replays a recorded trace through the same detectors the service uses and compares configurations:
 *  A barometer only | B magnetometer only | C barometer + Wi-Fi context | D magnetometer + motion context
 * Ground truth: ENTRANCE_OPEN markers. A trigger matches if it lies within [-3 s, +5 s] of a marker.
 * Latency is trigger time minus marker time (markers are tapped by hand, so they carry ~0.5 s jitter).
 */
object ReplayEvaluator {
    data class ConfigResult(
        val name: String, val available: Boolean,
        val entranceEvents: Int, val detected: Int, val missed: Int,
        val falseActivations: Int, val interiorDoorActivations: Int, val falsePerHour: Double,
        val medianLatencySec: Double?, val micActivationLatencySec: Double?,
    )

    private const val PRE = 3_000_000_000L
    private const val POST = 5_000_000_000L

    fun evaluate(
        trace: SensorTrace,
        baro: BarometerDoorDetector.Params = BarometerDoorDetector.Params(),
        mag: MagneticDoorDetector.Params = MagneticDoorDetector.Params(),
        micStartLatencyMs: Double? = null,
    ): List<ConfigResult> {
        val baroEvents = run(trace, TraceKinds.PRESSURE) { BarometerDoorDetector(baro) }
        val magEvents = run(trace, TraceKinds.MAGNETIC) { MagneticDoorDetector(mag) }
        val hasP = trace.rows.any { it.kind == TraceKinds.PRESSURE }
        val hasM = trace.rows.any { it.kind == TraceKinds.MAGNETIC }

        val a = onsets(baroEvents)
        val b = onsets(magEvents)
        // C: when Wi-Fi says we are definitely away (not connected for > 3 min), require a confirmed opening
        // (Wi-Fi never suppresses a clearly detected event, it only demands stronger evidence).
        val wifi = trace.of(TraceKinds.WIFI)
        val confirmed = baroEvents.filter { it.type == DoorSensorEventType.DOOR_OPENING_CONFIRMED }.map { it.tNanos }
        val c = a.mapNotNull { t ->
            val w = wifi.lastOrNull { it.tNanos <= t }
            val awayLong = w != null && w.a == 0.0 && t - w.tNanos > 180_000_000_000L
            if (!awayLong) t else confirmed.firstOrNull { it in t..(t + 3_000_000_000L) }
        }
        // D: magnetic onset accepted only with a step in the previous 10 s or next 2 s.
        val steps = trace.of(TraceKinds.STEP).map { it.tNanos }
        val d = b.filter { t -> steps.any { it in (t - 10_000_000_000L)..(t + 2_000_000_000L) } }

        return listOf(
            score("A Barometer only", hasP, a, trace, micStartLatencyMs),
            score("B Magnetometer only", hasM, b, trace, micStartLatencyMs),
            score("C Barometer + Wi-Fi", hasP, c, trace, micStartLatencyMs),
            score("D Magnetometer + motion", hasM && steps.isNotEmpty(), d, trace, micStartLatencyMs),
        )
    }

    private fun run(trace: SensorTrace, kind: String, make: () -> DoorEventDetector): List<DoorSensorEvent> {
        val det = make()
        return trace.rows.filter { it.kind == kind }.flatMap { r ->
            det.onSample(r.tNanos, floatArrayOf(r.a.toFloat(), r.b.toFloat(), r.c.toFloat()))
        }
    }

    private fun onsets(ev: List<DoorSensorEvent>) = ev.filter { it.type == DoorSensorEventType.POSSIBLE_DOOR_OPENING }.map { it.tNanos }

    private fun score(name: String, available: Boolean, triggers: List<Long>, trace: SensorTrace, micMs: Double?): ConfigResult {
        val markers = trace.of(TraceKinds.MARKER)
        val gt = markers.filter { it.label == Markers.ENTRANCE_OPEN }.map { it.tNanos }
        val closes = markers.filter { it.label == Markers.ENTRANCE_CLOSE }.map { it.tNanos }
        val interior = markers.filter { it.label == Markers.INTERIOR_OPEN || it.label == Markers.INTERIOR_CLOSE }.map { it.tNanos }
        val used = HashSet<Long>()
        val latencies = ArrayList<Double>()
        for (g in gt) {
            val hit = triggers.firstOrNull { it !in used && it in (g - PRE)..(g + POST) } ?: continue
            used += hit; latencies += (hit - g) / 1e9
        }
        // Triggers during the same entrance cycle (between opening and closing + 5 s) are not false activations.
        val rest = triggers.filter { it !in used }.filterNot { t ->
            gt.any { g -> val c = closes.firstOrNull { it >= g } ?: (g + 30_000_000_000L); t in g..(c + POST) }
        }
        val interiorHits = rest.count { t -> interior.any { t in (it - PRE)..(it + POST) } }
        val hours = trace.durationSec / 3600.0
        val med = latencies.sorted().let { if (it.isEmpty()) null else it[it.size / 2] }
        return ConfigResult(
            name, available, gt.size, latencies.size, gt.size - latencies.size, rest.size, interiorHits,
            if (hours > 0) rest.size / hours else 0.0, med, med?.let { m -> micMs?.let { m + it / 1000.0 } },
        )
    }

    fun toMarkdown(results: List<ConfigResult>): String = buildString {
        appendLine("| Config | Entrance events | Detected | Missed | False activations | (of which interior doors) | False/h | Median latency (s) | Mic activation latency (s) |")
        appendLine("|---|---|---|---|---|---|---|---|---|")
        for (r in results) {
            if (!r.available) { appendLine("| ${r.name} | sensor/data not available in trace | | | | | | | |"); continue }
            appendLine("| ${r.name} | ${r.entranceEvents} | ${r.detected} | ${r.missed} | ${r.falseActivations} | ${r.interiorDoorActivations} | %.1f | ${r.medianLatencySec?.let { "%.2f".format(it) } ?: "-"} | ${r.micActivationLatencySec?.let { "%.2f".format(it) } ?: "-"} |".format(r.falsePerHour))
        }
    }
}
