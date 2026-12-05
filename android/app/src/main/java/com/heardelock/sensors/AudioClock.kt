package com.heardelock.sensors

/**
 * Maps audio sample index -> boottime nanoseconds (the SensorEvent.timestamp clock).
 * Fitted by least squares over all (framePosition, bootNanos) pairs from AudioRecord.getTimestamp
 * (TIMEBASE_BOOTTIME), which also absorbs audio-clock vs system-clock drift. If only read-completion
 * fallback pairs exist, those are used and [quality] says so (they lag by the input buffer latency).
 */
class AudioClock(val offsetNs: Double, val nsPerSample: Double, val quality: String, val residualMs: Double, val pairs: Int) {
    fun toBootNanos(sample: Long): Long = (offsetNs + nsPerSample * sample).toLong()
    val effectiveSampleRate get() = 1e9 / nsPerSample

    companion object {
        /** rows: TraceKinds.AUDIO_CLOCK rows (a = frame, b = boot ns, c = 1 if from getTimestamp). */
        fun fit(rows: List<TraceRow>, nominalRate: Int = 16_000): AudioClock? {
            val good = rows.filter { it.c == 1.0 }
            val use = if (good.size >= 3) good else rows
            if (use.isEmpty()) return null
            val quality = if (good.size >= 3) "AudioRecord.getTimestamp(BOOTTIME), ${good.size} pairs"
                          else "FALLBACK read-completion time (late by buffer latency, ~tens of ms)"
            val n = use.size
            if (n < 2) return AudioClock(use[0].b - use[0].a * 1e9 / nominalRate, 1e9 / nominalRate, quality, Double.NaN, n)
            val x0 = use[0].a; val y0 = use[0].b
            var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
            for (r in use) { val x = r.a - x0; val y = r.b - y0; sx += x; sy += y; sxx += x * x; sxy += x * y }
            val den = n * sxx - sx * sx
            var slope = if (den > 0) (n * sxy - sx * sy) / den else 1e9 / nominalRate
            // Guard against nonsense fits (e.g. stalled timestamps): accept only ±1 % of nominal.
            if (slope !in (1e9 / nominalRate) * 0.99..(1e9 / nominalRate) * 1.01) slope = 1e9 / nominalRate
            val icept = (sy - slope * sx) / n
            val offset = y0 + icept - slope * x0
            var res = 0.0
            for (r in use) { val e = r.b - (offset + slope * r.a); res += e * e }
            return AudioClock(offset, slope, quality, Math.sqrt(res / n) / 1e6, n)
        }
    }
}
