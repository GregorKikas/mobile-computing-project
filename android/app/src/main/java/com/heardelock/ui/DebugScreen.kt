package com.heardelock.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.ml.ModelStatus
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Screen 5: debug and evaluation. */
@Composable
fun DebugScreen() {
    val app = HearDeLockApp.instance
    val s by app.statusStore.status.collectAsStateWithLifecycle()
    val log by app.statusStore.log.collectAsStateWithLifecycle()
    val p by app.statusStore.pressureSeries.data.collectAsStateWithLifecycle()
    val m by app.statusStore.magneticSeries.data.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    var bench by remember { mutableStateOf<String?>(null) }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Debug & Evaluation", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        if (!s.armed) Text("Graphs and live states fill in while monitoring is armed.", style = MaterialTheme.typography.bodySmall)
        SectionCard("Service & states") {
            StatusRow("Foreground service", if (s.serviceRunning) "running (${s.serviceTypes})" else "stopped")
            StatusRow("Door-event state", s.doorState.name)
            StatusRow("Detector state", "${s.detectorState} ${s.detectorFeatures}")
            StatusRow("Microphone", if (s.micRecording) "RECORDING (${s.micSource})" else "off", if (s.micRecording) Color(0xFFC62828) else null)
            StatusRow("Mic reason", s.micReason ?: "—")
            StatusRow("Mic start latency", s.micStartLatencyMs?.let { "%.0f ms".format(it) } ?: (app.settings.current.measuredMicStartMs?.let { "%.0f ms (last measured)".format(it) } ?: "—"))
            StatusRow("Audio level", s.audioLevelDb?.let { "%.1f dBFS (floor %.1f)".format(it, s.audioFloorDb ?: 0.0) } ?: "—")
            StatusRow("Onsets", "${s.onsetCount}")
            StatusRow("Classifier", if (s.classifierRunning) "running" else "not running")
            StatusRow("Model", app.classifier.status.text)
        }
        SectionCard("Context") {
            StatusRow("Wi-Fi", "${if (s.wifi.connected) "connected" else "disconnected"} · ssid=${s.wifi.ssid ?: "?"} · home=${s.wifi.isHome ?: "unknown"} · rssi=${s.wifi.rssi ?: "-"}")
            if (s.wifi.note.isNotEmpty()) StatusRow("Wi-Fi note", s.wifi.note)
            StatusRow("Walking", when (s.walking) { true -> "walking"; false -> "stationary"; null -> "unknown" })
            StatusRow("Sensors", "baro ${s.barometerAvailable ?: "?"} · mag ${s.magnetometerAvailable ?: "?"} · step ${s.stepAvailable ?: "?"}")
            StatusRow("Sample rates", "pressure %.1f Hz · magnetic %.1f Hz".format(s.pressureRateHz, s.magneticRateHz))
        }
        SectionCard("Classification probabilities (last window)") {
            s.lastPrediction?.let { ProbabilityBars(it.probabilities); Text("Inference %.2f ms".format(it.latencyMs), style = MaterialTheme.typography.bodySmall) }
                ?: Text(if (app.classifier.status is ModelStatus.Loaded) "No window classified yet" else "MODEL NOT AVAILABLE — no predictions are shown or simulated.")
        }
        SectionCard("Pressure (hPa)") { LineChart(p.takeLast(600), unit = "hPa") }
        if (m.isNotEmpty()) SectionCard("Magnetic |B| (µT)") { LineChart(m.takeLast(600), unit = "µT", color = Color(0xFF8E24AA)) }
        SectionCard("On-device inference benchmark") {
            Button(enabled = app.classifier.status is ModelStatus.Loaded, onClick = {
                scope.launch {
                    bench = "Running 1000 inferences…"
                    val lat = withContext(Dispatchers.Default) { app.classifier.benchmark(1000) }
                    bench = lat?.sorted()?.let { l -> "n=%d  median %.2f ms  p95 %.2f ms  mean %.2f ms  (${app.classifier.status.text})".format(l.size, l[l.size / 2], l[(l.size * 0.95).toInt()], l.average()) }
                        ?: "No model loaded"
                }
            }) { Text("Run 1000-inference benchmark") }
            bench?.let { Mono(it) }
        }
        SectionCard("Diagnostic event log") { log.take(120).forEach { Mono(it, 10) } }
        Spacer(Modifier.height(24.dp))
    }
}
