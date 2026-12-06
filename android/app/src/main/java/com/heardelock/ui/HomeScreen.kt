package com.heardelock.ui

import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.service.MonitoringService

@Composable
fun HomeScreen(onOpenTab: (Int) -> Unit) {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val s by app.statusStore.status.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    var msg by remember { mutableStateOf<String?>(null) }
    val probe = remember { app.experiment.availability() }
    val expRunning = app.experiment.ui.collectAsStateWithLifecycle().value.running
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
        if (res[Manifest.permission.RECORD_AUDIO] == true || Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) {
            MonitoringService.start(ctx); msg = null
        } else msg = "Microphone permission is required to arm monitoring."
    }
    val red = Color(0xFFC62828); val green = Color(0xFF2E7D32)

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        ShadowBanner()
        Spacer(Modifier.height(8.dp))
        Text("HearDeLock", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
        Text("Context-triggered lock-sound check. Detects the lock's SOUND — not whether the bolt physically engaged.",
            style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = {
                val missing = Perms.all.filterNot { Perms.granted(ctx, it) }
                if (missing.isEmpty()) MonitoringService.start(ctx) else launcher.launch(missing.toTypedArray())
            }, enabled = !s.armed && !expRunning) { Text("Start Monitoring") }
            OutlinedButton(onClick = { MonitoringService.stop(ctx) }, enabled = s.armed) { Text("Stop Monitoring") }
        }
        if (s.armed) OutlinedButton(onClick = { MonitoringService.arrival(ctx) }) { Text("Monitor arrival now (manual fallback)") }
        msg?.let { Text(it, color = red) }

        SectionCard("Monitoring") {
            StatusRow("Monitoring", if (s.armed) "ARMED" else "DISARMED", if (s.armed) green else null)
            StatusRow("Foreground service", if (s.serviceRunning) "running (${s.serviceTypes})" else "not running")
            StatusRow("Microphone", when { s.micRecording && s.micSilenced -> "RECORDING — SILENCED BY ANDROID"; s.micRecording -> "RECORDING"; else -> "off" },
                if (s.micRecording) red else null)
            if (s.micRecording || s.micReason != null) StatusRow("Mic reason", s.micReason ?: "—")
            StatusRow("Audio classifier", when {
                s.classifierRunning -> "running"
                s.micRecording -> "not running — ${s.modelStatus}"
                else -> "idle"
            })
            StatusRow("Door-event state", if (s.armed) s.doorState.name else "— (not armed)")
            s.episode?.let { StatusRow("Episode", it) }
        }
        ShadowModeCard()
        SectionCard("Sensors & context") {
            StatusRow("Strategy", (if (s.armed) s.strategy else settings.strategy).label)
            if (s.strategyNote.isNotEmpty()) StatusRow("Note", s.strategyNote)
            StatusRow("Barometer", avail(s.barometerAvailable ?: probe.barometer) + (s.pressureHpa?.let { " · %.2f hPa".format(it) } ?: ""))
            StatusRow("Magnetometer", avail(s.magnetometerAvailable ?: probe.magnetometer) + (s.magneticUt?.let { " · %.1f µT".format(it) } ?: ""))
            StatusRow("Home Wi-Fi", when {
                settings.homeSsid == null -> "not configured"
                s.wifi.isHome == true -> "connected (${s.wifi.ssid}, ${s.wifi.rssi ?: "?"} dBm)"
                s.wifi.connected && s.wifi.isHome == null -> "connected, network name unknown"
                s.wifi.connected -> "other network (${s.wifi.ssid})"
                else -> "not connected"
            })
            StatusRow("Motion", when {
                !s.armed -> if (!probe.stepDetector) "step detector not available" else if (!probe.stepPermission) "step detector needs permission" else "— (not armed)"
                s.walking == true -> "walking"
                s.stepAvailable == true -> "stationary"
                else -> "step detector unavailable"
            })
        }
        SectionCard("Last detection") {
            StatusRow("Last sound", s.lastPrediction?.let { "${it.label} (%.0f %%)".format(it.confidence * 100) } ?: "—")
            StatusRow("Sound time", fmtTime(s.lastPredictionWallMs))
            StatusRow("Last event", s.lastEventTitle ?: "—")
            StatusRow("Event time", fmtTime(s.lastEventWallMs))
            StatusRow("Model", app.classifier.status.text)
        }
        if (!settings.baroCalibrated && !settings.magCalibrated) {
            OutlinedButton(onClick = { onOpenTab(1) }) { Text("Run the door-sensor feasibility test first") }
        }
        Spacer(Modifier.height(24.dp))
    }
}

private fun avail(b: Boolean?) = when (b) { true -> "available"; false -> "not available"; null -> "—" }
