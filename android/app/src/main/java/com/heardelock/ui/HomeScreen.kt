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
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.audio.AudioConfig
import com.heardelock.ml.ModelStatus
import com.heardelock.service.MonitoringService

/** Home: monitoring status and control, readiness, context sensors and the latest result. */
@Composable
fun HomeScreen(onOpen: (AppTab) -> Unit) {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val s by app.statusStore.status.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val wifi by app.wifi.state.collectAsStateWithLifecycle()
    var msg by remember { mutableStateOf<String?>(null) }
    val probe = remember { app.experiment.availability() }
    val expRunning = app.experiment.ui.collectAsStateWithLifecycle().value.running
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
        if (res[Manifest.permission.RECORD_AUDIO] == true || Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)) {
            MonitoringService.start(ctx); msg = null
        } else msg = "Microphone permission is required to start monitoring."
    }
    val modelLoaded = app.classifier.status is ModelStatus.Loaded
    val micGranted = Perms.granted(ctx, Manifest.permission.RECORD_AUDIO)

    ScreenColumn {
        ShadowBanner()

        // ---- monitoring status + main action -------------------------------------------------------------------
        AppCard {
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconBadge(AppIcons.Shield, if (s.armed) Tone.Success else Tone.Neutral, 52.dp)
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(if (s.armed) "Monitoring is on" else "Monitoring is off", style = MaterialTheme.typography.titleLarge)
                    Text(when {
                        s.micRecording -> "Listening for the lock sound…"
                        s.armed -> "Waiting for a doorway crossing. The microphone is off."
                        else -> "Start monitoring before you leave or come home."
                    }, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StatusPill(if (s.armed) "Armed" else "Disarmed", if (s.armed) Tone.Success else Tone.Neutral)
                StatusPill(when { s.micRecording && s.micSilenced -> "Mic silenced by Android"; s.micRecording -> "Mic listening"; else -> "Mic off" },
                    when { s.micRecording && s.micSilenced -> Tone.Error; s.micRecording -> Tone.Warning; else -> Tone.Neutral })
            }
            Spacer(Modifier.height(4.dp))
            if (!s.armed) PrimaryButton("Start monitoring", onClick = {
                val missing = Perms.all.filterNot { Perms.granted(ctx, it) }
                if (missing.isEmpty()) MonitoringService.start(ctx) else launcher.launch(missing.toTypedArray())
            }, enabled = !expRunning, icon = AppIcons.Shield)
            else PrimaryButton("Stop monitoring", onClick = { MonitoringService.stop(ctx) }, icon = AppIcons.Stop, destructive = true)
            if (s.armed) SecondaryButton("I'm arriving home — listen now", onClick = { MonitoringService.arrival(ctx) }, Modifier.fillMaxWidth())
            if (expRunning) BodyNote("The door-sensor calibration is using the microphone. Monitoring can start when it has finished.")
            msg?.let { InfoNote(it, Tone.Error, Icons.Filled.Warning) }
        }

        // ---- readiness -----------------------------------------------------------------------------------------
        val issues = buildList {
            if (!micGranted) add("Allow microphone access (Settings → Permissions).")
            if (!modelLoaded) add("Lock-sound model: ${app.classifier.status.text}. Monitoring cannot check the lock sound.")
            if (!(s.magnetometerAvailable ?: probe.magnetometer)) add("This phone has no doorway magnetic sensor: only Wi-Fi context can start a check.")
            if (settings.homeSsid == null) add("Set your home Wi-Fi in Settings for arrival and departure context.")
        }
        SectionCard("Readiness", icon = if (issues.isEmpty()) Icons.Filled.CheckCircle else Icons.Filled.Info) {
            if (issues.isEmpty()) InfoNote("Ready. A doorway crossing switches the microphone on for up to 3 minutes to listen for the lock sound.",
                Tone.Success, Icons.Filled.CheckCircle)
            else issues.forEach { InfoNote(it, Tone.Warning, Icons.Filled.Warning) }
            ListRow("Lock-sound model", if (modelLoaded) "Ready (on-device, INT8)" else app.classifier.status.text, AppIcons.Chip,
                if (modelLoaded) Tone.Success else Tone.Error)
            ListRow("Doorway magnetic sensor", (if (s.armed) s.strategy else settings.strategy).label, AppIcons.Door,
                trailing = { StatusPill(if (settings.frameCalibrated) "Calibrated" else "Default", if (settings.frameCalibrated) Tone.Success else Tone.Warning) })
            if (s.strategyNote.isNotEmpty()) BodyNote(s.strategyNote)
            ListRow("Home Wi-Fi", when {
                settings.homeSsid == null -> "Not set up"
                wifi.isHome == true -> "Connected to ${wifi.ssid}" + (wifi.rssi?.let { " · $it dBm" } ?: "")
                wifi.connected && wifi.isHome == null -> "Connected (network name hidden)"
                wifi.connected -> "Away — connected to ${wifi.ssid}"
                else -> "Not connected"
            }, AppIcons.Wifi, if (wifi.isHome == true) Tone.Success else Tone.Neutral)
            if (!settings.frameCalibrated) SecondaryButton("Calibrate the door sensor for your door", onClick = { onOpen(AppTab.DOOR_SENSOR) }, Modifier.fillMaxWidth())
        }

        // ---- latest result -------------------------------------------------------------------------------------
        SectionCard("Latest event", icon = AppIcons.History) {
            if (s.lastEventTitle == null && s.lastPrediction == null) BodyNote("No events yet in this session. Past events are in History.")
            s.lastEventTitle?.let { ListRow(it, fmtFriendly(s.lastEventWallMs)) }
            s.lastPrediction?.let { p ->
                ListRow("Last sound: " + (if (p.label == AudioConfig.LOCK) "lock sound" else "other sound"),
                    "Lock-sound confidence %.0f %% · ${fmtFriendly(s.lastPredictionWallMs)}".format(p.probabilities[AudioConfig.LOCK]?.times(100) ?: 0f))
            }
            QuietButton("Open history", onClick = { onOpen(AppTab.HISTORY) })
        }

        // ---- optional walking context (secondary) --------------------------------------------------------------
        AppCard(contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 16.dp, vertical = 6.dp)) { ListRow("Walking", when {
            !s.armed -> if (!probe.stepDetector) "No step sensor on this phone" else if (!probe.stepPermission) "Off — Physical activity permission not granted" else "Shown while monitoring"
            s.stepAvailable != true -> "Not available"
            s.walking == true -> "Walking"
            else -> "Standing still"
        }, AppIcons.Walk, Tone.Neutral) }

        // ---- technical details (collapsed) ---------------------------------------------------------------------
        ExpandableCard("Monitoring details", "Service, microphone and detector state") {
            StatusRow("Foreground service", if (s.serviceRunning) "running (${s.serviceTypes})" else "not running")
            StatusRow("Microphone", when { s.micRecording && s.micSilenced -> "RECORDING — SILENCED BY ANDROID"; s.micRecording -> "recording"; else -> "off" })
            if (s.micRecording || s.micReason != null) StatusRow("Microphone reason", s.micReason ?: "—")
            StatusRow("Sound classifier", when { s.classifierRunning -> "running"; s.micRecording -> "not running — ${s.modelStatus}"; else -> "idle" })
            StatusRow("Door event state", if (s.armed) s.doorState.name else "— (not armed)")
            s.episode?.let { StatusRow("Listening period", it) }
            StatusRow("Doorway magnetic sensor", if (s.magnetometerAvailable ?: probe.magnetometer) "available" + (s.magneticUt?.let { " · %.1f µT".format(it) } ?: "") else "not available")
            StatusRow("Dip detector", if (settings.frameCalibrated) "calibrated (dip ≥ %.1f µT, direction step %+.2f µT)".format(settings.frame.dipThresholdUt, settings.frame.directionThresholdUt)
                else "default settings (not calibrated for this door)")
            StatusRow("Level-change detector", "fixed settings (not calibrated)")
            StatusRow("Model", app.classifier.status.text)
        }
        BodyNote("HearDeLock checks for the lock's sound. It does not confirm that the bolt physically engaged.")
    }
}
