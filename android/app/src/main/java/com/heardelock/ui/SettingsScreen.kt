package com.heardelock.ui

import android.content.Intent
import android.net.Uri
import android.provider.Settings as AndroidSettings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Notifications
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.data.PhonePosition
import com.heardelock.service.MonitoringService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

/** Settings: home Wi-Fi, door sensor, recordings, permissions & notifications, model, monitoring and app information. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SettingsScreen() {
    val ctx = LocalContext.current
    val app = HearDeLockApp.instance
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val wifi by app.wifi.state.collectAsStateWithLifecycle()
    val status by app.statusStore.status.collectAsStateWithLifecycle()
    var ssid by remember { mutableStateOf(settings.homeSsid ?: "") }
    var permTick by remember { mutableIntStateOf(0) }
    var msg by remember { mutableStateOf<String?>(null) }
    var confirmReset by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { permTick++ }

    ScreenColumn {
        SectionCard("Home Wi-Fi", subtitle = "Tells the app whether you are at home (context for leaving and arriving)", icon = AppIcons.Wifi) {
            StatusRow("Current network", if (wifi.connected) (wifi.ssid ?: "connected (name hidden — allow precise location and turn location on)") else "not connected")
            StatusRow("Home network", settings.homeSsid ?: "not set")
            OutlinedTextField(ssid, { ssid = it }, Modifier.fillMaxWidth(), label = { Text("Home network name (SSID)") }, singleLine = true, shape = MaterialTheme.shapes.small)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SecondaryButton("Save", onClick = { app.settings.setHomeSsid(ssid); app.wifi.refresh() })
                SecondaryButton("Use current network", enabled = wifi.ssid != null, onClick = { ssid = wifi.ssid!!; app.settings.setHomeSsid(wifi.ssid); app.wifi.refresh() })
                QuietButton("Clear", onClick = { ssid = ""; app.settings.setHomeSsid(null); app.wifi.refresh() })
            }
            BodyNote("Only the connected network is read (no scanning). Wi-Fi is context, never proof of a door event.")
        }

        SectionCard("Door sensor", subtitle = settings.strategy.label, icon = AppIcons.Door,
            trailing = { StatusPill(if (settings.frameCalibrated) "Calibrated" else "Default", if (settings.frameCalibrated) Tone.Success else Tone.Warning) }) {
            SubHeading("Magnetic dip — " + if (settings.frameCalibrated) "calibrated for this door" else "default settings (not calibrated)")
            StatusRow("Magnetic dip sensitivity", "%.1f µT".format(Locale.US, settings.frame.dipThresholdUt))
            StatusRow("Direction threshold", "%+.2f µT".format(Locale.US, settings.frame.directionThresholdUt))
            SubHeading("Lasting magnetic field change — fixed")
            com.heardelock.sensors.CombinedCrossingDetector.FROZEN_STEP_PARAMS.let { f ->
                StatusRow("Dip / change / recovery", "%.0f / %.0f / %.0f µT".format(Locale.US, f.dipMinUt, f.stepMinUt, f.reboundMinUt))
                StatusRow("Direction margin", "%.1f µT (same on every phone)".format(Locale.US, f.directionMarginUt))
            }
            BodyNote("Calibrate the magnetic dip on the Door sensor tab (applied only when you press Apply there). Changes apply the next time monitoring starts.")
            QuietButton("Reset calibration", onClick = { confirmReset = true }, color = toneColor(Tone.Error))
        }

        SectionCard("Recordings", subtitle = "Preferences for the Collect tab", icon = AppIcons.Mic) {
            SubHeading("Phone position")
            ChoiceChips(PhonePosition.SELECTABLE.map { it to it.replaceFirstChar { c -> c.uppercase() } }, settings.phonePosition, { app.settings.setPhonePosition(it) })
            CardDivider()
            StatusRow("Recordings on this phone", "${app.dataset.clips.value.size}")
            StatusRow("Folder", "Android/data/com.heardelock/files/dataset")
            SecondaryButton("Export recordings (ZIP)", icon = AppIcons.Export, enabled = app.dataset.clips.value.isNotEmpty(), onClick = {
                scope.launch {
                    val zip = withContext(Dispatchers.IO) { app.dataset.exportZip() }
                    msg = "Exported ${zip.name}"; shareFile(ctx, zip, "application/zip")
                }
            })
        }

        SectionCard("Permissions & notifications", icon = Icons.Filled.Notifications) {
            @Suppress("UNUSED_EXPRESSION") permTick
            Perms.all.forEach { p ->
                val ok = Perms.granted(ctx, p)
                ListRow(Perms.titles[p] ?: p, Perms.descriptions[p]?.substringAfter(" — ")?.substringAfter("(")?.removeSuffix(")") ?: p,
                    trailing = { StatusPill(if (ok) "Allowed" else "Not allowed", if (ok) Tone.Success else Tone.Warning) })
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SecondaryButton("Request permissions", onClick = { launcher.launch(Perms.all) })
                SecondaryButton("App settings", onClick = {
                    ctx.startActivity(Intent(AndroidSettings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:${ctx.packageName}")))
                })
                SecondaryButton("Notification settings", onClick = {
                    ctx.startActivity(Intent(AndroidSettings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(AndroidSettings.EXTRA_APP_PACKAGE, ctx.packageName))
                })
            }
        }

        SectionCard("Lock-sound model", icon = AppIcons.Chip) {
            StatusRow("Status", app.classifier.status.text)
            StatusRow("Sounds", app.classifier.labels.joinToString { if (it == "lock") "lock sound (lock)" else if (it == "not_lock") "other sound (not_lock)" else it })
            StatusRow("Input", "[1, 98, 64, 1] log-mel (1 s, 64 bands, 25 ms / 10 ms)")
        }

        SectionCard("Monitoring", icon = AppIcons.Shield, trailing = { StatusPill(if (status.armed) "On" else "Off", if (status.armed) Tone.Success else Tone.Neutral) }) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SecondaryButton("Start", onClick = { MonitoringService.start(ctx) }, enabled = !status.armed && Perms.granted(ctx, android.Manifest.permission.RECORD_AUDIO))
                SecondaryButton("Stop", onClick = { MonitoringService.stop(ctx) }, enabled = status.armed)
            }
        }

        SectionCard("About", icon = Icons.Filled.Info) {
            StatusRow("App", "HearDeLock ${com.heardelock.BuildConfig.VERSION_NAME}")
            ListRow("Privacy", "Audio is processed on this phone. Monitoring never stores audio; only Collect and calibration save recordings, and only when you start them.",
                Icons.Filled.Lock, Tone.Neutral)
            BodyNote("HearDeLock checks for the lock's sound. It does not confirm that the bolt physically engaged.")
        }
        msg?.let { InfoNote(it, Tone.Info) }
    }

    if (confirmReset) AlertDialog(onDismissRequest = { confirmReset = false }, title = { Text("Reset the door-sensor calibration?") },
        text = { Text("The magnetic dip goes back to the default settings (8.0 µT / +1.80 µT) until you calibrate again on the Door sensor tab.") },
        confirmButton = { TextButton(onClick = { app.settings.resetCalibration(); confirmReset = false }) { Text("Reset") } },
        dismissButton = { TextButton(onClick = { confirmReset = false }) { Text("Cancel") } })
}
