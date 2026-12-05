package com.heardelock.ui

import android.content.Intent
import android.net.Uri
import android.provider.Settings as AndroidSettings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.heardelock.HearDeLockApp
import com.heardelock.data.SensorStrategy
import com.heardelock.service.MonitoringService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Screen 6: settings. */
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
    val scope = rememberCoroutineScope()
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { permTick++ }

    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(8.dp))
        Text("Settings", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)

        SectionCard("Home Wi-Fi") {
            StatusRow("Current network", if (wifi.connected) (wifi.ssid ?: "connected (name hidden — grant precise location & enable location)") else "not connected")
            StatusRow("Configured home", settings.homeSsid ?: "not set")
            OutlinedTextField(ssid, { ssid = it }, label = { Text("Home network name (SSID)") }, singleLine = true)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(onClick = { app.settings.setHomeSsid(ssid); app.wifi.refresh() }) { Text("Save") }
                OutlinedButton(enabled = wifi.ssid != null, onClick = { ssid = wifi.ssid!!; app.settings.setHomeSsid(wifi.ssid); app.wifi.refresh() }) { Text("Use current network") }
                OutlinedButton(onClick = { ssid = ""; app.settings.setHomeSsid(null); app.wifi.refresh() }) { Text("Clear") }
            }
            Text("Only the connected network is read (no scanning). Wi-Fi is context, never proof of a door event.", style = MaterialTheme.typography.bodySmall)
        }
        SectionCard("Door sensor strategy") {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                SensorStrategy.entries.forEach { st -> FilterChip(settings.strategy == st, { app.settings.setStrategy(st) }, { Text(st.label) }) }
            }
            StatusRow("Barometer", if (settings.baroCalibrated) "calibrated: rate ≥ %.3f hPa/s or Δ ≥ %.3f hPa".format(settings.baro.onsetRateHpaPerS, settings.baro.onsetDeltaHpa) else "default thresholds (not calibrated)")
            StatusRow("Magnetometer", if (settings.magCalibrated) "calibrated: %.1f µT".format(settings.mag.thresholdUt) else "default threshold (not calibrated)")
            OutlinedButton(onClick = { app.settings.resetCalibration() }) { Text("Reset calibration") }
            Text("Recalibrate on the Door sensor tab. Strategy changes apply the next time monitoring starts.", style = MaterialTheme.typography.bodySmall)
        }
        SectionCard("Phone position (data collection metadata)") {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("hand", "pocket", "bag").forEach { p -> FilterChip(settings.phonePosition == p, { app.settings.setPhonePosition(p) }, { Text(p) }) }
            }
        }
        SectionCard("Permissions") {
            @Suppress("UNUSED_EXPRESSION") permTick
            Perms.all.forEach { p -> StatusRow(if (Perms.granted(ctx, p)) "granted" else "missing", Perms.descriptions[p] ?: p) }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(onClick = { launcher.launch(Perms.all) }) { Text("Request permissions") }
                OutlinedButton(onClick = {
                    ctx.startActivity(Intent(AndroidSettings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:${ctx.packageName}")))
                }) { Text("Open app settings") }
            }
        }
        SectionCard("Model") {
            StatusRow("Status", app.classifier.status.text)
            StatusRow("Classes", app.classifier.labels.joinToString())
            StatusRow("Input", "[1, 98, 64, 1] log-mel (1 s, 64 bands, 25 ms / 10 ms)")
        }
        SectionCard("Dataset") {
            StatusRow("Clips", "${app.dataset.clips.value.size}")
            StatusRow("Folder", "Android/data/com.heardelock/files/dataset")
            Button(onClick = {
                scope.launch {
                    val zip = withContext(Dispatchers.IO) { app.dataset.exportZip() }
                    msg = "Exported ${zip.name}"; shareFile(ctx, zip, "application/zip")
                }
            }, enabled = app.dataset.clips.value.isNotEmpty()) { Text("Export dataset ZIP") }
        }
        SectionCard("Monitoring") {
            StatusRow("State", if (status.armed) "armed" else "disarmed")
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(onClick = { MonitoringService.start(ctx) }, enabled = !status.armed && Perms.granted(ctx, android.Manifest.permission.RECORD_AUDIO)) { Text("Start") }
                OutlinedButton(onClick = { MonitoringService.stop(ctx) }, enabled = status.armed) { Text("Stop") }
            }
        }
        msg?.let { Text(it) }
        Spacer(Modifier.height(24.dp))
    }
}
