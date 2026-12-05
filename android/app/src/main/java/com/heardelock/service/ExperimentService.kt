package com.heardelock.service

import android.Manifest
import android.app.Notification
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import com.heardelock.HearDeLockApp
import com.heardelock.R
import com.heardelock.ui.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.distinctUntilChangedBy
import kotlinx.coroutines.launch

/**
 * Foreground service (type microphone) for the door-sensor FEASIBILITY EXPERIMENT only. Started from an explicit
 * tap in the visible app, it records calibration audio + sensors with the phone in a pocket, then stops itself.
 * Completely separate from MonitoringService: monitoring keeps the microphone off until a trigger.
 */
class ExperimentService : Service() {
    private val app get() = application as HearDeLockApp
    private var wakeLock: PowerManager.WakeLock? = null
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val exp = app.experiment
        if (intent?.action == ACTION_STOP) { exp.finish(complete = false); return START_NOT_STICKY }
        if (exp.ui.value.running) return START_NOT_STICKY
        if (app.statusStore.status.value.armed || checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            stopSelf(); return START_NOT_STICKY
        }
        try {
            startForeground(NOTIF_ID, build("Starting…"), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } catch (e: Exception) {
            app.statusStore.log("Experiment service refused: ${e.message}"); stopSelf(); return START_NOT_STICKY
        }
        wakeLock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HearDeLock::experiment")
            .apply { setReferenceCounted(false); acquire(15 * 60 * 1000L) }
        exp.onFinished = { scope.launch { shutdown() } }
        if (!exp.start()) { shutdown(); return START_NOT_STICKY }
        scope.launch {
            exp.ui.distinctUntilChangedBy { Triple(it.stage, it.cycle, it.stageRemainingSec / 5) }.collect { s ->
                if (s.running) runCatching {
                    getSystemService(NotificationManager::class.java).notify(NOTIF_ID,
                        build("${s.stage?.label ?: ""}${if (s.cycle > 0) " — cycle ${s.cycle}" else ""} · ${s.stageRemainingSec} s left"))
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun build(text: String): Notification {
        val stop = PendingIntent.getService(this, 3, Intent(this, ExperimentService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        return NotificationCompat.Builder(this, HearDeLockApp.CH_MONITOR)
            .setSmallIcon(R.drawable.ic_stat_lock)
            .setContentTitle("Calibration experiment — RECORDING audio + sensors")
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText("$text\nCalibration audio stays on this phone (private storage), is not uploaded and is not used for CNN training. You can delete it after the analysis."))
            .setOngoing(true).setOnlyAlertOnce(true)
            .setContentIntent(PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE))
            .addAction(0, "Stop experiment", stop)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    private fun shutdown() {
        wakeLock?.let { if (it.isHeld) it.release() }; wakeLock = null
        stopForeground(STOP_FOREGROUND_REMOVE); stopSelf()
    }

    override fun onDestroy() {
        if (app.experiment.ui.value.running) app.experiment.finish(complete = false)
        wakeLock?.let { if (it.isHeld) it.release() }
        scope.cancel(); super.onDestroy()
    }

    companion object {
        const val NOTIF_ID = 2
        const val ACTION_STOP = "com.heardelock.EXPERIMENT_STOP"
        fun start(ctx: Context) = ctx.startForegroundService(Intent(ctx, ExperimentService::class.java))
        fun stop(ctx: Context) = ctx.startService(Intent(ctx, ExperimentService::class.java).setAction(ACTION_STOP))
    }
}
