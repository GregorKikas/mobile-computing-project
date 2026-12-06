package com.heardelock.service

import android.Manifest
import android.app.Notification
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
import com.heardelock.audio.AudioConfig
import com.heardelock.ui.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Foreground service (type microphone) for ONE user-started Collect recording.
 *
 * Why it exists: Android silences (zero-fills) microphone capture by an app without a microphone foreground service
 * once its screen turns off. On 2026-12-06 this produced 2.8–177 s gaps of exact zeros in 10 of 14 Collect
 * recordings. The Record button starts this service while the app is visible, BEFORE the countdown. That makes
 * the app eligible for while-in-use microphone access, so the capture keeps real audio with the screen off and the
 * phone locked.
 *
 * Lifetime: from the Record tap until manual Stop (in the app or the notification), cancellation or the 180 s limit.
 * Then it stops itself. It is separate from MonitoringService, which stays armed for hours and turns the
 * microphone on only after a door crossing.
 */
class CollectRecordingService : Service() {
    private val app get() = application as HearDeLockApp
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var wakeLock: PowerManager.WakeLock? = null
    private var job: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val collect = app.collect
        if (intent?.action == ACTION_STOP) { collect.requestStop(); return START_NOT_STICKY }
        if (job != null) return START_NOT_STICKY
        val label = collect.currentLabel
        if (label == null) { stopSelf(); return START_NOT_STICKY }             // nothing requested (e.g. a stale intent)
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            collect.fail("Microphone permission not granted — nothing was recorded"); stopSelf(); return START_NOT_STICKY
        }
        try {
            startForeground(NOTIF_ID, build(label), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } catch (e: Exception) {
            // e.g. ForegroundServiceStartNotAllowedException / SecurityException when not started from the visible app
            app.statusStore.log("Collect recording service refused: ${e.javaClass.simpleName}: ${e.message}")
            collect.fail("Android refused the recording service (${e.javaClass.simpleName}) — nothing was recorded")
            stopSelf(); return START_NOT_STICKY
        }
        wakeLock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HearDeLock::collect")
            .apply { setReferenceCounted(false); acquire((AudioConfig.MAX_RECORDING_SECONDS + 30) * 1000L) }
        app.statusStore.log("Collect: microphone foreground service started for '$label'")
        job = scope.launch {
            try { collect.run() } finally { shutdown() }
        }
        return START_NOT_STICKY
    }

    private fun build(label: String): Notification {
        val stop = PendingIntent.getService(this, 11, Intent(this, CollectRecordingService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        val open = PendingIntent.getActivity(this, 10, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val text = "Collect recording '$label' (max ${AudioConfig.MAX_RECORDING_SECONDS} s). It keeps recording with the screen off; " +
            "stop it here or in HearDeLock."
        return NotificationCompat.Builder(this, HearDeLockApp.CH_MONITOR)
            .setSmallIcon(R.drawable.ic_stat_lock)
            .setContentTitle("Microphone RECORDING — data collection")
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(open)
            .addAction(0, "Stop recording", stop)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    private fun shutdown() {
        wakeLock?.let { if (it.isHeld) it.release() }; wakeLock = null
        job = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        if (job != null) app.collect.cancel()                       // destroyed mid-recording: nothing half-written
        wakeLock?.let { if (it.isHeld) it.release() }
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        const val NOTIF_ID = 3
        const val ACTION_START = "com.heardelock.COLLECT_START"
        const val ACTION_STOP = "com.heardelock.COLLECT_STOP"

        /** Only from the visible Collect screen (Record tap), after [com.heardelock.collect.CollectController.request]. */
        fun start(ctx: Context) = ctx.startForegroundService(Intent(ctx, CollectRecordingService::class.java).setAction(ACTION_START))
        fun stop(ctx: Context) = ctx.startService(Intent(ctx, CollectRecordingService::class.java).setAction(ACTION_STOP))
    }
}
