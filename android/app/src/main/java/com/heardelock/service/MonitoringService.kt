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
import com.heardelock.events.LoggedEvent
import com.heardelock.events.LoggedEventType
import com.heardelock.ui.MainActivity

/**
 * Microphone-capable foreground service. It is only started from an explicit user action in the
 * visible app (Android 14+ requires the microphone FGS type to start while the app is in use).
 * Being "armed" does NOT mean recording: AudioRecord runs only while a trigger is active, and the
 * notification states which is the case.
 */
class MonitoringService : Service() {
    private var engine: MonitoringEngine? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private val app get() = application as HearDeLockApp

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> { shutdown(); return START_NOT_STICKY }
            ACTION_ARRIVAL -> { engine?.manualArrival(); return START_NOT_STICKY }
            // Experimental shadow logging off (shadow-only setting; production settings untouched)
            ACTION_STOP_SHADOW -> { app.settings.setShadowEnabled(false); return START_NOT_STICKY }
        }
        if (engine != null) return START_NOT_STICKY
        if (app.experiment.ui.value.running) {
            app.statusStore.log("Cannot arm while the feasibility experiment is recording"); stopSelf(); return START_NOT_STICKY
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            app.statusStore.log("Cannot arm: RECORD_AUDIO not granted"); stopSelf(); return START_NOT_STICKY
        }
        val hasLocation = checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        var types = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
        if (hasLocation) types = types or ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
        val typeText = if (hasLocation) "microphone|location" else "microphone"
        try {
            startForeground(NOTIF_ID, buildNotification(app.statusStore.status.value.copy(armed = true)), types)
        } catch (e: Exception) {
            // e.g. ForegroundServiceStartNotAllowedException / SecurityException when not started from the foreground
            app.statusStore.log("Foreground service start refused: ${e.javaClass.simpleName}: ${e.message}")
            stopSelf(); return START_NOT_STICKY
        }
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HearDeLock::sensors").apply { setReferenceCounted(false); acquire(12 * 60 * 60 * 1000L) }
        engine = MonitoringEngine(app, ::onEvent) { status -> updateNotification(status) }.also { it.start(typeText) }
        return START_NOT_STICKY
    }

    private fun onEvent(e: LoggedEvent) {
        val nm = getSystemService(NotificationManager::class.java)
        val important = e.type.alert || e.type == LoggedEventType.DEPARTURE_NOT_VERIFIED || e.type == LoggedEventType.ARRIVAL_NOT_VERIFIED ||
            e.type == LoggedEventType.LOCK_SOUND_DETECTED || e.type == LoggedEventType.VERIFICATION_UNAVAILABLE
        if (!important) return
        val n = NotificationCompat.Builder(this, if (e.type.alert) HearDeLockApp.CH_ALERT else HearDeLockApp.CH_MONITOR)
            .setSmallIcon(R.drawable.ic_stat_lock)
            .setContentTitle(e.type.title)
            .setContentText(e.detail)
            .setStyle(NotificationCompat.BigTextStyle().bigText(e.detail))
            .setContentIntent(openApp())
            .setPriority(if (e.type.alert) NotificationCompat.PRIORITY_HIGH else NotificationCompat.PRIORITY_DEFAULT)
            .setAutoCancel(true)
            .build()
        runCatching { nm.notify((System.currentTimeMillis() % 100000).toInt() + 10, n) }
    }

    private fun updateNotification(s: MonitoringStatus) {
        runCatching { getSystemService(NotificationManager::class.java).notify(NOTIF_ID, buildNotification(s)) }
    }

    private fun openApp() = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)

    private fun buildNotification(s: MonitoringStatus): Notification {
        val title = if (s.micRecording) "Microphone RECORDING — listening for door sounds" else "Armed — microphone off"
        val text = (if (s.micRecording) "Reason: ${s.micReason ?: "-"}" else "Waiting for a door trigger (${s.strategy.label})") +
            if (s.shadowActive) " · EXPERIMENTAL shadow logging ON (log only)" else ""
        val stop = PendingIntent.getService(this, 1, Intent(this, MonitoringService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        val arrival = PendingIntent.getService(this, 2, Intent(this, MonitoringService::class.java).setAction(ACTION_ARRIVAL), PendingIntent.FLAG_IMMUTABLE)
        val b = NotificationCompat.Builder(this, HearDeLockApp.CH_MONITOR)
            .setSmallIcon(R.drawable.ic_stat_lock)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openApp())
            .addAction(0, "Stop monitoring", stop)
            .addAction(0, "Monitor arrival", arrival)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
        if (s.shadowActive) b.addAction(0, "Stop shadow log",
            PendingIntent.getService(this, 3, Intent(this, MonitoringService::class.java).setAction(ACTION_STOP_SHADOW), PendingIntent.FLAG_IMMUTABLE))
        return b.build()
    }

    private fun shutdown() {
        engine?.stop(); engine = null
        wakeLock?.let { if (it.isHeld) it.release() }; wakeLock = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        engine?.stop(); engine = null
        wakeLock?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    companion object {
        const val NOTIF_ID = 1
        const val ACTION_START = "com.heardelock.START"
        const val ACTION_STOP = "com.heardelock.STOP"
        const val ACTION_ARRIVAL = "com.heardelock.ARRIVAL"
        const val ACTION_STOP_SHADOW = "com.heardelock.STOP_SHADOW"

        fun start(ctx: Context) = ctx.startForegroundService(Intent(ctx, MonitoringService::class.java).setAction(ACTION_START))
        fun stop(ctx: Context) = ctx.startService(Intent(ctx, MonitoringService::class.java).setAction(ACTION_STOP))
        fun arrival(ctx: Context) = ctx.startService(Intent(ctx, MonitoringService::class.java).setAction(ACTION_ARRIVAL))
    }
}
