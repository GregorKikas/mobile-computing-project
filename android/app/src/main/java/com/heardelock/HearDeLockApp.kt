package com.heardelock

import android.app.Application
import android.app.NotificationChannel
import android.app.NotificationManager
import com.heardelock.context.WifiMonitor
import com.heardelock.data.AppDatabase
import com.heardelock.data.DatasetRepository
import com.heardelock.data.SettingsRepository
import com.heardelock.ml.TfliteSoundClassifier
import com.heardelock.sensors.FeasibilityExperiment
import com.heardelock.service.MonitoringStatusStore

/** Manual dependency container (small app: no DI framework). */
class HearDeLockApp : Application() {
    lateinit var settings: SettingsRepository private set
    lateinit var database: AppDatabase private set
    lateinit var dataset: DatasetRepository private set
    lateinit var statusStore: MonitoringStatusStore private set
    lateinit var wifi: WifiMonitor private set
    val classifier: TfliteSoundClassifier by lazy { TfliteSoundClassifier.load(this) }
    val experiment: FeasibilityExperiment by lazy { FeasibilityExperiment(this) }
    val shadowLog: com.heardelock.shadow.ShadowLogStore by lazy { com.heardelock.shadow.ShadowLogStore(this) }
    /** Collect recordings (run inside CollectRecordingService so screen-off capture is never silenced). */
    val collect: com.heardelock.collect.CollectController by lazy {
        com.heardelock.collect.CollectController(recorder = { stop, progress, silence ->
            com.heardelock.audio.ClipRecorder.record(shouldStop = stop, onProgress = progress, onSilence = silence)
        })
    }

    override fun onCreate() {
        super.onCreate()
        instance = this
        settings = SettingsRepository(this)
        database = AppDatabase.create(this)
        dataset = DatasetRepository(this)
        statusStore = MonitoringStatusStore()
        wifi = WifiMonitor(this) { settings.current.homeSsid }
        wifi.start()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH_MONITOR, "Monitoring status", NotificationManager.IMPORTANCE_LOW))
        nm.createNotificationChannel(NotificationChannel(CH_ALERT, "Door alerts", NotificationManager.IMPORTANCE_HIGH))
    }

    companion object {
        const val CH_MONITOR = "monitoring"
        const val CH_ALERT = "alerts"
        lateinit var instance: HearDeLockApp private set
    }
}
