package com.heardelock.sensors

import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread

data class SensorAvailability(val barometer: Boolean, val magnetometer: Boolean, val stepDetector: Boolean, val stepPermission: Boolean) {
    fun describe(b: Boolean) = if (b) "available" else "not available"
}

/** Registers sensors on a background HandlerThread and measures the actual delivery rate. */
class SensorHub(private val context: Context, name: String) {
    private val sm = context.getSystemService(SensorManager::class.java)
    private val thread = HandlerThread("heardelock-$name").apply { start() }
    private val handler = Handler(thread.looper)
    private val listeners = mutableListOf<SensorEventListener>()

    val pressure: Sensor? = sm.getDefaultSensor(Sensor.TYPE_PRESSURE)
    val magnetic: Sensor? = sm.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)
    val step: Sensor? = sm.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR)
    val accel: Sensor? = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    fun availability() = SensorAvailability(
        pressure != null, magnetic != null, step != null,
        context.checkSelfPermission(android.Manifest.permission.ACTIVITY_RECOGNITION) == PackageManager.PERMISSION_GRANTED,
    )

    /** Rate tracker using SensorEvent timestamps (not wall clock). */
    class RateMeter {
        private var first = 0L; private var last = 0L; private var n = 0
        fun add(t: Long) { if (n == 0) first = t; last = t; n++; if (n > 400) { first = last; n = 1 } }
        val hz get() = if (n > 1 && last > first) (n - 1) / ((last - first) / 1e9) else 0.0
    }

    fun register(sensor: Sensor?, periodUs: Int, onEvent: (SensorEvent) -> Unit): Boolean {
        if (sensor == null) return false
        val l = object : SensorEventListener {
            override fun onSensorChanged(e: SensorEvent) = onEvent(e)
            override fun onAccuracyChanged(s: Sensor?, a: Int) {}
        }
        val ok = sm.registerListener(l, sensor, periodUs, handler)
        if (ok) synchronized(listeners) { listeners += l }
        return ok
    }

    fun post(block: () -> Unit) = handler.post(block)
    fun postDelayed(ms: Long, r: Runnable) = handler.postDelayed(r, ms)

    fun stop() {
        synchronized(listeners) { listeners.forEach { sm.unregisterListener(it) }; listeners.clear() }
        thread.quitSafely()
    }

    companion object { const val PERIOD_20HZ_US = 50_000 }
}
