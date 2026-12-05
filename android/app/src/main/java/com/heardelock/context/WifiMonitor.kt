package com.heardelock.context

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.wifi.WifiInfo
import android.net.wifi.WifiManager
import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

data class WifiSnapshot(
    val connected: Boolean = false,
    val ssid: String? = null,           // null when unknown (permission/location off -> <unknown ssid>)
    val rssi: Int? = null,
    val isHome: Boolean? = null,        // null = cannot tell (home not configured or SSID hidden)
    val sinceElapsedMs: Long = SystemClock.elapsedRealtime(),
    val note: String = "",
)

/**
 * Connected-network state only: no scanning (scans are throttled on Android and not needed).
 * SSID requires ACCESS_FINE_LOCATION with location enabled; otherwise Android reports
 * <unknown ssid> and isHome becomes null (UNKNOWN) instead of a guess.
 */
class WifiMonitor(private val context: Context, private val homeSsid: () -> String?) {
    private val cm = context.getSystemService(ConnectivityManager::class.java)
    private val _state = MutableStateFlow(WifiSnapshot(note = "not started"))
    val state: StateFlow<WifiSnapshot> = _state
    private var registered = false
    private val listeners = mutableListOf<(WifiSnapshot) -> Unit>()

    fun addListener(l: (WifiSnapshot) -> Unit) { synchronized(listeners) { listeners += l } }
    fun removeListener(l: (WifiSnapshot) -> Unit) { synchronized(listeners) { listeners -= l } }

    private val callback = object : ConnectivityManager.NetworkCallback(FLAG_INCLUDE_LOCATION_INFO) {
        override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
            val info = caps.transportInfo as? WifiInfo
            val raw = info?.ssid
            val ssid = raw?.takeIf { it != WifiManager.UNKNOWN_SSID && it.isNotBlank() }?.trim('"')
            publish(true, ssid, info?.rssi?.takeIf { it > -127 }, if (ssid == null) "SSID unavailable (location permission/location services)" else "")
        }
        override fun onLost(network: Network) = publish(false, null, null, "disconnected")
        override fun onUnavailable() = publish(false, null, null, "no Wi-Fi")
    }

    private fun publish(connected: Boolean, ssid: String?, rssi: Int?, note: String) {
        val home = homeSsid()
        val isHome = when {
            !connected -> false
            home.isNullOrBlank() -> null
            ssid == null -> null
            else -> ssid == home
        }
        val prev = _state.value
        val changed = prev.connected != connected || prev.ssid != ssid || prev.isHome != isHome
        val snap = WifiSnapshot(connected, ssid, rssi, isHome, if (changed) SystemClock.elapsedRealtime() else prev.sinceElapsedMs, note)
        _state.value = snap
        if (changed) synchronized(listeners) { listeners.toList() }.forEach { it(snap) }
    }

    /** Re-evaluates isHome after the home network setting changes. */
    fun refresh() { val s = _state.value; publish(s.connected, s.ssid, s.rssi, s.note) }

    fun start() {
        if (registered) return
        val req = NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI).build()
        try {
            cm.registerNetworkCallback(req, callback)
            registered = true
            _state.value = WifiSnapshot(note = "waiting for callback")
        } catch (e: Exception) {
            _state.value = WifiSnapshot(note = "Wi-Fi monitoring failed: ${e.message}")
        }
    }

    fun stop() { if (registered) runCatching { cm.unregisterNetworkCallback(callback) }; registered = false }
}
