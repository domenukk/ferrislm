package com.ferrislm.app.bridge

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.wifi.WifiInfo
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import android.util.Log
import com.ferrislm.app.service.FerrislmForegroundService
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.Locale

/**
 * Live hardware battery, thermal, OS wake/Wi-Fi lock, and Ethernet-first link telemetry helper
 * shared between `MainActivity` (cluster worker service channel) and `HostDeviceBridgePlugin`.
 */
object ClusterPowerNetworkHelper {
    private const val LOG_TAG = "ClusterPowerNet"

    const val CLUSTER_DIM_SCREEN_BRIGHTNESS = 0.04f

    const val TRANSPORT_ETHERNET = "ethernet"
    const val TRANSPORT_USB = "usb"
    const val TRANSPORT_WIFI_6GHZ = "wifi_6ghz"
    const val TRANSPORT_WIFI_5GHZ = "wifi_5ghz"
    const val TRANSPORT_WIFI_24GHZ = "wifi_24ghz"
    const val TRANSPORT_WIFI = "wifi"
    const val TRANSPORT_CELLULAR = "cellular"
    const val TRANSPORT_NONE = "none"

    private const val THERMAL_NOMINAL = "nominal"
    private const val THERMAL_FAIR = "fair"
    private const val THERMAL_SERIOUS = "serious"
    private const val THERMAL_CRITICAL = "critical"

    private const val UNKNOWN_BATTERY_PERCENT = -1
    private const val MIN_BATTERY_PERCENT = 0
    private const val MAX_BATTERY_PERCENT = 100
    private const val BATTERY_TEMP_TENTHS_DIVISOR = 10.0
    private const val KBPS_PER_MBPS = 1000

    private const val CHARGING_STATUS_CHARGING = "charging"
    private const val CHARGING_STATUS_FULL = "full"
    private const val CHARGING_STATUS_DISCHARGING = "discharging"
    private const val CHARGING_STATUS_UNPLUGGED = "unplugged"
    private const val CHARGING_STATUS_UNKNOWN = "unknown"

    private const val AUDIO_ROUTE_BLUETOOTH_A2DP = "bluetooth_a2dp"
    private const val AUDIO_ROUTE_BLUETOOTH_SCO = "bluetooth_sco"
    private const val AUDIO_ROUTE_WIRED_HEADPHONES = "wired_headphones"
    private const val AUDIO_ROUTE_USB_AUDIO = "usb_audio"
    private const val AUDIO_ROUTE_BUILTIN_SPEAKER = "builtin_speaker"
    private const val AUDIO_ROUTE_UNKNOWN = "unknown"

    private const val WIFI_6GHZ_MIN_MHZ = 5925
    private const val WIFI_5GHZ_MIN_MHZ = 4900
    private const val WIFI_5GHZ_MAX_MHZ = 5924
    private const val WIFI_24GHZ_MIN_MHZ = 2400
    private const val WIFI_24GHZ_MAX_MHZ = 2500

    const val PRIORITY_ETHERNET = 0
    const val PRIORITY_USB = 1
    const val PRIORITY_WIFI = 2
    const val PRIORITY_OTHER = 3
    const val PRIORITY_DEPRIORITIZED = 4

    private val ETHERNET_PREFIXES = listOf("eth", "enx", "eno", "enp", "ens")
    private val USB_PREFIXES = listOf("usb", "rndis", "ncm")
    private val WIFI_PREFIXES = listOf("wlan", "wlp", "wl")
    private val DEPRIORITIZED_PREFIXES = listOf(
        "rmnet",
        "ccmni",
        "pdp_ip",
        "tun",
        "utun",
        "docker",
        "veth",
        "virbr",
        "dummy"
    )

    const val KEY_BATTERY_PERCENT = "battery_percent"
    const val KEY_BATTERY_LEVEL_PERCENT = "battery_level_percent"
    const val KEY_IS_CHARGING = "is_charging"
    const val KEY_CHARGING_STATUS = "charging_status"
    const val KEY_BATTERY_TEMPERATURE_CELSIUS = "battery_temperature_celsius"
    const val KEY_BATTERY_CURRENT_MICROAMPS = "battery_current_microamps"
    const val KEY_IS_LOW_POWER_MODE = "is_low_power_mode"
    const val KEY_THERMAL_STATUS_LEVEL = "thermal_status_level"
    const val KEY_THERMAL_THROTTLING = "thermal_throttling"
    const val KEY_THERMAL_STATE = "thermal_state"
    const val KEY_TRANSPORT_KIND = "transport_kind"
    const val KEY_NETWORK_TYPE = "network_type"
    const val KEY_IS_METERED_CONNECTION = "is_metered_connection"
    const val KEY_WIFI_FREQUENCY_MHZ = "wifi_frequency_mhz"
    const val KEY_LINK_DOWNSTREAM_MBPS = "link_downstream_mbps"
    const val KEY_WAKE_LOCK_HELD = "wake_lock_held"
    const val KEY_LOW_LATENCY_WIFI_LOCK_HELD = "low_latency_wifi_lock_held"
    const val KEY_KEEP_SCREEN_ON = "keep_screen_on"
    const val KEY_DIM_SCREEN = "dim_screen"
    const val KEY_PREFERRED_LAN_IP = "preferred_lan_ip"
    const val KEY_FREE_STORAGE_BYTES = "free_storage_bytes"
    const val KEY_TOTAL_STORAGE_BYTES = "total_storage_bytes"
    const val KEY_AVAILABLE_RAM_BYTES = "available_ram_bytes"
    const val KEY_AUDIO_OUTPUT_ROUTE = "audio_output_route"

    private data class BatterySnapshot(
        val percent: Int,
        val isCharging: Boolean,
        val chargingStatus: String,
        val temperatureCelsius: Double?,
        val currentMicroamps: Int?
    )

    private data class ThermalSnapshot(
        val level: Int,
        val throttling: Boolean,
        val stateLabel: String,
        val lowPowerMode: Boolean
    )

    private data class InterfaceAddressCandidate(
        val priority: Int,
        val interfaceName: String,
        val ipv4Address: String
    )

    private data class LinkSnapshot(
        val transportKind: String,
        val legacyNetworkType: String,
        val isMetered: Boolean,
        val wifiFrequencyMhz: Int,
        val linkDownstreamMbps: Int,
        val preferredLanIp: String
    )

    /**
     * Ranks an OS network interface name strictly Ethernet-first for multi-phone sharding:
     * `0` = wired Ethernet (`eth*`, `enx*`, `eno*`, `enp*`, `ens*`),
     * `1` = wired USB LAN (`usb*`, `rndis*`, `ncm*`),
     * `2` = Wi-Fi (`wlan*`, `wlp*`, `wl*`),
     * `3` = other LAN interface,
     * `4` = cellular / tunnel / virtual (`rmnet*`, `ccmni*`, `pdp_ip*`, `tun*`, `docker*`, `veth*`).
     */
    fun rankInterfacePriority(rawName: String): Int {
        val lower = rawName.trim().lowercase(Locale.US)
        return when {
            ETHERNET_PREFIXES.any { lower.startsWith(it) } -> PRIORITY_ETHERNET
            USB_PREFIXES.any { lower.startsWith(it) } -> PRIORITY_USB
            WIFI_PREFIXES.any { lower.startsWith(it) } -> PRIORITY_WIFI
            DEPRIORITIZED_PREFIXES.any { lower.startsWith(it) } -> PRIORITY_DEPRIORITIZED
            else -> PRIORITY_OTHER
        }
    }

    /** Classifies Wi-Fi carrier frequency in MHz into `wifi_6ghz`, `wifi_5ghz`, `wifi_24ghz`, or `wifi`. */
    fun classifyWifiBand(frequencyMhz: Int): String {
        return when {
            frequencyMhz >= WIFI_6GHZ_MIN_MHZ -> TRANSPORT_WIFI_6GHZ
            frequencyMhz in WIFI_5GHZ_MIN_MHZ..WIFI_5GHZ_MAX_MHZ -> TRANSPORT_WIFI_5GHZ
            frequencyMhz in WIFI_24GHZ_MIN_MHZ..WIFI_24GHZ_MAX_MHZ -> TRANSPORT_WIFI_24GHZ
            else -> TRANSPORT_WIFI
        }
    }

    /** Reads live cluster worker power, thermal, OS lock, and Ethernet-first link telemetry. */
    fun readClusterTelemetry(
        context: Context,
        keepScreenOn: Boolean,
        dimScreen: Boolean
    ): Map<String, Any> {
        val battery = readBatterySnapshot(context)
        val thermal = readThermalSnapshot(context)
        val link = readLinkSnapshot(context)
        val freeStorageBytes = readFreeStorageBytes(context)
        return mapOf(
            KEY_BATTERY_PERCENT to battery.percent,
            KEY_IS_CHARGING to battery.isCharging,
            KEY_THERMAL_STATUS_LEVEL to thermal.level,
            KEY_THERMAL_THROTTLING to thermal.throttling,
            KEY_FREE_STORAGE_BYTES to freeStorageBytes,
            KEY_TRANSPORT_KIND to link.transportKind,
            KEY_WIFI_FREQUENCY_MHZ to link.wifiFrequencyMhz,
            KEY_LINK_DOWNSTREAM_MBPS to link.linkDownstreamMbps,
            KEY_WAKE_LOCK_HELD to FerrislmForegroundService.isServerWakeLockHeld,
            KEY_LOW_LATENCY_WIFI_LOCK_HELD to FerrislmForegroundService.isLowLatencyWifiLockHeld,
            KEY_KEEP_SCREEN_ON to keepScreenOn,
            KEY_DIM_SCREEN to (keepScreenOn && dimScreen),
            KEY_PREFERRED_LAN_IP to link.preferredLanIp
        )
    }

    /** Reads hardware, OS, display, locale, timezone, and app build telemetry (`device_info`). */
    fun readDeviceInfoMap(ctx: Context): Map<String, Any> {
        val activityManager = ctx.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memoryInfo = ActivityManager.MemoryInfo()
        val totalRam = if (activityManager != null) {
            activityManager.getMemoryInfo(memoryInfo)
            memoryInfo.totalMem
        } else {
            0L
        }
        val displayMetrics = ctx.resources.displayMetrics
        val cpuArch = Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a"
        val (appVersion, appBuild) = try {
            val info = ctx.packageManager.getPackageInfo(ctx.packageName, 0)
            (info.versionName ?: "1.0.0") to info.longVersionCode.toString()
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Package version lookup fallback: ${err.message}")
            "1.0.0" to "1"
        }
        val cores = Runtime.getRuntime().availableProcessors()
        val release = Build.VERSION.RELEASE ?: "15"
        val manufacturer = Build.MANUFACTURER?.trim().orEmpty().ifEmpty { "Android" }
        val model = Build.MODEL?.trim().orEmpty()
        val displayModel = if (model.startsWith(manufacturer, ignoreCase = true) || model.isEmpty()) {
            model.ifEmpty { manufacturer }
        } else {
            "$manufacturer $model"
        }
        return mapOf(
            "os_family" to "android",
            "os_version" to release,
            "api_level" to Build.VERSION.SDK_INT,
            "android_api_level" to Build.VERSION.SDK_INT,
            "system_version" to "Android $release (API ${Build.VERSION.SDK_INT})",
            "device_model" to displayModel,
            "manufacturer" to manufacturer,
            "cpu_arch" to cpuArch,
            "cpu_cores" to cores,
            "physical_cores" to cores,
            "gpu_npu_adapter" to "Vulkan",
            "total_ram_bytes" to totalRam,
            "display_width_px" to displayMetrics.widthPixels,
            "display_height_px" to displayMetrics.heightPixels,
            "display_dpi" to displayMetrics.densityDpi.toDouble(),
            "locale" to Locale.getDefault().toLanguageTag(),
            "timezone" to java.util.TimeZone.getDefault().id,
            "app_version" to appVersion,
            "app_build" to appBuild
        )
    }

    /** Reads the full `HostDeviceBridgePlugin` device status map enriched with transport and thermal telemetry. */
    fun readDeviceStatusMap(context: Context): Map<String, Any> {
        val battery = readBatterySnapshot(context)
        val thermal = readThermalSnapshot(context)
        val link = readLinkSnapshot(context)
        val freeStorageBytes = readFreeStorageBytes(context)
        val totalStorageBytes = readTotalStorageBytes(context)
        val availableRamBytes = readAvailableRamBytes(context)
        val audioOutputRoute = readAudioOutputRoute(context)
        val map = mutableMapOf<String, Any>(
            KEY_BATTERY_LEVEL_PERCENT to battery.percent,
            KEY_BATTERY_PERCENT to battery.percent,
            KEY_IS_CHARGING to battery.isCharging,
            KEY_CHARGING_STATUS to battery.chargingStatus,
            KEY_IS_LOW_POWER_MODE to thermal.lowPowerMode,
            KEY_NETWORK_TYPE to link.legacyNetworkType,
            KEY_TRANSPORT_KIND to link.transportKind,
            KEY_WIFI_FREQUENCY_MHZ to link.wifiFrequencyMhz,
            KEY_IS_METERED_CONNECTION to link.isMetered,
            KEY_FREE_STORAGE_BYTES to freeStorageBytes,
            KEY_TOTAL_STORAGE_BYTES to totalStorageBytes,
            KEY_THERMAL_STATE to thermal.stateLabel,
            KEY_THERMAL_STATUS_LEVEL to thermal.level,
            KEY_AVAILABLE_RAM_BYTES to availableRamBytes,
            KEY_AUDIO_OUTPUT_ROUTE to audioOutputRoute
        )
        battery.temperatureCelsius?.let { map[KEY_BATTERY_TEMPERATURE_CELSIUS] = it }
        battery.currentMicroamps?.let { map[KEY_BATTERY_CURRENT_MICROAMPS] = it }
        return map
    }

    /** Returns true when wired headphones, USB headset, or Bluetooth headset/A2DP audio output is connected. */
    fun isHeadphonesConnected(context: Context): Boolean {
        val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
            ?: return false
        return try {
            val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            outputs.any { device ->
                when (device.type) {
                    AudioDeviceInfo.TYPE_WIRED_HEADSET,
                    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
                    AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
                    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
                    AudioDeviceInfo.TYPE_USB_HEADSET -> true
                    else -> Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        device.type == AudioDeviceInfo.TYPE_BLE_HEADSET
                }
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "AudioManager output device check skipped: ${err.message}")
            false
        }
    }

    private fun readAudioOutputRoute(context: Context): String {
        val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
            ?: return AUDIO_ROUTE_UNKNOWN
        return try {
            val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            val types = outputs.map { it.type }.toSet()
            when {
                AudioDeviceInfo.TYPE_BLUETOOTH_A2DP in types ||
                    (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        AudioDeviceInfo.TYPE_BLE_HEADSET in types) -> AUDIO_ROUTE_BLUETOOTH_A2DP
                AudioDeviceInfo.TYPE_BLUETOOTH_SCO in types -> AUDIO_ROUTE_BLUETOOTH_SCO
                AudioDeviceInfo.TYPE_WIRED_HEADSET in types ||
                    AudioDeviceInfo.TYPE_WIRED_HEADPHONES in types -> AUDIO_ROUTE_WIRED_HEADPHONES
                AudioDeviceInfo.TYPE_USB_HEADSET in types ||
                    AudioDeviceInfo.TYPE_USB_DEVICE in types -> AUDIO_ROUTE_USB_AUDIO
                AudioDeviceInfo.TYPE_BUILTIN_SPEAKER in types -> AUDIO_ROUTE_BUILTIN_SPEAKER
                else -> AUDIO_ROUTE_UNKNOWN
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "AudioManager route inspection failed: ${err.message}")
            AUDIO_ROUTE_UNKNOWN
        }
    }

    private fun readBatterySnapshot(context: Context): BatterySnapshot {
        val sticky = try {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Failed reading sticky ACTION_BATTERY_CHANGED intent: ${err.message}")
            null
        }
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val level = sticky?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = sticky?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val managerCapacity = if (level < 0 || scale <= 0) {
            bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: UNKNOWN_BATTERY_PERCENT
        } else {
            (level * MAX_BATTERY_PERCENT) / scale
        }
        val percent = if (managerCapacity in MIN_BATTERY_PERCENT..MAX_BATTERY_PERCENT) {
            managerCapacity
        } else {
            UNKNOWN_BATTERY_PERCENT
        }
        val status = sticky?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val plugged = sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        val isDockPlugged = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            plugged == BatteryManager.BATTERY_PLUGGED_DOCK
        val isPlugged = plugged == BatteryManager.BATTERY_PLUGGED_AC ||
            plugged == BatteryManager.BATTERY_PLUGGED_USB ||
            plugged == BatteryManager.BATTERY_PLUGGED_WIRELESS ||
            isDockPlugged
        val isCharging = isPlugged ||
            status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        val chargingStatus = when {
            status == BatteryManager.BATTERY_STATUS_FULL -> CHARGING_STATUS_FULL
            status == BatteryManager.BATTERY_STATUS_CHARGING || isPlugged -> CHARGING_STATUS_CHARGING
            status == BatteryManager.BATTERY_STATUS_DISCHARGING -> CHARGING_STATUS_DISCHARGING
            status == BatteryManager.BATTERY_STATUS_NOT_CHARGING -> CHARGING_STATUS_UNPLUGGED
            else -> CHARGING_STATUS_UNKNOWN
        }
        val rawTempTenths = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?: Int.MIN_VALUE
        val temperatureCelsius = if (rawTempTenths != Int.MIN_VALUE && rawTempTenths > 0) {
            rawTempTenths / BATTERY_TEMP_TENTHS_DIVISOR
        } else {
            null
        }
        val rawCurrentUa = try {
            bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: Int.MIN_VALUE
        } catch (err: Exception) {
            Log.d(LOG_TAG, "BATTERY_PROPERTY_CURRENT_NOW unavailable: ${err.message}")
            Int.MIN_VALUE
        }
        val currentMicroamps = if (rawCurrentUa != Int.MIN_VALUE) rawCurrentUa else null
        return BatterySnapshot(
            percent = percent,
            isCharging = isCharging,
            chargingStatus = chargingStatus,
            temperatureCelsius = temperatureCelsius,
            currentMicroamps = currentMicroamps
        )
    }

    private fun readThermalSnapshot(context: Context): ThermalSnapshot {
        val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val lowPowerMode = powerManager?.isPowerSaveMode ?: false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q || powerManager == null) {
            return ThermalSnapshot(
                level = 0,
                throttling = false,
                stateLabel = THERMAL_NOMINAL,
                lowPowerMode = lowPowerMode
            )
        }
        val statusLevel = try {
            powerManager.currentThermalStatus.coerceAtLeast(0)
        } catch (err: Exception) {
            Log.w(LOG_TAG, "PowerManager.currentThermalStatus failed: ${err.message}")
            0
        }
        val stateLabel = when (statusLevel) {
            PowerManager.THERMAL_STATUS_NONE,
            PowerManager.THERMAL_STATUS_LIGHT -> THERMAL_NOMINAL
            PowerManager.THERMAL_STATUS_MODERATE -> THERMAL_FAIR
            PowerManager.THERMAL_STATUS_SEVERE -> THERMAL_SERIOUS
            PowerManager.THERMAL_STATUS_CRITICAL,
            PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> THERMAL_CRITICAL
            else -> THERMAL_NOMINAL
        }
        return ThermalSnapshot(
            level = statusLevel,
            throttling = statusLevel >= PowerManager.THERMAL_STATUS_SEVERE,
            stateLabel = stateLabel,
            lowPowerMode = lowPowerMode
        )
    }

    private fun readLinkSnapshot(context: Context): LinkSnapshot {
        val connManager = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        val activeNetwork = connManager?.activeNetwork
        val caps = if (activeNetwork != null) connManager.getNetworkCapabilities(activeNetwork) else null
        val linkProps = if (activeNetwork != null) connManager.getLinkProperties(activeNetwork) else null
        val isMetered = connManager?.isActiveNetworkMetered ?: false
        val downstreamMbps = ((caps?.linkDownstreamBandwidthKbps ?: 0) / KBPS_PER_MBPS).coerceAtLeast(0)

        val candidates = collectActiveIpv4Candidates(linkProps?.interfaceName, linkProps)
        val hasEthernetIpv4 = candidates.any { it.priority == PRIORITY_ETHERNET }
        val hasUsbIpv4 = candidates.any { it.priority == PRIORITY_USB }
        val hasWifiIpv4 = candidates.any { it.priority == PRIORITY_WIFI }

        val hasEthernetTransport = caps?.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) == true
        val hasUsbTransport = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            caps?.hasTransport(NetworkCapabilities.TRANSPORT_USB) == true
        val hasWifiTransport = caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true
        val hasCellularTransport = caps?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) == true

        val wifiFreqMhz = if (hasWifiTransport || hasWifiIpv4) {
            readWifiFrequencyMhz(context, caps)
        } else {
            0
        }

        val transportKind = when {
            hasEthernetTransport || hasEthernetIpv4 -> TRANSPORT_ETHERNET
            hasUsbTransport || hasUsbIpv4 -> TRANSPORT_USB
            hasWifiTransport || hasWifiIpv4 -> classifyWifiBand(wifiFreqMhz)
            hasCellularTransport -> TRANSPORT_CELLULAR
            else -> TRANSPORT_NONE
        }
        val effectiveWifiFreq = if (transportKind.startsWith(TRANSPORT_WIFI)) wifiFreqMhz else 0
        val legacyNetworkType = when {
            transportKind == TRANSPORT_ETHERNET || transportKind == TRANSPORT_USB -> TRANSPORT_ETHERNET
            transportKind.startsWith(TRANSPORT_WIFI) -> TRANSPORT_WIFI
            transportKind == TRANSPORT_CELLULAR -> TRANSPORT_CELLULAR
            else -> TRANSPORT_NONE
        }
        val preferredLanIp = candidates
            .firstOrNull { it.priority < PRIORITY_DEPRIORITIZED }
            ?.ipv4Address
            ?: ""

        return LinkSnapshot(
            transportKind = transportKind,
            legacyNetworkType = legacyNetworkType,
            isMetered = isMetered,
            wifiFrequencyMhz = effectiveWifiFreq,
            linkDownstreamMbps = downstreamMbps,
            preferredLanIp = preferredLanIp
        )
    }

    private fun collectActiveIpv4Candidates(
        activeInterfaceName: String?,
        linkProps: android.net.LinkProperties?
    ): List<InterfaceAddressCandidate> {
        val discovered = mutableListOf<InterfaceAddressCandidate>()
        val seenIps = mutableSetOf<String>()
        try {
            val netIfaces = NetworkInterface.getNetworkInterfaces()
            while (netIfaces != null && netIfaces.hasMoreElements()) {
                val iface = netIfaces.nextElement() ?: continue
                if (!iface.isUp || iface.isLoopback) continue
                val ifaceName = iface.name ?: continue
                val priority = rankInterfacePriority(ifaceName)
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr !is Inet4Address || addr.isLoopbackAddress || addr.isLinkLocalAddress) {
                        continue
                    }
                    val hostAddr = addr.hostAddress ?: continue
                    if (seenIps.add(hostAddr)) {
                        discovered.add(InterfaceAddressCandidate(priority, ifaceName, hostAddr))
                    }
                }
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "NetworkInterface enumeration skipped: ${err.message}")
        }
        if (linkProps != null && !activeInterfaceName.isNullOrBlank()) {
            val priority = rankInterfacePriority(activeInterfaceName)
            for (linkAddr in linkProps.linkAddresses) {
                val addr = linkAddr.address
                if (addr is Inet4Address && !addr.isLoopbackAddress && !addr.isLinkLocalAddress) {
                    val hostAddr = addr.hostAddress ?: continue
                    if (seenIps.add(hostAddr)) {
                        discovered.add(
                            InterfaceAddressCandidate(priority, activeInterfaceName, hostAddr)
                        )
                    }
                }
            }
        }
        discovered.sortWith(compareBy({ it.priority }, { it.interfaceName }))
        return discovered
    }

    private fun readWifiFrequencyMhz(context: Context, caps: NetworkCapabilities?): Int {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val transportWifiInfo = caps?.transportInfo as? WifiInfo
            val freq = transportWifiInfo?.frequency ?: 0
            if (freq > 0) {
                return freq
            }
        }
        return try {
            val wifiManager =
                context.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
            val fallbackFreq = wifiManager?.connectionInfo?.frequency ?: 0
            fallbackFreq.coerceAtLeast(0)
        } catch (err: Exception) {
            Log.d(LOG_TAG, "WifiManager frequency lookup skipped: ${err.message}")
            0
        }
    }

    private fun readFreeStorageBytes(context: Context): Long {
        return try {
            StatFs(context.filesDir.absolutePath).availableBytes
        } catch (err: Exception) {
            Log.w(LOG_TAG, "StatFs availableBytes check failed: ${err.message}")
            0L
        }
    }

    private fun readTotalStorageBytes(context: Context): Long {
        return try {
            StatFs(context.filesDir.absolutePath).totalBytes
        } catch (err: Exception) {
            Log.w(LOG_TAG, "StatFs totalBytes check failed: ${err.message}")
            0L
        }
    }

    private fun readAvailableRamBytes(context: Context): Long {
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            ?: return 0L
        val memInfo = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memInfo)
        return memInfo.availMem
    }
}
