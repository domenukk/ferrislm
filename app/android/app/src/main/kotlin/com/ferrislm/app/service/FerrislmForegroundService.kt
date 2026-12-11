package com.ferrislm.app.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import com.ferrislm.app.FerrislmMemoryLimiterBridge

abstract class FerrislmForegroundServiceBase : Service() {
    private val ownerLock = Any()
    private val activeOwners: LinkedHashSet<String> = linkedSetOf()
    private val activeOwnerLabels: MutableMap<String, String> = mutableMapOf()

    @Volatile
    private var turnActive: Boolean = false

    @Volatile
    private var activeOwnerKey: String = FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY

    @Volatile
    private var activeTurnId: String = FerrislmForegroundService.DEFAULT_TURN_ID

    @Volatile
    private var activeOwnerCount: Int = 0

    @Volatile
    private var serverActive: Boolean = false

    @Volatile
    private var serverBindUrl: String = "http://127.0.0.1:8080"

    @Volatile
    private var serverBindScope: String = "loopbackOnly"

    @Volatile
    private var serverActiveSlots: Int = 0

    @Volatile
    private var serverPort: Int = 8080

    @Volatile
    private var serverEnableMdns: Boolean = true

    @Volatile
    private var workspaceServerActive: Boolean = false

    @Volatile
    private var workspaceServerUrl: String = "http://127.0.0.1:8000"

    @Volatile
    private var workspaceServerPort: Int = 8000

    private val mdnsLock = Any()
    private var turnWakeLock: PowerManager.WakeLock? = null
    private var serverWakeLock: PowerManager.WakeLock? = null
    private var serverWifiLock: WifiManager.WifiLock? = null

    @Volatile
    private var flmMdnsRegistrationListener: NsdManager.RegistrationListener? = null

    @Volatile
    private var ollamaMdnsRegistrationListener: NsdManager.RegistrationListener? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent == null) {
            if (!turnActive && !serverActive && !workspaceServerActive) {
                stopSelf()
                return START_NOT_STICKY
            }
            return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
        }
        when (intent.action) {
            FerrislmForegroundService.ACTION_STOP -> {
                val forceStopAll = intent.getBooleanExtra(
                    FerrislmForegroundService.EXTRA_FORCE_STOP_ALL,
                    false
                )
                if (forceStopAll) {
                    clearAllTurnOwners()
                    releaseTurnWakeLock()
                    if (!serverActive && !workspaceServerActive) {
                        stopForegroundService()
                        return START_NOT_STICKY
                    }
                    return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
                }
                val ownerKey = resolveOwnerKey(intent)
                val hasRemainingOwners = unregisterTurnOwner(ownerKey)
                if (hasRemainingOwners) {
                    return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
                }
                releaseTurnWakeLock()
                if (!serverActive && !workspaceServerActive) {
                    stopForegroundService()
                    return START_NOT_STICKY
                }
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_STOP_SERVER -> {
                val fromNotification = intent.getBooleanExtra(
                    FerrislmForegroundService.EXTRA_FROM_NOTIFICATION,
                    false
                )
                serverActive = false
                syncStateSnapshot()
                if (!workspaceServerActive) {
                    releaseServerLocksAndMdns()
                } else {
                    releaseWifiLockAndMdnsOnly()
                }
                if (fromNotification) {
                    FerrislmMemoryLimiterBridge.notifyServerStoppedFromNotification()
                }
                if (!turnActive && !workspaceServerActive) {
                    stopForegroundService()
                    return START_NOT_STICKY
                }
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_START_WORKSPACE_SERVER -> {
                workspaceServerActive = true
                syncStateSnapshot()
                workspaceServerUrl = intent.getStringExtra(FerrislmForegroundService.EXTRA_BIND_URL)
                    ?: workspaceServerUrl
                workspaceServerPort = intent.getIntExtra(
                    FerrislmForegroundService.EXTRA_PORT,
                    workspaceServerPort
                )
                acquireServerLocksAndMdns(
                    isLanShared = false,
                    port = workspaceServerPort,
                    enableMdns = false
                )
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_STOP_WORKSPACE_SERVER -> {
                val fromNotification = intent.getBooleanExtra(
                    FerrislmForegroundService.EXTRA_FROM_NOTIFICATION,
                    false
                )
                workspaceServerActive = false
                syncStateSnapshot()
                if (!serverActive) {
                    releaseServerLocksAndMdns()
                }
                if (fromNotification) {
                    FerrislmMemoryLimiterBridge.notifyWorkspaceServerStoppedFromNotification()
                }
                if (!turnActive && !serverActive) {
                    stopForegroundService()
                    return START_NOT_STICKY
                }
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_START_SERVER -> {
                serverActive = true
                syncStateSnapshot()
                serverBindUrl = intent.getStringExtra(FerrislmForegroundService.EXTRA_BIND_URL)
                    ?: FerrislmForegroundService.DEFAULT_BIND_URL
                serverBindScope = intent.getStringExtra(FerrislmForegroundService.EXTRA_BIND_SCOPE)
                    ?: FerrislmForegroundService.DEFAULT_BIND_SCOPE
                serverActiveSlots = intent.getIntExtra(FerrislmForegroundService.EXTRA_ACTIVE_SLOTS, 0)
                serverPort = intent.getIntExtra(
                    FerrislmForegroundService.EXTRA_PORT,
                    FerrislmForegroundService.DEFAULT_PORT
                )
                serverEnableMdns = intent.getBooleanExtra(
                    FerrislmForegroundService.EXTRA_ENABLE_MDNS,
                    true
                )
                acquireServerLocksAndMdns(
                    isLanShared = isLanSharedScope(serverBindScope, serverBindUrl),
                    port = serverPort,
                    enableMdns = serverEnableMdns
                )
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_UPDATE_SERVER -> {
                if (!serverActive) {
                    val promoted = promoteForegroundNotification()
                    if (!turnActive && !workspaceServerActive) {
                        if (promoted) {
                            stopForegroundService()
                        }
                        return START_NOT_STICKY
                    }
                    return if (promoted) START_STICKY else START_NOT_STICKY
                }
                intent.getStringExtra(FerrislmForegroundService.EXTRA_BIND_URL)?.let {
                    serverBindUrl = it
                }
                intent.getStringExtra(FerrislmForegroundService.EXTRA_BIND_SCOPE)?.let {
                    serverBindScope = it
                }
                if (intent.hasExtra(FerrislmForegroundService.EXTRA_ACTIVE_SLOTS)) {
                    serverActiveSlots = intent.getIntExtra(
                        FerrislmForegroundService.EXTRA_ACTIVE_SLOTS,
                        serverActiveSlots
                    )
                }
                if (intent.hasExtra(FerrislmForegroundService.EXTRA_PORT)) {
                    serverPort = intent.getIntExtra(FerrislmForegroundService.EXTRA_PORT, serverPort)
                }
                serverEnableMdns = intent.getBooleanExtra(
                    FerrislmForegroundService.EXTRA_ENABLE_MDNS,
                    serverEnableMdns
                )
                acquireServerLocksAndMdns(
                    isLanShared = isLanSharedScope(serverBindScope, serverBindUrl),
                    port = serverPort,
                    enableMdns = serverEnableMdns
                )
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            FerrislmForegroundService.ACTION_START -> {
                val ownerKey = resolveOwnerKey(intent)
                val label = resolveOwnerLabel(intent, ownerKey)
                registerTurnOwner(ownerKey, label)
                acquireBoundedTurnWakeLock()
                return if (promoteForegroundNotification()) START_STICKY else START_NOT_STICKY
            }
            else -> return START_NOT_STICKY
        }
    }

    private fun resolveOwnerKey(intent: Intent?): String {
        return intent?.getStringExtra(FerrislmForegroundService.EXTRA_OWNER_KEY)
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY
    }

    private fun resolveOwnerLabel(intent: Intent?, ownerKey: String): String {
        val rawTurnId = intent?.getStringExtra(FerrislmForegroundService.EXTRA_TURN_ID)
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
        if (rawTurnId != null) {
            return rawTurnId
        }
        return if (ownerKey == FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY) {
            FerrislmForegroundService.DEFAULT_TURN_ID
        } else {
            ownerKey
        }
    }

    private fun registerTurnOwner(ownerKey: String, label: String) {
        synchronized(ownerLock) {
            activeOwners.remove(ownerKey)
            activeOwners.add(ownerKey)
            activeOwnerLabels[ownerKey] = label
            syncOwnerFieldsLocked()
        }
    }

    private fun unregisterTurnOwner(ownerKey: String): Boolean {
        return synchronized(ownerLock) {
            activeOwners.remove(ownerKey)
            activeOwnerLabels.remove(ownerKey)
            syncOwnerFieldsLocked()
            activeOwners.isNotEmpty()
        }
    }

    private fun clearAllTurnOwners() {
        synchronized(ownerLock) {
            activeOwners.clear()
            activeOwnerLabels.clear()
            syncOwnerFieldsLocked()
        }
    }

    private fun syncOwnerFieldsLocked() {
        val remainingCount = activeOwners.size
        activeOwnerCount = remainingCount
        if (remainingCount > 0) {
            val latestOwner = activeOwners.last()
            turnActive = true
            activeOwnerKey = latestOwner
            activeTurnId = activeOwnerLabels[latestOwner] ?: latestOwner
        } else {
            turnActive = false
            activeOwnerKey = FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY
            activeTurnId = FerrislmForegroundService.DEFAULT_TURN_ID
        }
        FerrislmForegroundService.syncActiveStateSnapshot(
            owners = activeOwners,
            isServerActive = serverActive,
            isWorkspaceServerActive = workspaceServerActive
        )
    }

    private fun syncStateSnapshot() {
        synchronized(ownerLock) {
            FerrislmForegroundService.syncActiveStateSnapshot(
                owners = activeOwners,
                isServerActive = serverActive,
                isWorkspaceServerActive = workspaceServerActive
            )
        }
    }

    private fun isLanSharedScope(bindScope: String, bindUrl: String): Boolean {
        return bindScope == FerrislmForegroundService.LAN_SHARED_SCOPE ||
            bindUrl.contains(FerrislmForegroundService.WILDCARD_IPV4)
    }

    private fun stopForegroundService() {
        serverActive = false
        workspaceServerActive = false
        clearAllTurnOwners()
        releaseTurnWakeLock()
        releaseServerLocksAndMdns()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun acquireBoundedTurnWakeLock() {
        try {
            val powerManager = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            val lock = turnWakeLock ?: powerManager.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                FerrislmForegroundService.TURN_WAKE_LOCK_TAG
            ).apply {
                setReferenceCounted(false)
                turnWakeLock = this
            }
            lock.acquire(FerrislmForegroundService.TURN_WAKE_LOCK_TIMEOUT_MS)
        } catch (err: Exception) {
            Log.w("FerrislmForegroundService", "Failed to acquire bounded turn PARTIAL_WAKE_LOCK", err)
        }
    }

    private fun releaseTurnWakeLock() {
        try {
            turnWakeLock?.let { lock ->
                if (lock.isHeld) {
                    lock.release()
                }
            }
        } catch (err: Exception) {
            Log.w("FerrislmForegroundService", "Failed to release turn PARTIAL_WAKE_LOCK", err)
        }
        turnWakeLock = null
    }

    override fun onDestroy() {
        serverActive = false
        workspaceServerActive = false
        clearAllTurnOwners()
        releaseTurnWakeLock()
        releaseServerLocksAndMdns()
        super.onDestroy()
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(
            FerrislmForegroundService.LOG_TAG,
            "Foreground service timeout reached (startId=$startId, fgsType=$fgsType); stopping cleanly"
        )
        val wasServerActive = serverActive
        val wasWorkspaceServerActive = workspaceServerActive
        serverActive = false
        workspaceServerActive = false
        clearAllTurnOwners()
        releaseTurnWakeLock()
        releaseServerLocksAndMdns()
        if (wasServerActive) {
            FerrislmMemoryLimiterBridge.notifyServerStoppedFromNotification()
        }
        if (wasWorkspaceServerActive) {
            FerrislmMemoryLimiterBridge.notifyWorkspaceServerStoppedFromNotification()
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf(startId)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        FerrislmMemoryLimiterBridge.notifyTrimMemory(level, FerrislmForegroundService.LOG_TAG)
    }

    private fun promoteForegroundNotification(): Boolean {
        val notification = if (serverActive) {
            buildServerNotification(
                bindUrl = serverBindUrl,
                activeSlots = serverActiveSlots
            )
        } else if (workspaceServerActive) {
            buildWorkspaceServerNotification(workspaceServerUrl)
        } else {
            val (ownerKeySnapshot, labelSnapshot, ownerCountSnapshot) = synchronized(ownerLock) {
                Triple(activeOwnerKey, activeTurnId, activeOwnerCount)
            }
            buildTurnNotification(
                ownerKey = ownerKeySnapshot,
                label = labelSnapshot,
                ownerCount = ownerCountSnapshot
            )
        }
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    FerrislmForegroundService.NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                )
            } else {
                startForeground(FerrislmForegroundService.NOTIFICATION_ID, notification)
            }
            true
        } catch (err: Exception) {
            Log.w(
                FerrislmForegroundService.LOG_TAG,
                "startForeground denied by OS; releasing locks and stopping self cleanly",
                err
            )
            serverActive = false
            workspaceServerActive = false
            clearAllTurnOwners()
            releaseTurnWakeLock()
            releaseServerLocksAndMdns()
            stopSelf()
            false
        }
    }

    private fun acquireServerLocksAndMdns(
        isLanShared: Boolean,
        port: Int,
        enableMdns: Boolean
    ) {
        try {
            val powerManager = getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (powerManager != null) {
                val existingWake = serverWakeLock
                    ?: powerManager.newWakeLock(
                        PowerManager.PARTIAL_WAKE_LOCK,
                        FerrislmForegroundService.WAKE_LOCK_TAG
                    ).apply {
                        setReferenceCounted(true)
                        serverWakeLock = this
                    }
                if (!existingWake.isHeld) {
                    existingWake.acquire()
                }
            }
        } catch (err: Exception) {
            Log.w("FerrislmForegroundService", "Failed to acquire PARTIAL_WAKE_LOCK", err)
        }
        FerrislmForegroundService.isServerWakeLockHeld = serverWakeLock?.isHeld == true

        if (isLanShared) {
            try {
                val wifiManager = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
                if (wifiManager != null) {
                    val existingWifi = serverWifiLock
                        ?: wifiManager.createWifiLock(
                            WifiManager.WIFI_MODE_FULL_LOW_LATENCY,
                            FerrislmForegroundService.WIFI_LOCK_TAG
                        ).apply {
                            setReferenceCounted(true)
                            serverWifiLock = this
                        }
                    if (!existingWifi.isHeld) {
                        existingWifi.acquire()
                    }
                }
            } catch (err: Exception) {
                Log.w("FerrislmForegroundService", "Failed to acquire WIFI_MODE_FULL_LOW_LATENCY lock", err)
            }
            FerrislmForegroundService.isLowLatencyWifiLockHeld = serverWifiLock?.isHeld == true
            if (enableMdns) {
                registerLanMdnsServices(port)
            } else {
                unregisterLanMdnsServices()
            }
        } else {
            val serverIsLanShared = isLanSharedScope(serverBindScope, serverBindUrl)
            if (!serverActive || !serverIsLanShared) {
                releaseWifiLockAndMdnsOnly()
            }
        }
    }

    private fun registerLanMdnsServices(port: Int) {
        val nsdManager = getSystemService(Context.NSD_SERVICE) as? NsdManager ?: return
        val flmToRegister: NsdManager.RegistrationListener? = synchronized(mdnsLock) {
            if (flmMdnsRegistrationListener == null) {
                createMdnsRegistrationListener(FerrislmForegroundService.MDNS_LABEL_FLM) { failed ->
                    synchronized(mdnsLock) {
                        if (flmMdnsRegistrationListener === failed) {
                            flmMdnsRegistrationListener = null
                        }
                    }
                }.also { flmMdnsRegistrationListener = it }
            } else {
                null
            }
        }
        if (flmToRegister != null) {
            val flmInfo = NsdServiceInfo().apply {
                serviceName = FerrislmForegroundService.MDNS_SERVICE_NAME_FLM
                serviceType = FerrislmForegroundService.MDNS_SERVICE_TYPE_FLM
                setPort(port)
            }
            try {
                nsdManager.registerService(flmInfo, NsdManager.PROTOCOL_DNS_SD, flmToRegister)
            } catch (err: Exception) {
                Log.w(FerrislmForegroundService.LOG_TAG, "Failed to register _flm._tcp. mDNS service", err)
                synchronized(mdnsLock) {
                    if (flmMdnsRegistrationListener === flmToRegister) {
                        flmMdnsRegistrationListener = null
                    }
                }
            }
        }

        val ollamaToRegister: NsdManager.RegistrationListener? = synchronized(mdnsLock) {
            if (ollamaMdnsRegistrationListener == null) {
                createMdnsRegistrationListener(FerrislmForegroundService.MDNS_LABEL_OLLAMA) { failed ->
                    synchronized(mdnsLock) {
                        if (ollamaMdnsRegistrationListener === failed) {
                            ollamaMdnsRegistrationListener = null
                        }
                    }
                }.also { ollamaMdnsRegistrationListener = it }
            } else {
                null
            }
        }
        if (ollamaToRegister != null) {
            val ollamaInfo = NsdServiceInfo().apply {
                serviceName = FerrislmForegroundService.MDNS_SERVICE_NAME_OLLAMA
                serviceType = FerrislmForegroundService.MDNS_SERVICE_TYPE_OLLAMA
                setPort(port)
            }
            try {
                nsdManager.registerService(ollamaInfo, NsdManager.PROTOCOL_DNS_SD, ollamaToRegister)
            } catch (err: Exception) {
                Log.w(FerrislmForegroundService.LOG_TAG, "Failed to register _ollama._tcp. mDNS service", err)
                synchronized(mdnsLock) {
                    if (ollamaMdnsRegistrationListener === ollamaToRegister) {
                        ollamaMdnsRegistrationListener = null
                    }
                }
            }
        }
    }

    private fun createMdnsRegistrationListener(
        label: String,
        onFailed: (NsdManager.RegistrationListener) -> Unit
    ): NsdManager.RegistrationListener {
        return object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(serviceInfo: NsdServiceInfo) {
                Log.d(FerrislmForegroundService.LOG_TAG, "Registered mDNS ($label): ${serviceInfo.serviceName}")
            }

            override fun onRegistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                Log.w(FerrislmForegroundService.LOG_TAG, "mDNS ($label) registration failed: $errorCode")
                onFailed(this)
            }

            override fun onServiceUnregistered(serviceInfo: NsdServiceInfo) {
                Log.d(FerrislmForegroundService.LOG_TAG, "Unregistered mDNS ($label): ${serviceInfo.serviceName}")
            }

            override fun onUnregistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                Log.w(FerrislmForegroundService.LOG_TAG, "mDNS ($label) unregistration failed: $errorCode")
            }
        }
    }

    private fun unregisterLanMdnsServices() {
        val nsdManager = getSystemService(Context.NSD_SERVICE) as? NsdManager
        val (flmListener, ollamaListener) = synchronized(mdnsLock) {
            val flm = flmMdnsRegistrationListener
            val ollama = ollamaMdnsRegistrationListener
            flmMdnsRegistrationListener = null
            ollamaMdnsRegistrationListener = null
            flm to ollama
        }
        flmListener?.let { listener ->
            try {
                nsdManager?.unregisterService(listener)
            } catch (err: Exception) {
                Log.w(FerrislmForegroundService.LOG_TAG, "Failed to unregister _flm._tcp. mDNS", err)
            }
        }
        ollamaListener?.let { listener ->
            try {
                nsdManager?.unregisterService(listener)
            } catch (err: Exception) {
                Log.w(FerrislmForegroundService.LOG_TAG, "Failed to unregister _ollama._tcp. mDNS", err)
            }
        }
    }

    private fun releaseWifiLockAndMdnsOnly() {
        unregisterLanMdnsServices()
        try {
            serverWifiLock?.let { lock ->
                while (lock.isHeld) {
                    lock.release()
                }
            }
        } catch (err: Exception) {
            Log.w("FerrislmForegroundService", "Failed to release WifiLock", err)
        }
        serverWifiLock = null
        FerrislmForegroundService.isLowLatencyWifiLockHeld = false
    }

    private fun releaseServerLocksAndMdns() {
        releaseWifiLockAndMdnsOnly()
        try {
            serverWakeLock?.let { lock ->
                while (lock.isHeld) {
                    lock.release()
                }
            }
        } catch (err: Exception) {
            Log.w("FerrislmForegroundService", "Failed to release WakeLock", err)
        }
        serverWakeLock = null
        FerrislmForegroundService.isServerWakeLockHeld = false
    }

    private fun createNotificationChannel() {
        FerrislmForegroundService.ensureNotificationChannel(this)
    }

    private fun buildTurnNotification(
        ownerKey: String,
        label: String,
        ownerCount: Int
    ): Notification {
        val isDownloadOwner = ownerKey.startsWith(FerrislmForegroundService.WORKER_OWNER_KEY_PREFIX) ||
            ownerKey.startsWith(FerrislmForegroundService.DOWNLOAD_TURN_ID_PREFIX) ||
            label.startsWith(FerrislmForegroundService.DOWNLOAD_TURN_ID_PREFIX)
        val displayLabel = if (label.startsWith(FerrislmForegroundService.DOWNLOAD_TURN_ID_PREFIX)) {
            label.removePrefix(FerrislmForegroundService.DOWNLOAD_TURN_ID_PREFIX)
                .ifEmpty { label }
        } else {
            label
        }
        val title = when {
            ownerCount > FerrislmForegroundService.SINGLE_OWNER_COUNT ->
                "${FerrislmForegroundService.NOTIFICATION_TITLE_MULTI} ($ownerCount)"
            isDownloadOwner -> FerrislmForegroundService.NOTIFICATION_TITLE_DOWNLOAD
            else -> FerrislmForegroundService.NOTIFICATION_TITLE_TURN
        }
        val contentText = when {
            ownerCount > FerrislmForegroundService.SINGLE_OWNER_COUNT -> {
                val additionalOwners = ownerCount - FerrislmForegroundService.SINGLE_OWNER_COUNT
                "Active: $displayLabel (+$additionalOwners more)"
            }
            isDownloadOwner -> "Downloading model: $displayLabel"
            else -> "Active turn: $displayLabel"
        }
        return NotificationCompat.Builder(this, FerrislmForegroundService.CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(contentText)
            .setSmallIcon(android.R.drawable.ic_popup_sync)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    private fun buildServerNotification(bindUrl: String, activeSlots: Int): Notification {
        val stopIntent = Intent(this, FerrislmForegroundService::class.java).apply {
            action = FerrislmForegroundService.ACTION_STOP_SERVER
            putExtra(FerrislmForegroundService.EXTRA_FROM_NOTIFICATION, true)
        }
        val pendingFlags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            FerrislmForegroundService.STOP_SERVER_REQUEST_CODE,
            stopIntent,
            pendingFlags
        )
        return NotificationCompat.Builder(this, FerrislmForegroundService.CHANNEL_ID)
            .setContentTitle("ferrisLM Server Active • $bindUrl • $activeSlots active")
            .setContentText("Serving local OpenAI / Anthropic / Ollama / MCP endpoints ($bindUrl)")
            .setSmallIcon(android.R.drawable.ic_popup_sync)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .addAction(
                android.R.drawable.ic_media_pause,
                "Stop Server",
                stopPendingIntent
            )
            .build()
    }
    private fun buildWorkspaceServerNotification(bindUrl: String): Notification {
        val stopIntent = Intent(this, FerrislmForegroundService::class.java).apply {
            action = FerrislmForegroundService.ACTION_STOP_WORKSPACE_SERVER
            putExtra(FerrislmForegroundService.EXTRA_FROM_NOTIFICATION, true)
        }
        val pendingFlags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            FerrislmForegroundService.STOP_WORKSPACE_SERVER_REQUEST_CODE,
            stopIntent,
            pendingFlags
        )
        return NotificationCompat.Builder(this, FerrislmForegroundService.CHANNEL_ID)
            .setContentTitle("Local Web Server Active · $bindUrl")
            .setContentText("Keeping local workspace web app responsive in background")
            .setSmallIcon(android.R.drawable.ic_popup_sync)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .addAction(
                android.R.drawable.ic_media_pause,
                "Stop Server",
                stopPendingIntent
            )
            .build()
    }
}

class FerrislmForegroundService : FerrislmForegroundServiceBase() {
    companion object {
        @Volatile
        var isServerWakeLockHeld: Boolean = false

        @Volatile
        var isLowLatencyWifiLockHeld: Boolean = false

        private val snapshotLock = Any()
        private val activeOwnerSnapshot: LinkedHashSet<String> = linkedSetOf()

        @Volatile
        private var serverActiveSnapshot: Boolean = false

        @Volatile
        private var workspaceServerActiveSnapshot: Boolean = false

        const val LOG_TAG = "FerrislmForegroundService"
        const val CHANNEL_ID = "ferrislm_generation"
        const val CHANNEL_NAME = "Inference Generation & Embedded Server"
        const val CHANNEL_DESCRIPTION =
            "Ferrislm background generation & persistent embedded inference server notification"
        const val NOTIFICATION_ID = 1001
        const val STOP_SERVER_REQUEST_CODE = 1002
        const val STOP_WORKSPACE_SERVER_REQUEST_CODE = 1003
        const val ACTION_START = "com.ferrislm.app.service.START"
        const val ACTION_STOP = "com.ferrislm.app.service.STOP"
        const val ACTION_START_SERVER = "com.ferrislm.app.service.START_SERVER"
        const val ACTION_UPDATE_SERVER = "com.ferrislm.app.service.UPDATE_SERVER"
        const val ACTION_STOP_SERVER = "com.ferrislm.app.service.STOP_SERVER"
        const val ACTION_START_WORKSPACE_SERVER = "com.ferrislm.app.service.START_WORKSPACE_SERVER"
        const val ACTION_STOP_WORKSPACE_SERVER = "com.ferrislm.app.service.STOP_WORKSPACE_SERVER"
        const val EXTRA_TURN_ID = "turn_id"
        const val EXTRA_OWNER_KEY = "com.ferrislm.app.extra.FGS_OWNER_KEY"
        const val EXTRA_FORCE_STOP_ALL = "com.ferrislm.app.extra.FGS_FORCE_STOP_ALL"
        const val EXTRA_MODEL_ID = "model_id"
        const val EXTRA_DOWNLOAD_URL = "download_url"
        const val EXTRA_DESTINATION_PATH = "destination_path"
        const val EXTRA_BIND_URL = "bind_url"
        const val EXTRA_BIND_SCOPE = "bind_scope"
        const val EXTRA_ACTIVE_SLOTS = "active_slots"
        const val EXTRA_PORT = "port"
        const val EXTRA_ENABLE_MDNS = "enable_mdns"
        const val EXTRA_FROM_NOTIFICATION = "from_notification"
        const val DEFAULT_TURN_OWNER_KEY = "turn:default"
        const val DEFAULT_TURN_ID = "active"
        const val WORKER_OWNER_KEY_PREFIX = "worker:"
        const val DEFAULT_WORKER_OWNER_KEY = "worker:default"
        const val DOWNLOAD_TURN_ID_PREFIX = "download:"
        const val NOTIFICATION_TITLE_TURN = "Ferrislm Generating"
        const val NOTIFICATION_TITLE_DOWNLOAD = "Ferrislm Downloading Model"
        const val NOTIFICATION_TITLE_MULTI = "Ferrislm Active"
        const val SINGLE_OWNER_COUNT = 1
        const val DEFAULT_BIND_URL = "http://127.0.0.1:8080"
        const val DEFAULT_BIND_SCOPE = "loopbackOnly"
        const val LAN_SHARED_SCOPE = "lanShared"
        const val WILDCARD_IPV4 = "0.0.0.0"
        const val DEFAULT_PORT = 8080
        const val WAKE_LOCK_TAG = "ferrislm:server_wake"
        const val TURN_WAKE_LOCK_TAG = "ferrislm:turn_wake"
        const val TURN_WAKE_LOCK_TIMEOUT_MS = 10L * 60L * 1000L
        const val WIFI_LOCK_TAG = "ferrislm:server_wifi"
        const val MDNS_SERVICE_TYPE_FLM = "_flm._tcp."
        const val MDNS_SERVICE_TYPE_OLLAMA = "_ollama._tcp."
        const val MDNS_SERVICE_NAME_FLM = "ferrisLM-Node"
        const val MDNS_SERVICE_NAME_OLLAMA = "ferrisLM-Ollama"
        const val MDNS_LABEL_FLM = "flm"
        const val MDNS_LABEL_OLLAMA = "ollama"

        @JvmStatic
        fun ensureNotificationChannel(context: Context) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    CHANNEL_NAME,
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = CHANNEL_DESCRIPTION
                }
                val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
                manager?.createNotificationChannel(channel)
            }
        }

        internal fun syncActiveStateSnapshot(
            owners: Collection<String>,
            isServerActive: Boolean,
            isWorkspaceServerActive: Boolean
        ) {
            synchronized(snapshotLock) {
                activeOwnerSnapshot.clear()
                activeOwnerSnapshot.addAll(owners)
                serverActiveSnapshot = isServerActive
                workspaceServerActiveSnapshot = isWorkspaceServerActive
            }
        }

        internal fun hasOtherActiveLeases(excludingOwnerKey: String?): Boolean {
            synchronized(snapshotLock) {
                if (serverActiveSnapshot || workspaceServerActiveSnapshot) {
                    return true
                }
                val normalized = excludingOwnerKey?.trim()
                if (normalized.isNullOrEmpty()) {
                    return activeOwnerSnapshot.isNotEmpty()
                }
                return activeOwnerSnapshot.any { it != normalized }
            }
        }

        @JvmStatic
        fun workerOwnerKey(modelId: String): String {
            val trimmed = modelId.trim()
            return if (trimmed.isNotEmpty()) {
                "$WORKER_OWNER_KEY_PREFIX$trimmed"
            } else {
                DEFAULT_WORKER_OWNER_KEY
            }
        }

        @JvmStatic
        @JvmOverloads
        fun startDownloadForegroundService(
            context: Context,
            modelId: String,
            downloadUrl: String? = null,
            destinationPath: String? = null
        ): Boolean {
            val ownerKey = workerOwnerKey(modelId)
            val trimmedModelId = modelId.trim()
            val turnLabel = if (trimmedModelId.isNotEmpty()) {
                "$DOWNLOAD_TURN_ID_PREFIX$trimmedModelId"
            } else {
                ownerKey
            }
            val intent = Intent(context, FerrislmForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_OWNER_KEY, ownerKey)
                putExtra(EXTRA_TURN_ID, turnLabel)
                if (modelId.isNotEmpty()) {
                    putExtra(EXTRA_MODEL_ID, modelId)
                }
                if (!downloadUrl.isNullOrEmpty()) {
                    putExtra(EXTRA_DOWNLOAD_URL, downloadUrl)
                }
                if (!destinationPath.isNullOrEmpty()) {
                    putExtra(EXTRA_DESTINATION_PATH, destinationPath)
                }
            }
            return try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
                true
            } catch (err: Exception) {
                Log.w(
                    LOG_TAG,
                    "startForegroundService denied by OS for download=$modelId: ${err.message}",
                    err
                )
                false
            }
        }

        @JvmStatic
        fun stopDownloadForegroundService(context: Context, modelId: String): Boolean {
            val ownerKey = workerOwnerKey(modelId)
            val intent = Intent(context, FerrislmForegroundService::class.java).apply {
                action = ACTION_STOP
                putExtra(EXTRA_OWNER_KEY, ownerKey)
                if (modelId.isNotEmpty()) {
                    putExtra(EXTRA_MODEL_ID, modelId)
                }
            }
            return try {
                context.startService(intent)
                true
            } catch (err: Exception) {
                Log.w(
                    LOG_TAG,
                    "stop foreground service skipped for download=$modelId: ${err.message}",
                    err
                )
                if (!hasOtherActiveLeases(ownerKey)) {
                    try {
                        context.stopService(Intent(context, FerrislmForegroundService::class.java))
                    } catch (stopErr: Exception) {
                        Log.w(
                            LOG_TAG,
                            "stopService fallback failed for download=$modelId: ${stopErr.message}",
                            stopErr
                        )
                    }
                }
                false
            }
        }
    }
}
