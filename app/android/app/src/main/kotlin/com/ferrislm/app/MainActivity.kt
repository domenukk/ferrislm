package com.ferrislm.app

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.annotation.NonNull
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import com.ferrislm.app.bridge.BridgeWireProtocol
import com.ferrislm.app.bridge.CameraCaptureMethod
import com.ferrislm.app.bridge.ClipboardBridgeHelper
import com.ferrislm.app.bridge.ClusterPowerNetworkHelper
import com.ferrislm.app.bridge.FerrislmDownloadWorker
import com.ferrislm.app.bridge.MemoryLimiterMethod
import com.ferrislm.app.bridge.RuntimePermissionMethod
import com.ferrislm.app.bridge.RuntimePermissionStatus
import com.ferrislm.app.bridge.TtsChannelMethod
import com.ferrislm.app.service.FerrislmForegroundService
import com.ferrislm.app.service.ScheduledScriptWakeupPlugin
import com.ferrislm.app.storage.StorageAccessPlugin
import java.util.concurrent.Executor
import java.util.function.Consumer

object FerrislmMemoryLimiterBridge {
    const val CHANNEL_NAME = "com.ferrislm.app/memory_limiter"

    @Volatile
    var channel: MethodChannel? = null

    @Volatile
    var serviceChannel: MethodChannel? = null

    fun notifyTrimMemory(level: Int, source: String) {
        channel?.invokeMethod(
            "onTrimMemory",
            mapOf(
                "level" to level,
                "source" to source
            )
        )
    }

    fun notifyProfilingAnomaly(details: String) {
        channel?.invokeMethod(
            "onProfilingAnomaly",
            mapOf(
                "triggerType" to "ProfilingTrigger.TRIGGER_TYPE_ANOMALY",
                "details" to details
            )
        )
    }

    fun notifyServerStoppedFromNotification() {
        serviceChannel?.invokeMethod("onServerStoppedFromNotification", emptyMap<String, Any>())
    }

    fun notifyWorkspaceServerStoppedFromNotification() {
        serviceChannel?.invokeMethod("onWorkspaceServerStoppedFromNotification", emptyMap<String, Any>())
    }
}

class MainActivity : FlutterActivity() {
    private var ttsEngine: android.speech.tts.TextToSpeech? = null
    private var ttsSpeechRate: Float = 1.0f
    private val ttsPendingLock = Any()
    private var pendingTtsUtteranceId: String? = null
    private var pendingTtsResult: MethodChannel.Result? = null
    private var pendingCameraResult: MethodChannel.Result? = null
    private var pendingCameraIsVideo: Boolean = false
    private var pendingCameraOutputFile: java.io.File? = null
    private val activeTurnOwnerKeys: MutableSet<String> = mutableSetOf()
    private var isTurnActive: Boolean = false
    private var explicitKeepScreenAwake: Boolean = false
    private var isEmbeddedServerRunning: Boolean = false
    private var isServerForegroundServiceActive: Boolean = false
    private var isWorkspaceServerForegroundActive: Boolean = false
    private var serverKeepScreenOn: Boolean = false
    private var serverDimScreen: Boolean = false
    private var lastServerBindUrl: String = DEFAULT_BIND_URL
    private var lastServerBindScope: String = DEFAULT_BIND_SCOPE
    private var lastServerPort: Int = DEFAULT_SERVER_PORT
    private var lastServerActiveSlots: Int = 0
    private var lastServerEnableMdns: Boolean = true
    private var deepLinkChannel: MethodChannel? = null
    @Volatile
    private var pendingDeepLinkUri: String? = null
    private val nextPermRequestCode = java.util.concurrent.atomic.AtomicInteger(INITIAL_PERM_REQUEST_CODE)
    private val pendingPermissionCallbacks =
        java.util.concurrent.ConcurrentHashMap<Int, (RuntimePermissionStatus) -> Unit>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        com.ferrislm.app.bridge.HostDeviceBridgePlugin.attachActivity(this, intent)
        HeadlessWebViewBridge.register(applicationContext)
        forwardFlmDeepLinkIntent(intent)
        // Permissions are requested Just-In-Time (JIT) when the user initiates voice,
        // camera, media attachment, background service, or device tool actions.
    }

    private fun forwardFlmDeepLinkIntent(intent: Intent?) {
        val data = intent?.data
        val rawUri = if (data != null &&
            (FLM_DEEPLINK_SCHEME.equals(data.scheme, ignoreCase = true) ||
                FERRISLM_DEEPLINK_SCHEME.equals(data.scheme, ignoreCase = true))
        ) {
            data.toString()
        } else {
            com.ferrislm.app.bridge.HostDeviceBridgePlugin.buildAssistChatDeepLinkUri(intent)
        } ?: return
        val ch = deepLinkChannel
        if (ch != null) {
            runOnUiThread {
                ch.invokeMethod(METHOD_ON_DEEP_LINK, rawUri)
            }
        } else {
            pendingDeepLinkUri = rawUri
        }
    }

    private fun syncKeepScreenOnFlag() {
        runOnUiThread {
            if (isTurnActive || explicitKeepScreenAwake || serverKeepScreenOn) {
                window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            } else {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
            val targetBrightness = if (serverKeepScreenOn && serverDimScreen) {
                ClusterPowerNetworkHelper.CLUSTER_DIM_SCREEN_BRIGHTNESS
            } else {
                WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            }
            val attrs = window.attributes
            if (attrs.screenBrightness != targetBrightness) {
                attrs.screenBrightness = targetBrightness
                window.attributes = attrs
            }
        }
    }

    private fun applyClusterScreenPolicyFromArgs(call: MethodCall) {
        call.argument<Boolean>(ARG_KEEP_SCREEN_ON)?.let { keepOn ->
            serverKeepScreenOn = keepOn
            if (!keepOn) {
                serverDimScreen = false
            }
        }
        call.argument<Boolean>(ARG_DIM_SCREEN)?.let { dim ->
            serverDimScreen = serverKeepScreenOn && dim
        }
        syncKeepScreenOnFlag()
    }

    private fun startOrUpdateServerForegroundService(isInitialStart: Boolean): Boolean {
        val actionName = if (isInitialStart || !isServerForegroundServiceActive) {
            FerrislmForegroundService.ACTION_START_SERVER
        } else {
            FerrislmForegroundService.ACTION_UPDATE_SERVER
        }
        val intent = Intent(this, FerrislmForegroundService::class.java).apply {
            action = actionName
            putExtra(FerrislmForegroundService.EXTRA_BIND_URL, lastServerBindUrl)
            putExtra(FerrislmForegroundService.EXTRA_BIND_SCOPE, lastServerBindScope)
            putExtra(FerrislmForegroundService.EXTRA_ACTIVE_SLOTS, lastServerActiveSlots)
            putExtra(FerrislmForegroundService.EXTRA_PORT, lastServerPort)
            putExtra(FerrislmForegroundService.EXTRA_ENABLE_MDNS, lastServerEnableMdns)
        }
        return try {
            startForegroundService(intent)
            isServerForegroundServiceActive = true
            true
        } catch (err: Exception) {
            android.util.Log.w(
                LOG_TAG,
                "startOrUpdateServerForegroundService ($actionName) denied by OS: ${err.message}",
                err
            )
            false
        }
    }

    private fun stopServerForegroundServiceInternal(): Boolean {
        isServerForegroundServiceActive = false
        val intent = Intent(this, FerrislmForegroundService::class.java).apply {
            action = FerrislmForegroundService.ACTION_STOP_SERVER
            putExtra(FerrislmForegroundService.EXTRA_FROM_NOTIFICATION, false)
        }
        return try {
            startService(intent)
            true
        } catch (err: Exception) {
            android.util.Log.w(
                LOG_TAG,
                "stopServerService startService skipped; falling back to stopService: ${err.message}",
                err
            )
            stopService(Intent(this, FerrislmForegroundService::class.java))
            false
        }
    }

    private fun handleClusterWorkerServiceCall(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            METHOD_START_SERVER_SERVICE, METHOD_START_SERVER_FOREGROUND -> {
                lastServerBindUrl = call.argument<String>(ARG_BIND_URL) ?: DEFAULT_BIND_URL
                lastServerBindScope = call.argument<String>(ARG_BIND_SCOPE) ?: DEFAULT_BIND_SCOPE
                lastServerActiveSlots = call.argument<Int>(ARG_ACTIVE_SLOTS) ?: 0
                lastServerPort = call.argument<Int>(ARG_PORT) ?: DEFAULT_SERVER_PORT
                lastServerEnableMdns = call.argument<Boolean>(ARG_ENABLE_MDNS)
                    ?: call.argument<Boolean>(ARG_ENABLE_LAN_MDNS_DISCOVERY)
                    ?: true
                val wantsForegroundLocks = call.argument<Boolean>(ARG_FOREGROUND_SERVICE_LOCKS) ?: true
                isEmbeddedServerRunning = true
                applyClusterScreenPolicyFromArgs(call)
                val ok = if (wantsForegroundLocks) {
                    startOrUpdateServerForegroundService(isInitialStart = true)
                } else {
                    if (isServerForegroundServiceActive) {
                        stopServerForegroundServiceInternal()
                    }
                    true
                }
                result.success(ok)
                return true
            }
            METHOD_UPDATE_SERVER_FOREGROUND, METHOD_UPDATE_MOBILE_SERVING_POLICY -> {
                call.argument<String>(ARG_BIND_URL)?.let { lastServerBindUrl = it }
                call.argument<String>(ARG_BIND_SCOPE)?.let { lastServerBindScope = it }
                call.argument<Int>(ARG_ACTIVE_SLOTS)?.let { lastServerActiveSlots = it }
                call.argument<Int>(ARG_PORT)?.let { lastServerPort = it }
                val updatedMdns = call.argument<Boolean>(ARG_ENABLE_MDNS)
                    ?: call.argument<Boolean>(ARG_ENABLE_LAN_MDNS_DISCOVERY)
                if (updatedMdns != null) {
                    lastServerEnableMdns = updatedMdns
                }
                applyClusterScreenPolicyFromArgs(call)
                val wantsForegroundLocks = call.argument<Boolean>(ARG_FOREGROUND_SERVICE_LOCKS) ?: true
                val ok = if (!isEmbeddedServerRunning) {
                    true
                } else if (wantsForegroundLocks) {
                    startOrUpdateServerForegroundService(isInitialStart = false)
                } else {
                    stopServerForegroundServiceInternal()
                }
                result.success(ok)
                return true
            }
            METHOD_STOP_SERVER_SERVICE, METHOD_STOP_SERVER_FOREGROUND -> {
                isEmbeddedServerRunning = false
                serverKeepScreenOn = false
                serverDimScreen = false
                syncKeepScreenOnFlag()
                result.success(stopServerForegroundServiceInternal())
                return true
            }
            METHOD_SET_CLUSTER_WORKER_SCREEN_POLICY -> {
                val keepOn = call.argument<Boolean>(ARG_KEEP_SCREEN_ON) ?: false
                val dim = call.argument<Boolean>(ARG_DIM_SCREEN) ?: false
                serverKeepScreenOn = keepOn
                serverDimScreen = keepOn && dim
                syncKeepScreenOnFlag()
                result.success(true)
                return true
            }
            METHOD_GET_CLUSTER_WORKER_TELEMETRY -> {
                result.success(
                    ClusterPowerNetworkHelper.readClusterTelemetry(
                        context = this,
                        keepScreenOn = serverKeepScreenOn,
                        dimScreen = serverKeepScreenOn && serverDimScreen
                    )
                )
                return true
            }
            else -> return false
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        com.ferrislm.app.bridge.HostDeviceBridgePlugin.attachActivity(this, intent)
        forwardFlmDeepLinkIntent(intent)
    }

    private fun resolveEffectiveAndroidPermissions(rawPermissions: List<String>): List<String> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            return rawPermissions.mapNotNull { perm ->
                when (perm) {
                    android.Manifest.permission.POST_NOTIFICATIONS -> null
                    android.Manifest.permission.READ_MEDIA_IMAGES,
                    android.Manifest.permission.READ_MEDIA_VIDEO,
                    android.Manifest.permission.READ_MEDIA_AUDIO ->
                        android.Manifest.permission.READ_EXTERNAL_STORAGE
                    else -> perm
                }
            }.distinct()
        }
        return rawPermissions
    }

    private fun arePermissionsGranted(rawPermissions: List<String>): Boolean {
        val effective = resolveEffectiveAndroidPermissions(rawPermissions)
        return effective.all { perm ->
            checkSelfPermission(perm) == android.content.pm.PackageManager.PERMISSION_GRANTED
        }
    }

    private fun requestPermissionsJustInTime(
        rawPermissions: List<String>,
        onComplete: (RuntimePermissionStatus) -> Unit
    ) {
        val effective = resolveEffectiveAndroidPermissions(rawPermissions)
        val missing = effective.filter { perm ->
            checkSelfPermission(perm) != android.content.pm.PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            onComplete(RuntimePermissionStatus.GRANTED)
            return
        }
        val reqCode = nextPermRequestCode.incrementAndGet()
        pendingPermissionCallbacks[reqCode] = onComplete
        requestPermissions(missing.toTypedArray(), reqCode)
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val callback = pendingPermissionCallbacks.remove(requestCode)
        if (callback != null) {
            val allGranted = grantResults.isNotEmpty() && grantResults.all {
                it == android.content.pm.PackageManager.PERMISSION_GRANTED
            }
            if (allGranted) {
                callback(RuntimePermissionStatus.GRANTED)
                return
            }
            val anyPermanentlyDenied = permissions.indices.any { idx ->
                val result = grantResults.getOrElse(idx) {
                    android.content.pm.PackageManager.PERMISSION_DENIED
                }
                result != android.content.pm.PackageManager.PERMISSION_GRANTED &&
                    !shouldShowRequestPermissionRationale(permissions[idx])
            }
            callback(
                if (anyPermanentlyDenied) {
                    RuntimePermissionStatus.PERMANENTLY_DENIED
                } else {
                    RuntimePermissionStatus.DENIED
                }
            )
        }
    }

    private fun requestMissingRuntimePermissions(): List<String> {
        val requiredPermissions = mutableListOf(
            android.Manifest.permission.RECORD_AUDIO,
            android.Manifest.permission.CAMERA
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            requiredPermissions.add(android.Manifest.permission.POST_NOTIFICATIONS)
            requiredPermissions.add(android.Manifest.permission.READ_MEDIA_IMAGES)
            requiredPermissions.add(android.Manifest.permission.READ_MEDIA_VIDEO)
            requiredPermissions.add(android.Manifest.permission.READ_MEDIA_AUDIO)
        } else {
            requiredPermissions.add(android.Manifest.permission.READ_EXTERNAL_STORAGE)
        }
        val missing = requiredPermissions.filter { perm ->
            checkSelfPermission(perm) != android.content.pm.PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            requestPermissions(missing.toTypedArray(), REQUEST_CODE_ALL_PERMISSIONS)
        }
        return missing
    }

    override fun onDestroy() {
        activeTurnOwnerKeys.clear()
        isTurnActive = false
        explicitKeepScreenAwake = false
        serverKeepScreenOn = false
        serverDimScreen = false
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val attrs = window.attributes
        if (attrs.screenBrightness != WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE) {
            attrs.screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            window.attributes = attrs
        }
        HeadlessWebViewBridge.unregister()
        completePendingTtsResult(null)
        ttsEngine?.stop()
        ttsEngine?.shutdown()
        ttsEngine = null
        super.onDestroy()
    }

    override fun configureFlutterEngine(@NonNull flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        SandboxWebViewPlatformViewFactory.register(flutterEngine)
        flutterEngine.plugins.add(StorageAccessPlugin())
        flutterEngine.plugins.add(ScheduledScriptWakeupPlugin())
        flutterEngine.plugins.add(com.ferrislm.app.bridge.HostDeviceBridgePlugin())
        flutterEngine.plugins.add(com.ferrislm.app.bridge.PlatformPickerLauncherPlugin())

        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            RUNTIME_PERMISSIONS_CHANNEL
        ).setMethodCallHandler { call, result ->
            val rawList = call.argument<List<String>>(BridgeWireProtocol.PERM_ARG_ANDROID_PERMISSIONS)
                ?: emptyList()
            val kind = call.argument<String>(BridgeWireProtocol.PERM_ARG_KIND)
                ?: BridgeWireProtocol.PERM_DEFAULT_KIND
            when (RuntimePermissionMethod.fromWire(call.method)) {
                RuntimePermissionMethod.CHECK_PERMISSION -> {
                    val status = if (arePermissionsGranted(rawList)) {
                        RuntimePermissionStatus.GRANTED
                    } else {
                        RuntimePermissionStatus.DENIED
                    }
                    result.success(
                        mapOf(
                            BridgeWireProtocol.PERM_KEY_STATUS to status.wireName,
                            BridgeWireProtocol.PERM_KEY_KIND to kind
                        )
                    )
                }
                RuntimePermissionMethod.REQUEST_PERMISSION -> {
                    requestPermissionsJustInTime(rawList) { status ->
                        val message = when (status) {
                            RuntimePermissionStatus.GRANTED -> null
                            RuntimePermissionStatus.PERMANENTLY_DENIED ->
                                "Android $kind permission was permanently denied. Enable it in system App Settings."
                            RuntimePermissionStatus.DENIED -> "Android $kind permission was denied."
                        }
                        result.success(
                            mapOf(
                                BridgeWireProtocol.PERM_KEY_STATUS to status.wireName,
                                BridgeWireProtocol.PERM_KEY_KIND to kind,
                                BridgeWireProtocol.PERM_KEY_MESSAGE to message
                            )
                        )
                    }
                }
                null -> result.notImplemented()
            }
        }

        for (ttsChannelName in listOf(TTS_CHANNEL, NAMESPACED_TTS_CHANNEL)) {
            MethodChannel(flutterEngine.dartExecutor.binaryMessenger, ttsChannelName)
                .setMethodCallHandler { call, result ->
                    when (TtsChannelMethod.fromWire(call.method)) {
                        TtsChannelMethod.SET_SPEECH_RATE -> {
                            val rawRate = (call.arguments as? Number)?.toFloat()
                                ?: call.argument<Number>(BridgeWireProtocol.TTS_ARG_RATE)?.toFloat()
                                ?: 1.0f
                            ttsSpeechRate = rawRate.coerceIn(0.25f, 4.0f)
                            ttsEngine?.setSpeechRate(ttsSpeechRate)
                            result.success(1)
                        }
                        TtsChannelMethod.SPEAK -> {
                            val text = (call.arguments as? String)
                                ?: call.argument<String>(BridgeWireProtocol.TTS_ARG_TEXT)
                                ?: ""
                            val explicitRate = (call.arguments as? Map<*, *>)
                                ?.get(BridgeWireProtocol.TTS_ARG_RATE)
                                ?.let { it as? Number }
                                ?.toFloat()
                            if (explicitRate != null) {
                                ttsSpeechRate = explicitRate.coerceIn(0.25f, 4.0f)
                            }
                            speakWithAndroidTts(text, result)
                        }
                        TtsChannelMethod.STOP -> {
                            ttsEngine?.stop()
                            completePendingTtsResult(null)
                            result.success(1)
                        }
                        null -> result.notImplemented()
                    }
                }
        }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CAMERA_CAPTURE_CHANNEL)
            .setMethodCallHandler { call, result ->
                when (CameraCaptureMethod.fromWire(call.method)) {
                    CameraCaptureMethod.CAPTURE_PHOTO -> startAndroidCameraCapture(isVideo = false, result = result)
                    CameraCaptureMethod.CAPTURE_VIDEO -> startAndroidCameraCapture(isVideo = true, result = result)
                    null -> result.notImplemented()
                }
            }

        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            ClipboardBridgeHelper.CHANNEL_NAME
        ).setMethodCallHandler { call, result ->
            ClipboardBridgeHelper.handleMethodCall(this, call, result)
        }

        val foregroundServiceChannel = MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            FOREGROUND_SERVICE_CHANNEL
        )
        foregroundServiceChannel.setMethodCallHandler { call, result ->
            if (!handleClusterWorkerServiceCall(call, result)) {
                result.notImplemented()
            }
        }

        val serviceMethodChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, SERVICE_CHANNEL)
        FerrislmMemoryLimiterBridge.serviceChannel = serviceMethodChannel
        serviceMethodChannel.setMethodCallHandler { call, result ->
            if (handleClusterWorkerServiceCall(call, result)) {
                return@setMethodCallHandler
            }
            when (call.method) {
                METHOD_START_TURN_SERVICE -> {
                    val turnId = call.argument<String>(ARG_TURN_ID) ?: ""
                    val ownerKey = call.argument<String>(ARG_OWNER_KEY)
                        ?.trim()
                        ?.takeIf { it.isNotEmpty() }
                        ?: FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY
                    activeTurnOwnerKeys.add(ownerKey)
                    isTurnActive = activeTurnOwnerKeys.isNotEmpty()
                    syncKeepScreenOnFlag()
                    val intent = Intent(this, FerrislmForegroundService::class.java).apply {
                        action = FerrislmForegroundService.ACTION_START
                        putExtra(FerrislmForegroundService.EXTRA_TURN_ID, turnId)
                        putExtra(FerrislmForegroundService.EXTRA_OWNER_KEY, ownerKey)
                    }
                    try {
                        startForegroundService(intent)
                        result.success(true)
                    } catch (err: Exception) {
                        android.util.Log.w(
                            LOG_TAG,
                            "startTurnService denied by OS for turn=$turnId: ${err.message}",
                            err
                        )
                        result.success(false)
                    }
                }
                METHOD_STOP_TURN_SERVICE -> {
                    val forceStopAll = call.argument<Boolean>(ARG_FORCE_STOP_ALL) ?: false
                    val ownerKey = call.argument<String>(ARG_OWNER_KEY)
                        ?.trim()
                        ?.takeIf { it.isNotEmpty() }
                        ?: FerrislmForegroundService.DEFAULT_TURN_OWNER_KEY
                    if (forceStopAll) {
                        activeTurnOwnerKeys.clear()
                    } else {
                        activeTurnOwnerKeys.remove(ownerKey)
                    }
                    isTurnActive = activeTurnOwnerKeys.isNotEmpty()
                    syncKeepScreenOnFlag()
                    val intent = Intent(this, FerrislmForegroundService::class.java).apply {
                        action = FerrislmForegroundService.ACTION_STOP
                        if (forceStopAll) {
                            putExtra(FerrislmForegroundService.EXTRA_FORCE_STOP_ALL, true)
                        } else {
                            putExtra(FerrislmForegroundService.EXTRA_OWNER_KEY, ownerKey)
                        }
                    }
                    try {
                        startService(intent)
                        result.success(true)
                    } catch (err: Exception) {
                        android.util.Log.w(
                            LOG_TAG,
                            "stopTurnService startService skipped; falling back to stopService: ${err.message}",
                            err
                        )
                        if (!isServerForegroundServiceActive &&
                            !isWorkspaceServerForegroundActive &&
                            !isTurnActive &&
                            (forceStopAll || !FerrislmForegroundService.hasOtherActiveLeases(ownerKey))
                        ) {
                            stopService(Intent(this, FerrislmForegroundService::class.java))
                        }
                        result.success(false)
                    }
                }
                METHOD_START_WORKSPACE_SERVER_SERVICE -> {
                    val port = call.argument<Int>(ARG_PORT) ?: DEFAULT_SERVER_PORT
                    val bindUrl = call.argument<String>(ARG_BIND_URL) ?: "http://127.0.0.1:$port"
                    isWorkspaceServerForegroundActive = true
                    val intent = Intent(this, FerrislmForegroundService::class.java).apply {
                        action = FerrislmForegroundService.ACTION_START_WORKSPACE_SERVER
                        putExtra(FerrislmForegroundService.EXTRA_PORT, port)
                        putExtra(FerrislmForegroundService.EXTRA_BIND_URL, bindUrl)
                    }
                    try {
                        startForegroundService(intent)
                        result.success(true)
                    } catch (err: Exception) {
                        android.util.Log.w(
                            LOG_TAG,
                            "startWorkspaceServerService denied by OS for port=$port: ${err.message}",
                            err
                        )
                        result.success(false)
                    }
                }
                METHOD_STOP_WORKSPACE_SERVER_SERVICE -> {
                    isWorkspaceServerForegroundActive = false
                    val intent = Intent(this, FerrislmForegroundService::class.java).apply {
                        action = FerrislmForegroundService.ACTION_STOP_WORKSPACE_SERVER
                        putExtra(FerrislmForegroundService.EXTRA_FROM_NOTIFICATION, false)
                    }
                    try {
                        startService(intent)
                        result.success(true)
                    } catch (err: Exception) {
                        android.util.Log.w(
                            LOG_TAG,
                            "stopWorkspaceServerService startService skipped: ${err.message}",
                            err
                        )
                        if (!isTurnActive && !isServerForegroundServiceActive) {
                            stopService(Intent(this, FerrislmForegroundService::class.java))
                        }
                        result.success(false)
                    }
                }
                METHOD_SET_KEEP_SCREEN_AWAKE -> {
                    val enabled = call.argument<Boolean>(ARG_ENABLED)
                        ?: (call.arguments as? Boolean)
                        ?: false
                    explicitKeepScreenAwake = enabled
                    syncKeepScreenOnFlag()
                    result.success(true)
                }
                METHOD_ENQUEUE_MODEL_DOWNLOAD -> {
                    val modelId = call.argument<String>(ARG_MODEL_ID) ?: ""
                    val downloadUrl = call.argument<String>(ARG_DOWNLOAD_URL) ?: ""
                    val destinationPath = call.argument<String>(ARG_DESTINATION_PATH) ?: ""
                    val allowMetered = call.argument<Boolean>(ARG_ALLOW_METERED) ?: false
                    result.success(
                        FerrislmDownloadWorker.enqueue(
                            this,
                            modelId,
                            downloadUrl,
                            destinationPath,
                            null,
                            allowMetered
                        )
                    )
                }
                METHOD_CANCEL_MODEL_DOWNLOAD -> {
                    val modelId = call.argument<String>(ARG_MODEL_ID) ?: ""
                    result.success(FerrislmDownloadWorker.cancel(this, modelId))
                }
                METHOD_GET_STORAGE_STATS -> {
                    Thread {
                        val stats = queryStorageStats()
                        runOnUiThread {
                            result.success(stats)
                        }
                    }.start()
                }
                METHOD_SHARE_TEXT -> {
                    val text = call.argument<String>(ARG_TEXT) ?: ""
                    val title = call.argument<String>(ARG_TITLE) ?: ""
                    val sendIntent = Intent(Intent.ACTION_SEND).apply {
                        type = MIME_TEXT_PLAIN
                        putExtra(Intent.EXTRA_TEXT, text)
                        if (title.isNotEmpty()) {
                            putExtra(Intent.EXTRA_SUBJECT, title)
                        }
                    }
                    val chooser = Intent.createChooser(sendIntent, title.ifEmpty { null })
                    startActivity(chooser)
                    result.success(true)
                }
                METHOD_ENSURE_PERMISSIONS -> {
                    val requested = requestMissingRuntimePermissions()
                    result.success(requested)
                }
                else -> result.notImplemented()
            }
        }

        val memoryChannel = MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            MEMORY_LIMITER_CHANNEL
        )
        FerrislmMemoryLimiterBridge.channel = memoryChannel
        memoryChannel.setMethodCallHandler { call, result ->
            when (MemoryLimiterMethod.fromWire(call.method)) {
                MemoryLimiterMethod.GET_HISTORICAL_EXIT_REASONS -> {
                    result.success(queryHistoricalExitReasons())
                }
                null -> result.notImplemented()
            }
        }

        val dlChannel = MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            DEEPLINK_CHANNEL
        )
        deepLinkChannel = dlChannel
        dlChannel.setMethodCallHandler { call, result ->
            when (call.method) {
                METHOD_CONSUME_INITIAL_DEEP_LINK -> {
                    val uri = pendingDeepLinkUri
                    pendingDeepLinkUri = null
                    result.success(uri)
                }
                else -> result.notImplemented()
            }
        }
        pendingDeepLinkUri?.let { buffered ->
            pendingDeepLinkUri = null
            runOnUiThread {
                dlChannel.invokeMethod(METHOD_ON_DEEP_LINK, buffered)
            }
        }

        if (Build.VERSION.SDK_INT >= 35) {
            registerProfilingManagerAnomalyTrigger()
        }
    }

    private fun completePendingTtsResult(matchingUtteranceId: String?) {
        val toComplete: MethodChannel.Result? = synchronized(ttsPendingLock) {
            if (matchingUtteranceId != null && pendingTtsUtteranceId != matchingUtteranceId) {
                return
            }
            val current = pendingTtsResult
            pendingTtsResult = null
            pendingTtsUtteranceId = null
            current
        }
        if (toComplete != null) {
            runOnUiThread {
                try {
                    toComplete.success(1)
                } catch (err: IllegalStateException) {
                    android.util.Log.d(LOG_TAG, "TTS MethodChannel.Result already replied: ${err.message}")
                }
            }
        }
    }

    private fun attachAndroidTtsProgressListener(engine: android.speech.tts.TextToSpeech) {
        engine.setOnUtteranceProgressListener(object : android.speech.tts.UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) {
                completePendingTtsResult(utteranceId)
            }
            @Deprecated("Deprecated in Android API 21")
            override fun onError(utteranceId: String?) {
                completePendingTtsResult(utteranceId)
            }
            override fun onError(utteranceId: String?, errorCode: Int) {
                android.util.Log.w(LOG_TAG, "Android TTS utterance error ($errorCode) for $utteranceId")
                completePendingTtsResult(utteranceId)
            }
            override fun onStop(utteranceId: String?, interrupted: Boolean) {
                completePendingTtsResult(utteranceId)
            }
        })
    }

    private fun enqueueAndroidUtterance(
        engine: android.speech.tts.TextToSpeech,
        text: String,
        result: MethodChannel.Result
    ) {
        val utteranceId = "flm_utt_${System.nanoTime()}"
        completePendingTtsResult(null)
        synchronized(ttsPendingLock) {
            pendingTtsUtteranceId = utteranceId
            pendingTtsResult = result
        }
        engine.setSpeechRate(ttsSpeechRate)
        val status = engine.speak(
            text,
            android.speech.tts.TextToSpeech.QUEUE_FLUSH,
            null,
            utteranceId
        )
        if (status != android.speech.tts.TextToSpeech.SUCCESS) {
            completePendingTtsResult(utteranceId)
        }
    }

    private fun speakWithAndroidTts(text: String, result: MethodChannel.Result) {
        if (text.isBlank()) {
            result.success(1)
            return
        }
        val existing = ttsEngine
        if (existing != null) {
            enqueueAndroidUtterance(existing, text, result)
            return
        }
        var engineRef: android.speech.tts.TextToSpeech? = null
        engineRef = android.speech.tts.TextToSpeech(this) { status ->
            val initialized = engineRef
            if (status == android.speech.tts.TextToSpeech.SUCCESS && initialized != null) {
                initialized.language = java.util.Locale.getDefault()
                attachAndroidTtsProgressListener(initialized)
                enqueueAndroidUtterance(initialized, text, result)
            } else {
                android.util.Log.w(LOG_TAG, "Android TextToSpeech init failed with status=$status")
                runOnUiThread {
                    try {
                        result.success(0)
                    } catch (err: IllegalStateException) {
                        android.util.Log.d(LOG_TAG, "TTS init result already replied: ${err.message}")
                    }
                }
            }
        }
        ttsEngine = engineRef
    }

    private fun cleanupCameraOutputFile(file: java.io.File?) {
        if (file != null && file.exists() && !file.delete()) {
            android.util.Log.d(LOG_TAG, "Unable to delete temporary camera capture file: ${file.absolutePath}")
        }
    }

    private fun startAndroidCameraCapture(isVideo: Boolean, result: MethodChannel.Result) {
        val requiredPerms = if (isVideo) {
            listOf(
                android.Manifest.permission.CAMERA,
                android.Manifest.permission.RECORD_AUDIO
            )
        } else {
            listOf(android.Manifest.permission.CAMERA)
        }
        requestPermissionsJustInTime(requiredPerms) { permStatus ->
            if (permStatus != RuntimePermissionStatus.GRANTED) {
                result.error(
                    "PERMISSION_DENIED",
                    if (isVideo) {
                        "Camera and Microphone permissions are required for video capture."
                    } else {
                        "Camera permission is required for photo capture."
                    },
                    null
                )
                return@requestPermissionsJustInTime
            }
            val action = if (isVideo) {
                android.provider.MediaStore.ACTION_VIDEO_CAPTURE
            } else {
                android.provider.MediaStore.ACTION_IMAGE_CAPTURE
            }
            val intent = Intent(action)
            if (intent.resolveActivity(packageManager) == null) {
                result.error(
                    "CAMERA_UNAVAILABLE",
                    "No camera capture activity available on this device.",
                    null
                )
                return@requestPermissionsJustInTime
            }
            cleanupCameraOutputFile(pendingCameraOutputFile)
            pendingCameraOutputFile = null
            if (!isVideo) {
                try {
                    val captureDir = java.io.File(cacheDir, CAMERA_CAPTURE_CACHE_SUBDIR).apply {
                        if (!exists()) mkdirs()
                    }
                    val photoFile = java.io.File(
                        captureDir,
                        "camera_photo_${System.currentTimeMillis()}.jpg"
                    )
                    val outputUri = androidx.core.content.FileProvider.getUriForFile(
                        this,
                        "${packageName}${FILE_PROVIDER_AUTHORITY_SUFFIX}",
                        photoFile
                    )
                    intent.putExtra(android.provider.MediaStore.EXTRA_OUTPUT, outputUri)
                    intent.addFlags(
                        Intent.FLAG_GRANT_WRITE_URI_PERMISSION or
                            Intent.FLAG_GRANT_READ_URI_PERMISSION
                    )
                    intent.clipData = android.content.ClipData.newRawUri(
                        "camera_photo_output",
                        outputUri
                    )
                    pendingCameraOutputFile = photoFile
                } catch (err: Exception) {
                    android.util.Log.w(
                        LOG_TAG,
                        "FileProvider EXTRA_OUTPUT setup failed; falling back to camera intent result: ${err.message}",
                        err
                    )
                    pendingCameraOutputFile = null
                }
            }
            pendingCameraResult = result
            pendingCameraIsVideo = isVideo
            try {
                startActivityForResult(intent, REQUEST_CODE_CAMERA_CAPTURE)
            } catch (err: Exception) {
                pendingCameraResult = null
                cleanupCameraOutputFile(pendingCameraOutputFile)
                pendingCameraOutputFile = null
                result.error("CAMERA_CAPTURE_FAILED", err.message, null)
            }
        }
    }

    @Suppress("DEPRECATION")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (com.ferrislm.app.bridge.HostDeviceBridgePlugin.handleActivityResult(
                requestCode,
                resultCode,
                data
            )
        ) {
            return
        }
        if (requestCode == REQUEST_CODE_CAMERA_CAPTURE) {
            val callback = pendingCameraResult
            val isVideo = pendingCameraIsVideo
            val outputFile = pendingCameraOutputFile
            pendingCameraResult = null
            pendingCameraOutputFile = null
            if (callback == null) {
                cleanupCameraOutputFile(outputFile)
                return
            }
            if (resultCode != android.app.Activity.RESULT_OK) {
                cleanupCameraOutputFile(outputFile)
                callback.success(null)
                return
            }
            try {
                if (outputFile != null && outputFile.isFile && outputFile.length() > 0L) {
                    val bytes = outputFile.readBytes()
                    if (bytes.isNotEmpty()) {
                        callback.success(
                            mapOf(
                                "bytes" to bytes,
                                "filename" to if (isVideo) "camera_video.mp4" else "camera_photo.jpg"
                            )
                        )
                        return
                    }
                }
                val uri = data?.data
                if (uri != null) {
                    val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                    if (bytes != null && bytes.isNotEmpty()) {
                        callback.success(
                            mapOf(
                                "bytes" to bytes,
                                "filename" to if (isVideo) "camera_video.mp4" else "camera_photo.jpg"
                            )
                        )
                        return
                    }
                }
                val bmp = data?.extras?.get("data") as? android.graphics.Bitmap
                if (bmp != null) {
                    val out = java.io.ByteArrayOutputStream()
                    bmp.compress(android.graphics.Bitmap.CompressFormat.JPEG, 92, out)
                    callback.success(
                        mapOf(
                            "bytes" to out.toByteArray(),
                            "filename" to "camera_photo.jpg"
                        )
                    )
                    return
                }
                callback.success(null)
            } catch (err: Exception) {
                callback.error("CAMERA_CAPTURE_FAILED", err.message, null)
            } finally {
                cleanupCameraOutputFile(outputFile)
            }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        HeadlessWebViewBridge.purgeAllSessions()
        FerrislmMemoryLimiterBridge.notifyTrimMemory(level, "MainActivity")
    }

    private fun queryStorageStats(): Map<String, Any> {
        val statFs = android.os.StatFs(filesDir.absolutePath)
        val candidateRoots = listOf(
            java.io.File(filesDir, "flm_store/models"),
            java.io.File(filesDir, "flm_store"),
            java.io.File(filesDir.parentFile ?: filesDir, "app_flutter/models"),
            java.io.File("/data/local/tmp/models")
        )
        var usedModelBytes = 0L
        val installedIds = mutableSetOf<String>()
        for (root in candidateRoots) {
            if (!root.exists() || !root.isDirectory) continue
            val children = root.listFiles() ?: continue
            for (child in children) {
                if (child.isDirectory) {
                    if (isModelDirectoryComplete(child) && installedIds.add(child.name)) {
                        usedModelBytes += computeDirectoryBytes(child)
                    }
                }
            }
        }
        return mapOf(
            "usedModelBytes" to usedModelBytes,
            "availableBytes" to statFs.availableBytes,
            "totalBytes" to statFs.totalBytes,
            "installedModelsCsv" to installedIds.joinToString(",")
        )
    }

    private fun isModelDirectoryComplete(dir: java.io.File): Boolean {
        val configFile = java.io.File(dir, "config.json")
        if (!configFile.exists()) return false
        try {
            java.io.FileInputStream(configFile).use { stream ->
                if (stream.read() < 0) return false
            }
        } catch (err: Exception) {
            android.util.Log.w("FerrislmStorage", "Skipping unreadable model dir ${dir.absolutePath}: ${err.message}")
            return false
        }
        val singleFile = java.io.File(dir, "model.safetensors")
        if (singleFile.exists() && singleFile.length() > 0L) return true
        val indexFile = java.io.File(dir, "model.safetensors.index.json")
        if (!indexFile.exists() || indexFile.length() == 0L) return false
        return try {
            val json = org.json.JSONObject(indexFile.readText())
            val weightMap = json.optJSONObject("weight_map") ?: return false
            val shards = mutableSetOf<String>()
            val keys = weightMap.keys()
            while (keys.hasNext()) {
                val shardName = weightMap.optString(keys.next(), "")
                if (shardName.isNotEmpty()) {
                    shards.add(shardName)
                }
            }
            if (shards.isEmpty()) return false
            shards.all { shardName ->
                val shardFile = java.io.File(dir, shardName)
                shardFile.exists() && shardFile.length() > 0L
            }
        } catch (e: Exception) {
            android.util.Log.w("MainActivity", "Failed to verify sharded index in ${dir.absolutePath}", e)
            false
        }
    }

    private fun computeDirectoryBytes(dir: java.io.File): Long {
        if (!dir.exists()) return 0L
        if (dir.isFile) return dir.length()
        val children = dir.listFiles() ?: return 0L
        var total = 0L
        for (child in children) {
            total += computeDirectoryBytes(child)
        }
        return total
    }

    private fun queryHistoricalExitReasons(): List<Map<String, Any>> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return emptyList()
        }
        val activityManager = getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            ?: return emptyList()
        val exitInfos = activityManager.getHistoricalProcessExitReasons(packageName, 0, 5)
        return exitInfos.map { info ->
            val description: String? = info.description
            val isAnonSwapKill = description?.contains(
                BridgeWireProtocol.MEMORY_LIMITER_ANON_SWAP_MARKER
            ) == true
            mapOf(
                "reason" to info.reason,
                "description" to (description ?: ""),
                "timestamp" to info.timestamp,
                "pss" to info.pss,
                "rss" to info.rss,
                "isAnonSwapKill" to isAnonSwapKill
            )
        }
    }

    private fun registerProfilingManagerAnomalyTrigger() {
        if (Build.VERSION.SDK_INT >= 35) {
            try {
                // Register ProfilingManager.registerForAllProfilingResults and
                // ProfilingTrigger.TRIGGER_TYPE_ANOMALY via API 35 safe wrapper
                val profilingManagerClass = Class.forName("android.os.ProfilingManager")
                val profilingManager = getSystemService(profilingManagerClass) ?: return
                val consumer = Consumer<Any> { profilingResult ->
                    FerrislmMemoryLimiterBridge.notifyProfilingAnomaly(profilingResult.toString())
                }
                val registerMethod = profilingManagerClass.getMethod(
                    "registerForAllProfilingResults",
                    Executor::class.java,
                    Consumer::class.java
                )
                registerMethod.invoke(profilingManager, mainExecutor, consumer)

                val triggerClass = Class.forName("android.os.ProfilingTrigger")
                val triggerTypeAnomalyField = triggerClass.getDeclaredField("TRIGGER_TYPE_ANOMALY")
                val triggerTypeAnomaly = triggerTypeAnomalyField.getInt(null)
                val builderClass = Class.forName("android.os.ProfilingTrigger\$Builder")
                val builderCtor = builderClass.getConstructor(Int::class.javaPrimitiveType)
                val builder = builderCtor.newInstance(triggerTypeAnomaly)
                val trigger = builderClass.getMethod("build").invoke(builder)
                val addTriggersMethod = profilingManagerClass.getMethod(
                    "addProfilingTriggers",
                    List::class.java
                )
                addTriggersMethod.invoke(profilingManager, listOf(trigger))
            } catch (err: Throwable) {
                android.util.Log.w("FerrisLM", "ProfilingManager anomaly trigger registration skipped", err)
            }
        }
    }

    companion object {
        private const val LOG_TAG = "MainActivity"
        const val SERVICE_CHANNEL = "com.ferrislm.app/service"
        const val FOREGROUND_SERVICE_CHANNEL = "com.ferrislm.app/foreground_service"
        const val MEMORY_LIMITER_CHANNEL = FerrislmMemoryLimiterBridge.CHANNEL_NAME
        const val TTS_CHANNEL = "flutter_tts"
        const val NAMESPACED_TTS_CHANNEL = "com.ferrislm.app/flutter_tts"
        const val CAMERA_CAPTURE_CHANNEL = "com.ferrislm.app/camera_capture"
        const val RUNTIME_PERMISSIONS_CHANNEL = "com.ferrislm.app/runtime_permissions"
        const val DEEPLINK_CHANNEL = "com.ferrislm.app/deeplink"
        const val FLM_DEEPLINK_SCHEME = "flm"
        const val FERRISLM_DEEPLINK_SCHEME = "ferrislm"
        const val METHOD_ON_DEEP_LINK = "onDeepLink"
        const val METHOD_CONSUME_INITIAL_DEEP_LINK = "consumeInitialDeepLink"

        const val METHOD_START_TURN_SERVICE = "startTurnService"
        const val METHOD_STOP_TURN_SERVICE = "stopTurnService"
        const val METHOD_START_WORKSPACE_SERVER_SERVICE = "startWorkspaceServerService"
        const val METHOD_STOP_WORKSPACE_SERVER_SERVICE = "stopWorkspaceServerService"
        const val METHOD_SET_KEEP_SCREEN_AWAKE = "setKeepScreenAwake"
        const val METHOD_START_SERVER_SERVICE = "startServerService"
        const val METHOD_START_SERVER_FOREGROUND = "startServerForeground"
        const val METHOD_UPDATE_SERVER_FOREGROUND = "updateServerForeground"
        const val METHOD_UPDATE_MOBILE_SERVING_POLICY = "updateMobileServingPolicy"
        const val METHOD_STOP_SERVER_SERVICE = "stopServerService"
        const val METHOD_STOP_SERVER_FOREGROUND = "stopServerForeground"
        const val METHOD_SET_CLUSTER_WORKER_SCREEN_POLICY = "setClusterWorkerScreenPolicy"
        const val METHOD_GET_CLUSTER_WORKER_TELEMETRY = "getClusterWorkerTelemetry"
        const val METHOD_ENQUEUE_MODEL_DOWNLOAD = "enqueueModelDownload"
        const val METHOD_CANCEL_MODEL_DOWNLOAD = "cancelModelDownload"
        const val METHOD_GET_STORAGE_STATS = "getStorageStats"
        const val METHOD_SHARE_TEXT = "shareText"
        const val METHOD_ENSURE_PERMISSIONS = "ensurePermissions"

        const val ARG_TURN_ID = "turnId"
        const val ARG_OWNER_KEY = "ownerKey"
        const val ARG_FORCE_STOP_ALL = "forceStopAll"
        const val ARG_ENABLED = "enabled"
        const val ARG_BIND_URL = "bindUrl"
        const val ARG_BIND_SCOPE = "bindScope"
        const val ARG_ACTIVE_SLOTS = "activeSlots"
        const val ARG_PORT = "port"
        const val ARG_ENABLE_MDNS = "enableMdns"
        const val ARG_ENABLE_LAN_MDNS_DISCOVERY = "enableLanMdnsDiscovery"
        const val ARG_FOREGROUND_SERVICE_LOCKS = "foregroundServiceLocks"
        const val ARG_KEEP_SCREEN_ON = "keepScreenOn"
        const val ARG_DIM_SCREEN = "dimScreen"
        const val ARG_MODEL_ID = "modelId"
        const val ARG_DOWNLOAD_URL = "downloadUrl"
        const val ARG_DESTINATION_PATH = "destinationPath"
        const val ARG_ALLOW_METERED = "allowMetered"
        const val ARG_TEXT = "text"
        const val ARG_TITLE = "title"

        private const val DEFAULT_BIND_URL = "http://127.0.0.1:8080"
        private const val DEFAULT_BIND_SCOPE = "loopbackOnly"
        private const val DEFAULT_SERVER_PORT = 8080
        private const val MIME_TEXT_PLAIN = "text/plain"
        private const val REQUEST_CODE_CAMERA_CAPTURE = 4001
        private const val REQUEST_CODE_ALL_PERMISSIONS = 4402
        private const val INITIAL_PERM_REQUEST_CODE = 5000
        private const val FILE_PROVIDER_AUTHORITY_SUFFIX = ".fileprovider"
        private const val CAMERA_CAPTURE_CACHE_SUBDIR = "camera_captures"
    }
}
