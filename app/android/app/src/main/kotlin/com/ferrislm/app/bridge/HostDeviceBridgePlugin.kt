package com.ferrislm.app.bridge

import android.Manifest
import android.app.Activity
import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.SearchManager
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.ImageReader
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import com.ferrislm.app.receiver.FerrislmBroadcastReceivers
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileOutputStream
import java.lang.ref.WeakReference
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Native Android MethodChannel plugin for `com.ferrislm.app/host_device_bridge` and `com.ferrislm.app/voice_dictation`.
 *
 * Exposes Android Calendar (`CalendarContract`), Contacts (`ContactsContract`),
 * Location & Motion, ML Kit OCR (`TextRecognition`), ML Kit GenAI (`AICore` / `Gemini Nano`),
 * Android `SpeechRecognizer` STT, Health, PackageManager Intent dispatch,
 * dynamic `BroadcastReceiver` subscriptions, `ACTION_PROCESS_TEXT` / Share Sheet
 * bidirectional AI intents, Notifications, and hardware power/thermal telemetry.
 */
class HostDeviceBridgePlugin : FlutterPlugin, MethodChannel.MethodCallHandler, SensorEventListener {
    private var channelCanonical: MethodChannel? = null
    private var channelLegacy: MethodChannel? = null
    private var channelVoiceDictation: MethodChannel? = null
    private var keystoreChannelHandler: AndroidKeystoreChannelHandler? = null
    private var context: Context? = null
    private var voiceRecorderSession: AndroidVoiceRecorderSession? = null
    private val registeredReceivers = CopyOnWriteArrayList<BroadcastReceiver>()
    private val stepSensorRegistered = AtomicBoolean(false)
    @Volatile
    private var lastStepCounterValue: Int? = null

    private fun ensureStepSensorRegistered(ctx: Context) {
        if (stepSensorRegistered.get()) return
        val hasActivityRecognition = Build.VERSION.SDK_INT < Build.VERSION_CODES.Q ||
            ctx.checkSelfPermission(Manifest.permission.ACTIVITY_RECOGNITION) ==
                PackageManager.PERMISSION_GRANTED
        if (!hasActivityRecognition) return
        val sensorManager = ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager ?: return
        val stepSensor = sensorManager.getDefaultSensor(Sensor.TYPE_STEP_COUNTER) ?: return
        if (stepSensorRegistered.compareAndSet(false, true)) {
            val registered = sensorManager.registerListener(
                this,
                stepSensor,
                SensorManager.SENSOR_DELAY_NORMAL
            )
            if (!registered) {
                stepSensorRegistered.set(false)
            }
        }
    }

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        val ctx = binding.applicationContext
        context = ctx
        HostDeviceBridgeHelper.init(ctx)
        ensureStepSensorRegistered(ctx)
        val messenger = binding.binaryMessenger
        channelCanonical = MethodChannel(messenger, CANONICAL_CHANNEL).also {
            it.setMethodCallHandler(this)
            activeCanonicalChannelRef = WeakReference(it)
        }
        channelLegacy = MethodChannel(messenger, LEGACY_CHANNEL).also {
            it.setMethodCallHandler(this)
        }
        channelVoiceDictation = MethodChannel(messenger, VOICE_DICTATION_CHANNEL).also {
            it.setMethodCallHandler(this)
        }
        keystoreChannelHandler = AndroidKeystoreChannelHandler(ctx).also {
            it.attach(messenger)
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        val ctx = context
        if (ctx != null) {
            val sensorManager = ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            sensorManager?.unregisterListener(this)
            stepSensorRegistered.set(false)
            for (receiver in registeredReceivers) {
                try {
                    ctx.unregisterReceiver(receiver)
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "Receiver already unregistered during detach: ${err.message}")
                }
            }
        }
        registeredReceivers.clear()
        voiceRecorderSession?.abortAndRelease(deliverPendingResult = false)
        voiceRecorderSession = null
        activeCanonicalChannelRef = null
        channelCanonical?.setMethodCallHandler(null)
        channelCanonical = null
        channelLegacy?.setMethodCallHandler(null)
        channelLegacy = null
        channelVoiceDictation?.setMethodCallHandler(null)
        channelVoiceDictation = null
        keystoreChannelHandler?.detach()
        keystoreChannelHandler = null
        context = null
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event?.sensor?.type == Sensor.TYPE_STEP_COUNTER && event.values.isNotEmpty()) {
            lastStepCounterValue = event.values[0].toInt()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        val ctx = context
        if (ctx == null) {
            result.error("unsupported", "plugin detached from engine", null)
            return
        }
        when (HostDeviceBridgeMethod.fromWire(call.method)) {
            HostDeviceBridgeMethod.DEVICE_STATUS -> handleDeviceStatus(ctx, result)
            HostDeviceBridgeMethod.DEVICE_INFO -> handleDeviceInfo(ctx, result)
            HostDeviceBridgeMethod.CALENDAR_QUERY -> handleCalendarQuery(ctx, call, result)
            HostDeviceBridgeMethod.CALENDAR_CREATE -> handleCalendarCreate(ctx, call, result)
            HostDeviceBridgeMethod.CONTACTS_SEARCH -> handleContactsSearch(ctx, call, result)
            HostDeviceBridgeMethod.CONTACTS_CREATE -> handleContactsCreate(ctx, call, result)
            HostDeviceBridgeMethod.DEVICE_LOCATION -> handleDeviceLocation(ctx, call, result)
            HostDeviceBridgeMethod.MEDIA_OCR -> handleMediaOcr(call, result)
            HostDeviceBridgeMethod.HEALTH_SUMMARY -> handleHealthSummary(ctx, call, result)
            HostDeviceBridgeMethod.APP_OPEN_INTENT -> handleAppOpenIntent(ctx, call, result)
            HostDeviceBridgeMethod.ANDROID_INTENT -> handleAndroidIntent(ctx, call, result)
            HostDeviceBridgeMethod.ANDROID_BROADCAST_SUBSCRIBE -> handleAndroidBroadcastSubscribe(ctx, call, result)
            HostDeviceBridgeMethod.DRAIN_SHARE_SHEET_INTENTS -> handleDrainShareSheetIntents(result)
            HostDeviceBridgeMethod.MOBILE_EVENTS_POLL -> handleMobileEventsPoll(call, result)
            HostDeviceBridgeMethod.AI_INTENT_REPLY -> handleAiIntentReply(call, result)
            HostDeviceBridgeMethod.DEVICE_CAPTURE_MEDIA -> handleDeviceCaptureMedia(ctx, call, result)
            HostDeviceBridgeMethod.DEVICE_SCHEDULE_NOTIFICATION -> handleDeviceScheduleNotification(ctx, call, result)
            HostDeviceBridgeMethod.OS_LOCAL_MODEL_AVAILABILITY -> handleOsLocalModelAvailability(ctx, result)
            HostDeviceBridgeMethod.OS_LOCAL_MODEL_GENERATE -> handleOsLocalModelGenerate(ctx, call, result)
            HostDeviceBridgeMethod.SPEECH_TO_TEXT_START -> handleStartSpeechRecognition(ctx, result)
            HostDeviceBridgeMethod.SPEECH_TO_TEXT_STOP -> handleStopSpeechRecognition(result)
            HostDeviceBridgeMethod.SPEECH_TO_TEXT_TRANSCRIBE -> handleTranscribeWav(call, result)
            HostDeviceBridgeMethod.OPEN_VOICE_INPUT_SETTINGS ->
                AndroidVoiceCaptureHelper.handleOpenOfflineSpeechSettings(ctx, result)
            HostDeviceBridgeMethod.TERMUX_BRIDGE_STATUS ->
                result.success(HostDeviceBridgeHelper.queryTermuxBridgeStatus(ctx))
            HostDeviceBridgeMethod.TERMUX_RUN_COMMAND -> {
                val cmd = call.argument<String>(BridgeWireProtocol.TERMUX_ARG_COMMAND) ?: ""
                val workdir = call.argument<String>(BridgeWireProtocol.TERMUX_ARG_WORKDIR)
                val bg = call.argument<Boolean>(BridgeWireProtocol.TERMUX_ARG_BACKGROUND) ?: true
                val rawEnv = call.argument<Map<String, Any?>>(BridgeWireProtocol.TERMUX_ARG_ENV) ?: emptyMap()
                val envMap = rawEnv.entries.mapNotNull { (k, v) ->
                    if (v == null) null else k to v.toString()
                }.toMap()
                HostDeviceBridgeHelper.executeTermuxRunCommandAsync(ctx, cmd, workdir, bg, envMap) { res ->
                    Handler(Looper.getMainLooper()).post {
                        result.success(res)
                    }
                }
            }
            null -> result.notImplemented()
        }
    }

    private fun handleDeviceInfo(ctx: Context, result: MethodChannel.Result) {
        result.success(ClusterPowerNetworkHelper.readDeviceInfoMap(ctx))
    }

    private fun handleDeviceStatus(ctx: Context, result: MethodChannel.Result) {
        result.success(ClusterPowerNetworkHelper.readDeviceStatusMap(ctx))
    }

    private fun <T> replyProviderResult(result: MethodChannel.Result, outcome: ProviderBridgeResult<T>) {
        when (outcome) {
            is ProviderBridgeResult.Success -> result.success(outcome.value)
            is ProviderBridgeResult.Failure -> result.error(outcome.code, outcome.message, null)
        }
    }

    private fun handleCalendarQuery(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val startIso = call.argument<String>("start_iso") ?: call.argument<String>("start_time_iso")
        val endIso = call.argument<String>("end_iso") ?: call.argument<String>("end_time_iso")
        val query = call.argument<String>("query") ?: call.argument<String>("search_query")
        val calendarName = call.argument<String>("calendar_name")
        val limit = call.argument<Number>("limit")?.toInt()
        ContactsCalendarBridgeHelper.queryCalendarAsync(ctx, startIso, endIso, query, calendarName, limit) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleCalendarCreate(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val title = call.argument<String>("title")
        val startIso = call.argument<String>("start_iso") ?: call.argument<String>("start_time_iso")
        val endIso = call.argument<String>("end_iso") ?: call.argument<String>("end_time_iso")
        val location = call.argument<String>("location") ?: ""
        val notes = call.argument<String>("notes") ?: call.argument<String>("description")
        val attendees = call.argument<List<String>>("attendees") ?: emptyList()
        val reminderMinutes = call.argument<Number>("reminder_minutes")?.toInt()
        ContactsCalendarBridgeHelper.createCalendarEventAsync(
            ctx = ctx,
            title = title,
            startIso = startIso,
            endIso = endIso,
            location = location,
            notes = notes,
            attendees = attendees,
            reminderMinutes = reminderMinutes
        ) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleContactsSearch(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val query = call.argument<String>("query") ?: ""
        val organization = call.argument<String>("organization")
        val limit = call.argument<Number>("limit")?.toInt()
        val offset = call.argument<Number>("offset")?.toInt()
        ContactsCalendarBridgeHelper.searchContactsAsync(ctx, query, organization, limit, offset) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleContactsCreate(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val displayName = call.argument<String>("display_name")
        val phone = call.argument<String>("phone")
        val email = call.argument<String>("email")
        val organization = call.argument<String>("organization")
        val note = call.argument<String>("note") ?: call.argument<String>("notes")
        ContactsCalendarBridgeHelper.createContactAsync(
            ctx = ctx,
            displayName = displayName,
            phone = phone,
            email = email,
            organization = organization,
            note = note
        ) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleDeviceLocation(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val coarse = call.argument<Boolean>("coarse") ?: false
        val includeReverseGeocode = call.argument<Boolean>("include_reverse_geocode") ?: false
        HostDeviceBridgeHelper.resolveDeviceLocationAsync(ctx, coarse, includeReverseGeocode) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleMediaOcr(call: MethodCall, result: MethodChannel.Result) {
        val pathOrUri = call.argument<String>("path_or_uri")
            ?: call.argument<String>("image_source") ?: ""
        HostDeviceBridgeHelper.extractMediaOcrAsync(pathOrUri) { outcome ->
            replyProviderResult(result, outcome)
        }
    }

    private fun handleHealthSummary(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        ensureStepSensorRegistered(ctx)
        val sensorManager = ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val stepSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_STEP_COUNTER)
        val steps = lastStepCounterValue
        if (stepSensor == null || steps == null) {
            result.error(
                "HEALTH_UNAVAILABLE",
                "No hardware TYPE_STEP_COUNTER reading available from SensorManager",
                null
            )
            return
        }
        result.success(
            mapOf(
                "steps" to steps,
                "total_steps" to steps,
                "average_sleep_hours" to 0.0,
                "sleep_duration_hours" to 0.0,
                "workout_sessions" to emptyList<Any>(),
                "workouts" to 0
            )
        )
    }

    private fun handleAppOpenIntent(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val outcome = HostDeviceBridgeHelper.executeAppOpenIntent(
            ctx = ctx,
            uriStr = call.argument<String>("uri"),
            kindArg = call.argument<String>("kind"),
            recipient = call.argument<String>("recipient"),
            subject = call.argument<String>("subject"),
            body = call.argument<String>("body")
        )
        replyProviderResult(result, outcome)
    }

    private fun handleAndroidIntent(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        val dispatchMode = AndroidIntentDispatchMode.fromWire(
            call.argument<String>(BridgeWireProtocol.INTENT_ARG_MODE)
        ) ?: AndroidIntentDispatchMode.START_ACTIVITY
        val action = call.argument<String>("action") ?: Intent.ACTION_VIEW
        val packageName = call.argument<String>("package_name")
        val componentName = call.argument<String>("component_name")
        val dataUri = call.argument<String>("data_uri")
        val mimeType = call.argument<String>("mime_type")
        val categories = call.argument<List<String>>("categories") ?: emptyList()
        val extras = call.argument<Map<String, Any?>>("extras") ?: emptyMap()

        val blockedReason = HostDeviceBridgeHelper.validateOutboundAndroidIntent(
            ctx = ctx,
            mode = dispatchMode.wireName,
            action = action,
            packageName = packageName,
            componentName = componentName,
            dataUri = dataUri
        )
        if (blockedReason != null) {
            result.error("INTENT_BLOCKED", blockedReason, null)
            return
        }

        val intent = Intent(action)
        if (!dataUri.isNullOrEmpty() && !mimeType.isNullOrEmpty()) {
            intent.setDataAndType(Uri.parse(dataUri), mimeType)
        } else if (!dataUri.isNullOrEmpty()) {
            intent.data = Uri.parse(dataUri)
        } else if (!mimeType.isNullOrEmpty()) {
            intent.type = mimeType
        }
        if (!packageName.isNullOrEmpty() && !componentName.isNullOrEmpty()) {
            intent.component = ComponentName(packageName, componentName)
        } else if (!packageName.isNullOrEmpty()) {
            intent.setPackage(packageName)
        }
        for (cat in categories) {
            intent.addCategory(cat)
        }
        for ((k, v) in extras) {
            when (v) {
                is Boolean -> intent.putExtra(k, v)
                is Int -> intent.putExtra(k, v)
                is Long -> intent.putExtra(k, v)
                is Double -> intent.putExtra(k, v)
                is String -> intent.putExtra(k, v)
                is List<*> -> {
                    val strList = ArrayList(v.mapNotNull { it?.toString() })
                    intent.putStringArrayListExtra(k, strList)
                }
            }
        }

        when (dispatchMode) {
            AndroidIntentDispatchMode.QUERY_HANDLERS -> {
                val pm = ctx.packageManager
                val resolvedActivities = pm.queryIntentActivities(intent, 0)
                val resolvedReceivers = pm.queryBroadcastReceivers(intent, 0)
                val handlers = mutableListOf<Map<String, Any>>()
                for (ri in resolvedActivities + resolvedReceivers) {
                    val ai = ri.activityInfo ?: continue
                    handlers.add(
                        mapOf(
                            "package_name" to ai.packageName,
                            "component_name" to ai.name,
                            "label" to ri.loadLabel(pm).toString().ifEmpty { ai.packageName },
                            "supported_actions" to listOf(action),
                            "exported" to ai.exported
                        )
                    )
                }
                result.success(
                    mapOf(
                        "status" to "handlers_discovered",
                        "handlers" to handlers
                    )
                )
            }
            AndroidIntentDispatchMode.SEND_BROADCAST -> {
                val receiverCount = ctx.packageManager.queryBroadcastReceivers(intent, 0).size
                ctx.sendBroadcast(intent)
                result.success(
                    mapOf(
                        "status" to "dispatched",
                        "resolved_handler" to (packageName ?: action),
                        "broadcast_receivers_notified" to receiverCount
                    )
                )
            }
            AndroidIntentDispatchMode.START_ACTIVITY_FOR_RESULT -> {
                val act = currentActivityRef?.get()
                if (act == null) {
                    result.error(
                        "no_activity",
                        "StartActivityForResult requires an attached foreground Activity",
                        null
                    )
                    return
                }
                val intentId = call.argument<String>("intent_id")?.takeIf { it.isNotEmpty() }
                    ?: nextIntentId()
                val resolvedHandler = packageName ?: componentName ?: action
                val reqCode = nextActivityResultRequestCode()
                synchronized(eventBufferLock) {
                    pendingActivityRequests[reqCode] = Pair(intentId, resolvedHandler)
                }
                try {
                    @Suppress("DEPRECATION")
                    act.startActivityForResult(intent, reqCode)
                    result.success(
                        mapOf(
                            "status" to "pending_async",
                            "intent_id" to intentId,
                            "resolved_handler" to resolvedHandler
                        )
                    )
                } catch (err: Exception) {
                    synchronized(eventBufferLock) {
                        pendingActivityRequests.remove(reqCode)
                    }
                    result.error("intent_failed", err.message ?: "Failed to start activity for result", null)
                }
            }
            AndroidIntentDispatchMode.START_ACTIVITY -> {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                try {
                    ctx.startActivity(intent)
                    result.success(
                        mapOf(
                            "status" to "dispatched",
                            "resolved_handler" to (packageName ?: action),
                            "broadcast_receivers_notified" to 0
                        )
                    )
                } catch (err: Exception) {
                    result.error("intent_failed", err.message ?: "Failed to start activity", null)
                }
            }
        }
    }

    private fun handleAndroidBroadcastSubscribe(
        ctx: Context,
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        val actions = call.argument<List<String>>("actions") ?: emptyList()
        val categories = call.argument<List<String>>("categories") ?: emptyList()
        val minIntervalMs = (call.argument<Number>("min_interval_ms")?.toLong()) ?: 250L
        val subId = "evt_${String.format(Locale.US, "%04d", subscriptionSeq.incrementAndGet())}"
        if (actions.isNotEmpty()) {
            val filter = IntentFilter()
            for (act in actions) {
                filter.addAction(act)
            }
            for (cat in categories) {
                if (cat.isNotBlank()) {
                    filter.addCategory(cat)
                }
            }
            val lastFiredByAction = HashMap<String, Long>()
            val receiver = object : BroadcastReceiver() {
                override fun onReceive(c: Context?, incoming: Intent?) {
                    val act = incoming?.action ?: return
                    val nowMs = System.currentTimeMillis()
                    synchronized(lastFiredByAction) {
                        val prevMs = lastFiredByAction[act]
                        if (prevMs != null && minIntervalMs > 0 && nowMs - prevMs < minIntervalMs) {
                            return
                        }
                        lastFiredByAction[act] = nowMs
                    }
                    val extrasMap = mutableMapOf<String, Any>()
                    incoming.extras?.let { bundle ->
                        for (key in bundle.keySet()) {
                            val raw = bundle.get(key)
                            if (raw is Boolean || raw is Number || raw is String) {
                                extrasMap[key] = raw
                            }
                        }
                    }
                    val senderPackage = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                        this.sentFromPackage ?: ""
                    } else {
                        ""
                    }
                    enqueueBoundedEvent(
                        bufferedBroadcastEvents,
                        mapOf(
                            "subscription_id" to subId,
                            "action" to act,
                            "sender_package" to senderPackage,
                            "data_uri" to (incoming.dataString ?: ""),
                            "extras" to extrasMap,
                            "received_at_ms" to nowMs,
                            "tainted" to true
                        )
                    )
                }
            }
            while (registeredReceivers.size >= 64) {
                val evicted = registeredReceivers.removeAt(0)
                try {
                    ctx.unregisterReceiver(evicted)
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "Evicted BroadcastReceiver already unregistered: ${err.message}")
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                ctx.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
            } else {
                ctx.registerReceiver(receiver, filter)
            }
            registeredReceivers.add(receiver)
        }
        result.success(
            mapOf(
                "subscription_id" to subId,
                "actions" to actions,
                "categories" to categories,
                "min_interval_ms" to minIntervalMs
            )
        )
    }

    private fun handleDrainShareSheetIntents(result: MethodChannel.Result) {
        val shareIntents: List<Map<String, Any>>
        synchronized(eventBufferLock) {
            shareIntents = pendingAiIntents.filter {
                it[ShareIntentFileHelper.KEY_KIND] == ShareIntentFileHelper.KIND_SHARE_SHEET_PAYLOAD
            }
            pendingAiIntents.removeAll {
                it[ShareIntentFileHelper.KEY_KIND] == ShareIntentFileHelper.KIND_SHARE_SHEET_PAYLOAD
            }
        }
        result.success(
            mapOf(
                BridgeWireProtocol.KEY_BROADCAST_EVENTS to emptyList<Map<String, Any>>(),
                BridgeWireProtocol.KEY_PENDING_AI_INTENTS to shareIntents,
                BridgeWireProtocol.KEY_LIVE_ACTIVITIES to emptyList<Map<String, Any>>(),
                ShareIntentFileHelper.KEY_TAINTED to shareIntents.isNotEmpty()
            )
        )
    }

    private fun handleMobileEventsPoll(call: MethodCall, result: MethodChannel.Result) {
        if (call.argument<Boolean>(BridgeWireProtocol.ARG_DRAIN_SHARE_ONLY) == true) {
            handleDrainShareSheetIntents(result)
            return
        }
        val drain = call.argument<Boolean>(BridgeWireProtocol.ARG_DRAIN) ?: true
        val excludeShare = call.argument<Boolean>("exclude_share_sheet") ?: false
        val broadcasts: List<Map<String, Any>>
        val aiIntents: List<Map<String, Any>>
        val completedResults: List<Map<String, Any>>
        synchronized(eventBufferLock) {
            broadcasts = ArrayList(bufferedBroadcastEvents)
            completedResults = ArrayList(completedActivityResults)
            aiIntents = if (excludeShare) {
                pendingAiIntents.filter {
                    it[ShareIntentFileHelper.KEY_KIND] != ShareIntentFileHelper.KIND_SHARE_SHEET_PAYLOAD
                }
            } else {
                ArrayList(pendingAiIntents)
            }
            if (drain) {
                bufferedBroadcastEvents.clear()
                completedActivityResults.clear()
                if (excludeShare) {
                    pendingAiIntents.removeAll {
                        it[ShareIntentFileHelper.KEY_KIND] != ShareIntentFileHelper.KIND_SHARE_SHEET_PAYLOAD
                    }
                } else {
                    pendingAiIntents.clear()
                }
            }
        }
        result.success(
            mapOf(
                BridgeWireProtocol.KEY_BROADCAST_EVENTS to broadcasts,
                BridgeWireProtocol.KEY_PENDING_AI_INTENTS to aiIntents,
                "completed_intent_results" to completedResults,
                BridgeWireProtocol.KEY_LIVE_ACTIVITIES to emptyList<Map<String, Any>>(),
                ShareIntentFileHelper.KEY_TAINTED to
                    (broadcasts.isNotEmpty() || aiIntents.isNotEmpty() || completedResults.isNotEmpty())
            )
        )
    }

    private fun handleAiIntentReply(call: MethodCall, result: MethodChannel.Result) {
        val intentId = call.argument<String>("intent_id") ?: "int_0001"
        val replacementText = call.argument<String>("replacement_text")
        val expectsReply = call.argument<Boolean>("expects_reply") ?: false
        val resultExtras = call.argument<Map<String, Any?>>("result_extras") ?: emptyMap()
        val act = currentActivityRef?.get()
        var finishedActivity = false
        if (act != null && (!replacementText.isNullOrEmpty() || resultExtras.isNotEmpty() || expectsReply)) {
            val replyIntent = Intent().apply {
                if (!replacementText.isNullOrEmpty()) {
                    putExtra(Intent.EXTRA_PROCESS_TEXT, replacementText)
                    putExtra(Intent.EXTRA_TEXT, replacementText)
                }
                for ((k, v) in resultExtras) {
                    when (v) {
                        is Boolean -> putExtra(k, v)
                        is Int -> putExtra(k, v)
                        is Long -> putExtra(k, v)
                        is Double -> putExtra(k, v)
                        is String -> putExtra(k, v)
                        is List<*> -> putStringArrayListExtra(k, ArrayList(v.mapNotNull { it?.toString() }))
                    }
                }
            }
            act.setResult(Activity.RESULT_OK, replyIntent)
            if (expectsReply || act.intent?.action == Intent.ACTION_PROCESS_TEXT) {
                act.finish()
                finishedActivity = true
            }
        }
        val deliveredTo = act?.callingPackage?.takeIf { it.isNotBlank() }
            ?: act?.referrer?.host?.takeIf { it.isNotBlank() }
            ?: "com.ferrislm.app"
        result.success(
            mapOf(
                "intent_id" to intentId,
                "delivered_to" to deliveredTo,
                "replacement_text" to (replacementText ?: ""),
                "expects_reply" to expectsReply,
                "finished_activity" to finishedActivity
            )
        )
    }

    private fun handleDeviceCaptureMedia(
        ctx: Context,
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        val rawKind = call.argument<String>(BridgeWireProtocol.MEDIA_ARG_KIND)
            ?: call.argument<String>(BridgeWireProtocol.MEDIA_ARG_TYPE)
            ?: call.argument<String>(BridgeWireProtocol.MEDIA_ARG_SHORT_KIND)
            ?: CaptureMediaKind.IMAGE.wireName
        val requestedPath = call.argument<String>(BridgeWireProtocol.MEDIA_ARG_OUTPUT_PATH)
            ?: call.argument<String>(BridgeWireProtocol.MEDIA_ARG_PATH)
        val mediaKind = if (CaptureMediaKind.fromWire(rawKind) == CaptureMediaKind.AUDIO ||
            requestedPath?.endsWith(BridgeWireProtocol.AUDIO_M4A_FILE_EXTENSION, ignoreCase = true) == true
        ) {
            CaptureMediaKind.AUDIO
        } else {
            CaptureMediaKind.IMAGE
        }
        val isAudio = mediaKind == CaptureMediaKind.AUDIO
        val outFile = if (!requestedPath.isNullOrBlank()) {
            File(requestedPath).also { it.parentFile?.mkdirs() }
        } else {
            File(ctx.cacheDir, mediaKind.defaultFilename)
        }
        if (isAudio) {
            if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                result.error("PERMISSION_DENIED", "RECORD_AUDIO permission required for audio capture", outFile.absolutePath)
                return
            }
            val durationMs = (call.argument<Number>("duration_ms")?.toLong() ?: 1500L).coerceIn(250L, 30_000L)
            Thread {
                val recorder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) MediaRecorder(ctx) else MediaRecorder()
                try {
                    recorder.setAudioSource(MediaRecorder.AudioSource.MIC)
                    recorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                    recorder.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                    recorder.setAudioSamplingRate(16_000)
                    recorder.setAudioEncodingBitRate(64_000)
                    recorder.setOutputFile(outFile.absolutePath)
                    recorder.prepare()
                    recorder.start()
                    Thread.sleep(durationMs)
                    recorder.stop()
                    Handler(Looper.getMainLooper()).post { result.success(outFile.absolutePath) }
                } catch (err: Exception) {
                    Handler(Looper.getMainLooper()).post {
                        result.error("CAPTURE_FAILED", "MediaRecorder capture failed: ${err.message}", outFile.absolutePath)
                    }
                } finally {
                    try {
                        recorder.release()
                    } catch (err: Exception) {
                        Log.d(LOG_TAG, "MediaRecorder release cleanup skipped: ${err.message}")
                    }
                }
            }.start()
            return
        }
        val hasCameraPerm = ctx.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        if (!hasCameraPerm) {
            result.error("PERMISSION_DENIED", "CAMERA permission required for device_capture_media", outFile.absolutePath)
            return
        }
        val camMgr = ctx.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
        val camId = try {
            camMgr?.cameraIdList?.firstOrNull()
        } catch (err: Exception) {
            Log.w(LOG_TAG, "CameraManager cameraIdList lookup failed: ${err.message}")
            null
        }
        if (camMgr == null || camId == null) {
            result.error("CAMERA_UNAVAILABLE", "No hardware camera available for device_capture_media", outFile.absolutePath)
            return
        }
        Thread {
            val ht = HandlerThread("FerrislmCameraCapture").apply { start() }
            val bgHandler = Handler(ht.looper)
            val reader = ImageReader.newInstance(640, 480, ImageFormat.JPEG, 2)
            val latch = CountDownLatch(1)
            val openedCamera = AtomicReference<CameraDevice?>(null)
            val activeSession = AtomicReference<CameraCaptureSession?>(null)
            var capErr: String? = null
            reader.setOnImageAvailableListener({ r ->
                try {
                    r.acquireLatestImage()?.use { img ->
                        val buf = img.planes[0].buffer
                        val bytes = ByteArray(buf.remaining()).also { buf.get(it) }
                        FileOutputStream(outFile).use { it.write(bytes) }
                    }
                } catch (err: Exception) {
                    capErr = "Failed saving camera image: ${err.message}"
                } finally {
                    latch.countDown()
                }
            }, bgHandler)
            try {
                camMgr.openCamera(camId, object : CameraDevice.StateCallback() {
                    override fun onOpened(cam: CameraDevice) {
                        openedCamera.set(cam)
                        try {
                            val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                                .apply { addTarget(reader.surface) }
                                .build()
                            cam.createCaptureSession(listOf(reader.surface), object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(s: CameraCaptureSession) {
                                    activeSession.set(s)
                                    try {
                                        s.capture(req, null, bgHandler)
                                    } catch (err: Exception) {
                                        capErr = "Camera capture failed: ${err.message}"
                                        latch.countDown()
                                    }
                                }
                                override fun onConfigureFailed(s: CameraCaptureSession) {
                                    capErr = "Camera session configure failed"
                                    latch.countDown()
                                }
                            }, bgHandler)
                        } catch (err: Exception) {
                            capErr = "Camera session setup failed: ${err.message}"
                            latch.countDown()
                        }
                    }
                    override fun onDisconnected(cam: CameraDevice) {
                        openedCamera.compareAndSet(cam, null)
                        cam.close()
                        capErr = "Camera disconnected during capture"
                        latch.countDown()
                    }
                    override fun onError(cam: CameraDevice, error: Int) {
                        openedCamera.compareAndSet(cam, null)
                        cam.close()
                        capErr = "Camera error $error"
                        latch.countDown()
                    }
                }, bgHandler)
                if (!latch.await(5, TimeUnit.SECONDS) && capErr == null) {
                    capErr = "Camera capture timed out"
                }
            } catch (err: Exception) {
                capErr = err.message
            } finally {
                try {
                    activeSession.getAndSet(null)?.close()
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "CameraCaptureSession close cleanup skipped: ${err.message}")
                }
                try {
                    openedCamera.getAndSet(null)?.close()
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "CameraDevice close cleanup skipped: ${err.message}")
                }
                reader.close()
                ht.quitSafely()
            }
            Handler(Looper.getMainLooper()).post {
                if (outFile.isFile && outFile.length() > 0L) {
                    result.success(outFile.absolutePath)
                } else {
                    result.error("CAPTURE_FAILED", capErr ?: "Camera capture produced no image", outFile.absolutePath)
                }
            }
        }.start()
    }

    private fun handleDeviceScheduleNotification(
        ctx: Context,
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        val title = call.argument<String>("title") ?: "ferrisLM Notification"
        val body = call.argument<String>("body") ?: ""
        val delayMs = call.argument<Number>("delay_ms")?.toLong() ?: 0L
        val fireAtIso = call.argument<String>("fire_at_iso")?.trim()
        val parsedFireAtMs = if (!fireAtIso.isNullOrEmpty()) {
            ContactsCalendarBridgeHelper.parseIsoToEpochMillis(fireAtIso)
                ?: run {
                    result.error("INVALID_ARGS", "Invalid fire_at_iso timestamp: '$fireAtIso'", null)
                    return
                }
        } else {
            null
        }
        val triggerAtMs = call.argument<Number>("trigger_at_ms")?.toLong()
            ?: parsedFireAtMs
            ?: (if (delayMs > 0L) System.currentTimeMillis() + delayMs else 0L)
        val nm = ctx.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
        if (nm == null) {
            result.error("NOTIFICATION_UNAVAILABLE", "NotificationManager service unavailable", null)
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ctx.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            result.error("PERMISSION_DENIED", "POST_NOTIFICATIONS permission required", null)
            return
        }
        val channelId = "ferrislm_agent_notifications"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            nm.createNotificationChannel(
                NotificationChannel(channelId, "ferrisLM Agent Notifications", NotificationManager.IMPORTANCE_DEFAULT)
            )
        }
        val notifId = notificationSeq.incrementAndGet()
        val notification = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(ctx, channelId)
        } else {
            Notification.Builder(ctx)
        }.setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title)
            .setContentText(body)
            .setAutoCancel(true)
            .build()
        val alarmMgr = ctx.getSystemService(Context.ALARM_SERVICE) as? AlarmManager
        if (triggerAtMs > System.currentTimeMillis() && alarmMgr != null) {
            val action = "com.ferrislm.app.NOTIFY_$notifId"
            val rcv = object : BroadcastReceiver() {
                override fun onReceive(c: Context?, i: Intent?) {
                    nm.notify(notifId, notification)
                    registeredReceivers.remove(this)
                    try {
                        ctx.unregisterReceiver(this)
                    } catch (err: Exception) {
                        Log.d(LOG_TAG, "Notification receiver already unregistered: ${err.message}")
                    }
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                ctx.registerReceiver(rcv, IntentFilter(action), Context.RECEIVER_NOT_EXPORTED)
            } else {
                ctx.registerReceiver(rcv, IntentFilter(action))
            }
            registeredReceivers.add(rcv)
            val pi = PendingIntent.getBroadcast(
                ctx, notifId, Intent(action).setPackage(ctx.packageName),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
            )
            val canExact = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) alarmMgr.canScheduleExactAlarms() else true
            if (canExact) {
                try {
                    alarmMgr.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, triggerAtMs, pi)
                } catch (err: SecurityException) {
                    Log.w(LOG_TAG, "Exact alarm denied by OS; falling back to inexact allow-while-idle: ${err.message}")
                    alarmMgr.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, triggerAtMs, pi)
                }
            } else {
                alarmMgr.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, triggerAtMs, pi)
            }
        } else {
            nm.notify(notifId, notification)
        }
        result.success(true)
    }

    private fun handleOsLocalModelAvailability(ctx: Context, result: MethodChannel.Result) {
        HostDeviceBridgeOsModelAndSpeechHelper.handleOsLocalModelAvailability(ctx, result)
    }

    private fun handleOsLocalModelGenerate(ctx: Context, call: MethodCall, result: MethodChannel.Result) {
        HostDeviceBridgeOsModelAndSpeechHelper.handleOsLocalModelGenerate(
            ctx = ctx,
            call = call,
            channelCanonical = channelCanonical,
            result = result
        )
    }

    private fun handleStartSpeechRecognition(ctx: Context, result: MethodChannel.Result) {
        HostDeviceBridgeOsModelAndSpeechHelper.startSpeechRecognition(
            ctx = ctx,
            previousSession = voiceRecorderSession,
            channelVoiceDictation = channelVoiceDictation,
            onSessionCreated = { voiceRecorderSession = it },
            result = result
        )
    }

    private fun handleStopSpeechRecognition(result: MethodChannel.Result) {
        val activeSession = voiceRecorderSession
        voiceRecorderSession = null
        HostDeviceBridgeOsModelAndSpeechHelper.stopSpeechRecognition(
            session = activeSession,
            result = result
        )
    }

    private fun handleTranscribeWav(call: MethodCall, result: MethodChannel.Result) {
        val wavPath = call.argument<String>("wavPath") ?: ""
        result.error("STT_UNAVAILABLE", "Android SpeechRecognizer requires live microphone stream; offline WAV transcription not supported for '$wavPath'", wavPath)
    }

    companion object {
        private const val LOG_TAG = "HostDeviceBridgePlugin"
        const val CANONICAL_CHANNEL = "com.ferrislm.app/host_device_bridge"
        const val LEGACY_CHANNEL = "com.ferrislm.host_device_bridge"
        const val VOICE_DICTATION_CHANNEL = "com.ferrislm.app/voice_dictation"
        const val AICORE_DEFAULT_CONTEXT_TOKENS = 4096
        const val MAX_BUFFERED_EVENTS = 256
        const val SHARE_STREAM_TIMEOUT_MS = 10_000L
        private const val SHARE_INTAKE_THREAD_NAME = "FerrislmShareIntakeWorker"
        private const val INTENT_ID_PREFIX = "int_"
        private const val INTENT_SEQ_FORMAT = "%04d"
        private const val MAX_ASSIST_DEEPLINK_PROMPT_CHARS = 2048
        private const val MAX_ASSIST_DEEPLINK_URI_BYTES = 4096

        private val eventBufferLock = Any()
        private val shareIntakeExecutor: ExecutorService =
            Executors.newSingleThreadExecutor { runnable ->
                Thread(runnable, SHARE_INTAKE_THREAD_NAME).apply { isDaemon = true }
            }
        private val subscriptionSeq = AtomicInteger(0)
        private val intentSeq = AtomicInteger(0)
        private val activityResultSeq = AtomicInteger(42_000)
        private val notificationSeq = AtomicInteger(9000)
        private val bufferedBroadcastEvents = ArrayDeque<Map<String, Any>>()
        private val pendingAiIntents = ArrayDeque<Map<String, Any>>()
        private val completedActivityResults = ArrayDeque<Map<String, Any>>()
        private val pendingActivityRequests = HashMap<Int, Pair<String, String>>()
        @Volatile
        private var currentActivityRef: WeakReference<Activity>? = null
        @Volatile
        private var activeCanonicalChannelRef: WeakReference<MethodChannel>? = null

        private fun nextActivityResultRequestCode(): Int {
            val next = activityResultSeq.incrementAndGet()
            return if (next > 49_999) {
                activityResultSeq.set(42_001)
                42_001
            } else {
                next
            }
        }

        fun handleActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
            val matched: Pair<String, String> = synchronized(eventBufferLock) {
                pendingActivityRequests.remove(requestCode)
            } ?: return false
            val (intentId, resolvedHandler) = matched
            val extrasMap = mutableMapOf<String, Any>()
            data?.extras?.let { bundle ->
                for (key in bundle.keySet()) {
                    @Suppress("DEPRECATION")
                    val raw = bundle.get(key)
                    if (raw is Boolean || raw is Number || raw is String) {
                        extrasMap[key] = raw
                    } else if (raw is List<*>) {
                        extrasMap[key] = raw.mapNotNull { it?.toString() }
                    }
                }
            }
            val payload = mutableMapOf<String, Any>(
                "intent_id" to intentId,
                "resolved_handler" to resolvedHandler,
                "result_code" to resultCode,
                "extras" to extrasMap,
                "tainted" to true
            )
            data?.dataString?.takeIf { it.isNotEmpty() }?.let { payload["data_uri"] = it }
            enqueueBoundedEvent(completedActivityResults, payload)
            return true
        }

        private fun enqueueBoundedEvent(
            queue: ArrayDeque<Map<String, Any>>,
            payload: Map<String, Any>
        ) {
            synchronized(eventBufferLock) {
                while (queue.size >= MAX_BUFFERED_EVENTS) {
                    queue.removeFirst()
                }
                queue.addLast(payload)
            }
        }

        private fun nextIntentId(): String =
            "$INTENT_ID_PREFIX${String.format(Locale.US, INTENT_SEQ_FORMAT, intentSeq.incrementAndGet())}"

        fun attachActivity(activity: Activity, intent: Intent?) {
            currentActivityRef = WeakReference(activity)
            if (intent != null) recordInboundActivityIntent(activity, intent)
        }

        private fun isAssistAction(action: String?): Boolean =
            action == Intent.ACTION_ASSIST || action == Intent.ACTION_VOICE_COMMAND

        private fun extractAssistQueryText(intent: Intent): String =
            (intent.getStringExtra(SearchManager.QUERY)
                ?: intent.getStringExtra(Intent.EXTRA_TEXT)
                ?: intent.getStringExtra(FerrislmBroadcastReceivers.EXTRA_PROMPT))
                ?.trim()
                ?: ""

        fun buildAssistChatDeepLinkUri(intent: Intent?): String? {
            if (intent == null || !isAssistAction(intent.action)) return null
            val query = extractAssistQueryText(intent)
            if (query.isEmpty() || query.length > MAX_ASSIST_DEEPLINK_PROMPT_CHARS) return null
            val uri = "${BridgeWireProtocol.FLM_CHAT_DEEPLINK_PREFIX}${Uri.encode(query)}"
            if (uri.toByteArray(Charsets.UTF_8).size > MAX_ASSIST_DEEPLINK_URI_BYTES) return null
            Log.i(LOG_TAG, "Mapped assist intent (${intent.action}) query (${query.length} chars) to flm://chat deep link")
            return uri
        }

        private fun notifyCanonicalChannel(method: String, payload: Map<String, Any>) {
            Handler(Looper.getMainLooper()).post {
                try {
                    activeCanonicalChannelRef?.get()?.invokeMethod(method, payload)
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "$method push skipped: ${err.message}")
                }
            }
        }

        private fun recordInboundAssistIntent(activity: Activity, intent: Intent, action: String) {
            val isVoice = action == Intent.ACTION_VOICE_COMMAND || intent.hasCategory(Intent.CATEGORY_VOICE)
            val assistPackage = intent.getStringExtra(Intent.EXTRA_ASSIST_PACKAGE)?.trim()?.takeIf { it.isNotEmpty() }
            val sourcePackage = activity.callingPackage?.takeIf { it.isNotBlank() }
                ?: activity.referrer?.host?.takeIf { it.isNotBlank() }
                ?: BridgeWireProtocol.UNKNOWN_SOURCE_PACKAGE
            val queryText = extractAssistQueryText(intent)
            val instruction = (intent.getStringExtra(FerrislmBroadcastReceivers.EXTRA_INSTRUCTION)
                ?: intent.getStringExtra(Intent.EXTRA_SUBJECT))?.trim()?.takeIf { it.isNotEmpty() }
                ?: if (isVoice) {
                    BridgeWireProtocol.DEFAULT_VOICE_ASSIST_INSTRUCTION
                } else {
                    BridgeWireProtocol.DEFAULT_ASSIST_INSTRUCTION
                }
            val maxLen = FerrislmBroadcastReceivers.MAX_PROMPT_LENGTH
            if (queryText.length > maxLen || instruction.length > maxLen) {
                Log.w(LOG_TAG, "Rejected inbound assist intent ($action): extra exceeds $maxLen chars")
                return
            }
            val extras = mutableMapOf<String, Any>(
                BridgeWireProtocol.KEY_ASSIST_ACTION to action,
                BridgeWireProtocol.KEY_ASSIST_VOICE to isVoice
            )
            if (assistPackage != null) extras[BridgeWireProtocol.KEY_ASSIST_PACKAGE] = assistPackage
            val intentId = nextIntentId()
            enqueueBoundedEvent(
                pendingAiIntents,
                mapOf(
                    ShareIntentFileHelper.KEY_INTENT_ID to intentId,
                    ShareIntentFileHelper.KEY_KIND to ShareIntentFileHelper.KIND_ASSIST_INVOCATION,
                    BridgeWireProtocol.KEY_SOURCE_PACKAGE to sourcePackage,
                    BridgeWireProtocol.KEY_INSTRUCTION to instruction,
                    BridgeWireProtocol.KEY_SELECTED_TEXT to queryText,
                    BridgeWireProtocol.KEY_SHARED_URIS to emptyList<String>(),
                    BridgeWireProtocol.KEY_EXTRAS to extras,
                    BridgeWireProtocol.KEY_EXPECTS_REPLY to false,
                    ShareIntentFileHelper.KEY_TAINTED to true
                )
            )
            Log.i(LOG_TAG, "Recorded inbound assist intent id=$intentId action=$action voice=$isVoice source=$sourcePackage queryLen=${queryText.length}")
            notifyCanonicalChannel(
                BridgeWireProtocol.METHOD_ON_ASSIST_INTENT_READY,
                mapOf(
                    ShareIntentFileHelper.KEY_INTENT_ID to intentId,
                    ShareIntentFileHelper.KEY_KIND to ShareIntentFileHelper.KIND_ASSIST_INVOCATION,
                    BridgeWireProtocol.KEY_ASSIST_ACTION to action,
                    BridgeWireProtocol.KEY_ASSIST_VOICE to isVoice,
                    BridgeWireProtocol.KEY_SOURCE_PACKAGE to sourcePackage
                )
            )
        }

        fun recordInboundActivityIntent(activity: Activity, intent: Intent) {
            val action = intent.action ?: return
            if (isAssistAction(action)) {
                recordInboundAssistIntent(activity, intent, action)
                return
            }
            if (action == Intent.ACTION_SEND || action == Intent.ACTION_SEND_MULTIPLE) {
                val appContext = activity.applicationContext
                val sourcePackage = activity.callingPackage?.takeIf { it.isNotBlank() }
                    ?: activity.referrer?.host?.takeIf { it.isNotBlank() }
                    ?: ""
                val intentCopy = Intent(intent)
                shareIntakeExecutor.execute {
                    try {
                        ShareIntentFileHelper.buildContextAiIntentPayload(
                            context = appContext,
                            intent = intentCopy,
                            sourcePackage = sourcePackage,
                            nextIntentId = ::nextIntentId,
                            perStreamTimeoutMs = SHARE_STREAM_TIMEOUT_MS
                        )?.let { payload ->
                            enqueueBoundedEvent(pendingAiIntents, payload)
                            val intentId = payload[ShareIntentFileHelper.KEY_INTENT_ID]?.toString() ?: ""
                            notifyCanonicalChannel(
                                BridgeWireProtocol.METHOD_ON_SHARE_INTENT_READY,
                                mapOf(ShareIntentFileHelper.KEY_INTENT_ID to intentId)
                            )
                        }
                    } catch (err: Exception) {
                        Log.w(LOG_TAG, "Background share-intent intake failed: ${err.message}")
                    }
                }
                return
            }
            ShareIntentFileHelper.buildActivityAiIntentPayload(
                activity = activity,
                intent = intent,
                nextIntentId = ::nextIntentId,
                perStreamTimeoutMs = SHARE_STREAM_TIMEOUT_MS
            )?.let { enqueueBoundedEvent(pendingAiIntents, it) }
        }

        fun recordInboundBroadcastAiIntent(
            requestId: String,
            prompt: String,
            instruction: String,
            sourcePackage: String
        ) {
            ShareIntentFileHelper.buildBroadcastAiIntentPayload(
                requestId = requestId,
                prompt = prompt,
                instruction = instruction,
                sourcePackage = sourcePackage,
                nextIntentId = ::nextIntentId
            )?.let { enqueueBoundedEvent(pendingAiIntents, it) }
        }
    }
}
