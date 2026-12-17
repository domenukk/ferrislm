package com.ferrislm.app.service

import android.app.AlarmManager
import android.app.Notification
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.OutOfQuotaPolicy
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.ferrislm.app.bridge.HostDeviceBridgePlugin
import com.google.common.util.concurrent.ListenableFuture
import io.flutter.FlutterInjector
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.embedding.engine.dart.DartExecutor
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutionException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlin.coroutines.resume

/**
 * Wire contract shared with `app/lib/src/core/platform/scheduled_script_wakeups.dart`.
 *
 * Dart → native on [CHANNEL_NAME]:
 * - `arm {storeDir, dueAtMs}` → `null` once Exact Alarm + WorkManager accepted the request
 * - `cancel` → `null` once the Exact Alarm and unique work are cancelled
 *
 * Native → Dart on [CHANNEL_NAME] (only while the main engine is alive):
 * - `fireDue` → `{firedTaskIds, nextDueAtMs?}`
 *
 * Dart → native on [HEADLESS_CHANNEL_NAME] (headless engine only):
 * - `done {firedTaskIds, nextDueAtMs?}` / `failed {message}`
 */
internal object ScheduledScriptWakeupContract {
    const val CHANNEL_NAME = "com.ferrislm.app/scheduled_script_wakeups"
    const val HEADLESS_CHANNEL_NAME = "com.ferrislm.app/scheduled_script_wakeups/headless"

    const val METHOD_ARM = "arm"
    const val METHOD_CANCEL = "cancel"
    const val METHOD_FIRE_DUE = "fireDue"
    const val METHOD_DONE = "done"
    const val METHOD_FAILED = "failed"

    const val KEY_STORE_DIR = "storeDir"
    const val KEY_DUE_AT_MS = "dueAtMs"
    const val KEY_FGS_OWNER_KEY = "fgsOwnerKey"
    const val KEY_FIRED_TASK_IDS = "firedTaskIds"
    const val KEY_NEXT_DUE_AT_MS = "nextDueAtMs"
    const val KEY_MESSAGE = "message"

    const val UNIQUE_WORK_NAME = "ferrislm_scheduled_script_wakeup"
    const val WORK_TAG = "ferrislm_scheduled_scripts"
    const val PREFS_NAME = "ferrislm_scheduled_scripts_prefs"
    const val ACTION_EXACT_WAKEUP = "com.ferrislm.app.action.SCHEDULED_SCRIPT_EXACT_WAKEUP"
    const val ALARM_REQUEST_CODE = 1002
    const val WAKE_LOCK_TAG = "ferrislm:scheduled_script_gpu"
    const val FGS_OWNER_KEY_PREFIX = "script:"
    const val UNSET_DUE_AT_MS = -1L

    fun fgsOwnerKeyForDueAt(dueAtMs: Long, fallbackId: String = "scheduled"): String {
        return if (dueAtMs > 0L) {
            "$FGS_OWNER_KEY_PREFIX$dueAtMs"
        } else {
            "$FGS_OWNER_KEY_PREFIX$fallbackId"
        }
    }

    const val ERROR_INVALID_ARGUMENT = "invalid_argument"
    const val ERROR_WORKMANAGER = "workmanager"
    const val ERROR_DETACHED = "detached"

    /** Library holding the `@pragma('vm:entry-point')` headless entrypoint. */
    const val DART_LIBRARY_URI =
        "package:ferrislm_app/src/core/platform/scheduled_script_wakeups_io.dart"
    const val DART_ENTRYPOINT = "scheduledScriptWakeupMain"
    const val DART_FLUSH_DEVICE_ENTRYPOINT = "flushDeviceSideEffectsHeadlessMain"

    /** Output data keys of [FerrislmScheduledScriptWorker]. */
    const val OUT_FIRED_TASK_IDS = "fired_task_ids"
    const val OUT_NEXT_DUE_AT_MS = "next_due_at_ms"
    const val OUT_RAN_IN_FOREGROUND = "ran_in_foreground"
    const val OUT_MESSAGE = "message"
}

/** Outcome of one wake-up as reported by Dart. */
internal sealed class WakeupOutcome {
    data class Done(val firedTaskIds: List<String>, val nextDueAtMs: Long?) : WakeupOutcome()
    data class Failed(val message: String) : WakeupOutcome()
    data object BridgeNotReady : WakeupOutcome()
}

/** Parses the `{firedTaskIds, nextDueAtMs?}` reply produced by the Dart bridge. */
internal fun parseWakeupReply(reply: Any?): WakeupOutcome {
    val map = reply as? Map<*, *>
        ?: return WakeupOutcome.Failed("protocol: expected a map reply, got ${reply?.javaClass?.name}")
    val rawIds = map[ScheduledScriptWakeupContract.KEY_FIRED_TASK_IDS] as? List<*>
        ?: return WakeupOutcome.Failed("protocol: missing ${ScheduledScriptWakeupContract.KEY_FIRED_TASK_IDS}")
    val ids = rawIds.map { it as? String ?: return WakeupOutcome.Failed("protocol: task id is not a string") }
    val next = map[ScheduledScriptWakeupContract.KEY_NEXT_DUE_AT_MS]
    val nextDue = when (next) {
        null -> null
        is Number -> next.toLong()
        else -> return WakeupOutcome.Failed("protocol: ${ScheduledScriptWakeupContract.KEY_NEXT_DUE_AT_MS} is not a number")
    }
    return WakeupOutcome.Done(ids, nextDue)
}

/**
 * Arms and cancels both the Android Exact Alarm (`AlarmManager.setExactAndAllowWhileIdle`)
 * and the durable `WorkManager` request, persisting `(storeDir, dueAtMs)` in
 * `SharedPreferences` so `BOOT_COMPLETED` / `MY_PACKAGE_REPLACED` can re-arm after reboot.
 */
internal object ScheduledScriptWakeupScheduler {
    private const val LOG_TAG = "FerrislmScheduledScripts"

    fun arm(context: Context, storeDir: String, dueAtMs: Long, onDone: (Throwable?) -> Unit) {
        context.getSharedPreferences(ScheduledScriptWakeupContract.PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(ScheduledScriptWakeupContract.KEY_STORE_DIR, storeDir)
            .putLong(ScheduledScriptWakeupContract.KEY_DUE_AT_MS, dueAtMs)
            .apply()
        armExactAlarm(context, storeDir, dueAtMs)
        val delayMs = (dueAtMs - System.currentTimeMillis()).coerceAtLeast(0L)
        enqueueWorker(
            context = context,
            storeDir = storeDir,
            dueAtMs = dueAtMs,
            delayMs = delayMs,
            fgsOwnerKey = ScheduledScriptWakeupContract.fgsOwnerKeyForDueAt(dueAtMs),
            onDone = onDone
        )
    }

    /**
     * Enqueues an immediate expedited [FerrislmScheduledScriptWorker] without mutating
     * `SharedPreferences` or re-arming `AlarmManager` (preventing exact-alarm feedback loops).
     */
    fun enqueueImmediateWorker(
        context: Context,
        storeDir: String,
        dueAtMs: Long,
        fgsOwnerKey: String = ScheduledScriptWakeupContract.fgsOwnerKeyForDueAt(dueAtMs),
        onDone: (Throwable?) -> Unit
    ) {
        enqueueWorker(context, storeDir, dueAtMs, 0L, fgsOwnerKey, onDone)
    }

    fun releaseForegroundOwner(context: Context, ownerKey: String) {
        val stopIntent = Intent(context, FerrislmForegroundService::class.java).apply {
            action = FerrislmForegroundService.ACTION_STOP
            putExtra(FerrislmForegroundService.EXTRA_OWNER_KEY, ownerKey)
        }
        try {
            context.startService(stopIntent)
        } catch (err: Exception) {
            Log.w(
                LOG_TAG,
                "failed delivering ACTION_STOP for scheduled script owner=$ownerKey: ${err.message}",
                err
            )
            if (!FerrislmForegroundService.hasOtherActiveLeases(ownerKey)) {
                try {
                    context.stopService(Intent(context, FerrislmForegroundService::class.java))
                } catch (stopErr: Exception) {
                    Log.w(
                        LOG_TAG,
                        "stopService fallback failed for scheduled script owner=$ownerKey: ${stopErr.message}",
                        stopErr
                    )
                }
            }
        }
    }

    private fun enqueueWorker(
        context: Context,
        storeDir: String,
        dueAtMs: Long,
        delayMs: Long,
        fgsOwnerKey: String,
        onDone: (Throwable?) -> Unit
    ) {
        val workManager = WorkManager.getInstance(context)
        val infos = workManager.getWorkInfosForUniqueWork(ScheduledScriptWakeupContract.UNIQUE_WORK_NAME)
        infos.addListener({
            val running = try {
                infos.get().any { it.state == WorkInfo.State.RUNNING }
            } catch (err: ExecutionException) {
                onDone(err)
                return@addListener
            } catch (err: InterruptedException) {
                Thread.currentThread().interrupt()
                onDone(err)
                return@addListener
            }
            val policy = if (running) ExistingWorkPolicy.APPEND_OR_REPLACE else ExistingWorkPolicy.REPLACE
            val builder = OneTimeWorkRequestBuilder<FerrislmScheduledScriptWorker>()
                .setInitialDelay(delayMs, TimeUnit.MILLISECONDS)
                .setInputData(
                    Data.Builder()
                        .putString(ScheduledScriptWakeupContract.KEY_STORE_DIR, storeDir)
                        .putLong(ScheduledScriptWakeupContract.KEY_DUE_AT_MS, dueAtMs)
                        .putString(ScheduledScriptWakeupContract.KEY_FGS_OWNER_KEY, fgsOwnerKey)
                        .build()
                )
                .addTag(ScheduledScriptWakeupContract.WORK_TAG)
            if (delayMs == 0L) {
                builder.setExpedited(OutOfQuotaPolicy.RUN_AS_NON_EXPEDITED_WORK_REQUEST)
            }
            val operation = workManager.enqueueUniqueWork(
                ScheduledScriptWakeupContract.UNIQUE_WORK_NAME,
                policy,
                builder.build()
            )
            awaitOperation(context, operation.result, onDone)
            Log.i(LOG_TAG, "enqueued scheduled script worker with delay=${delayMs}ms (policy=$policy)")
        }, context.mainExecutor)
    }

    fun clearPersistedAndCancelExactAlarm(context: Context) {
        context.getSharedPreferences(ScheduledScriptWakeupContract.PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .clear()
            .apply()
        cancelExactAlarm(context)
    }

    suspend fun armSuspend(context: Context, storeDir: String, dueAtMs: Long): Throwable? =
        suspendCancellableCoroutine { continuation ->
            arm(context, storeDir, dueAtMs) { err ->
                if (continuation.isActive) {
                    continuation.resume(err)
                }
            }
        }

    fun cancel(context: Context, onDone: (Throwable?) -> Unit) {
        clearPersistedAndCancelExactAlarm(context)
        val workManager = WorkManager.getInstance(context)
        val infosFuture = workManager.getWorkInfosForUniqueWork(ScheduledScriptWakeupContract.UNIQUE_WORK_NAME)
        infosFuture.addListener({
            val infos = try {
                infosFuture.get()
            } catch (err: ExecutionException) {
                onDone(err.cause ?: err)
                return@addListener
            } catch (err: InterruptedException) {
                Thread.currentThread().interrupt()
                onDone(err)
                return@addListener
            }
            val hasRunning = infos.any { it.state == WorkInfo.State.RUNNING }
            if (!hasRunning) {
                val operation = workManager.cancelUniqueWork(ScheduledScriptWakeupContract.UNIQUE_WORK_NAME)
                awaitOperation(context, operation.result, onDone)
                return@addListener
            }
            // A FerrislmScheduledScriptWorker is currently executing (e.g. live fireDue clearing
            // the last task). Cancel only pending queued work items so the active worker finishes
            // cleanly instead of being interrupted with WorkerStoppedException.
            val pending = infos.filter {
                it.state == WorkInfo.State.ENQUEUED || it.state == WorkInfo.State.BLOCKED
            }
            if (pending.isEmpty()) {
                onDone(null)
                return@addListener
            }
            var remaining = pending.size
            var firstErr: Throwable? = null
            for (info in pending) {
                awaitOperation(context, workManager.cancelWorkById(info.id).result) { err ->
                    if (err != null && firstErr == null) {
                        firstErr = err
                    }
                    remaining -= 1
                    if (remaining == 0) {
                        onDone(firstErr)
                    }
                }
            }
        }, context.mainExecutor)
    }

    private fun buildAlarmPendingIntent(context: Context, storeDir: String?, dueAtMs: Long?): PendingIntent {
        val intent = Intent(context, FerrislmAlarmReceiver::class.java).apply {
            action = ScheduledScriptWakeupContract.ACTION_EXACT_WAKEUP
            if (storeDir != null) putExtra(ScheduledScriptWakeupContract.KEY_STORE_DIR, storeDir)
            if (dueAtMs != null) putExtra(ScheduledScriptWakeupContract.KEY_DUE_AT_MS, dueAtMs)
        }
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        return PendingIntent.getBroadcast(
            context,
            ScheduledScriptWakeupContract.ALARM_REQUEST_CODE,
            intent,
            flags
        )
    }

    private fun armExactAlarm(context: Context, storeDir: String, dueAtMs: Long) {
        val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        val pendingIntent = buildAlarmPendingIntent(context, storeDir, dueAtMs)
        val canExact = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            alarmManager.canScheduleExactAlarms()
        } else {
            true
        }
        try {
            if (canExact) {
                alarmManager.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, dueAtMs, pendingIntent)
            } else {
                alarmManager.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, dueAtMs, pendingIntent)
            }
        } catch (err: SecurityException) {
            Log.w(LOG_TAG, "exact alarm permission denied; falling back to setAndAllowWhileIdle", err)
            alarmManager.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, dueAtMs, pendingIntent)
        }
    }

    private fun cancelExactAlarm(context: Context) {
        val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager ?: return
        val pendingIntent = buildAlarmPendingIntent(context, null, null)
        alarmManager.cancel(pendingIntent)
    }

    private fun awaitOperation(
        context: Context,
        future: ListenableFuture<*>,
        onDone: (Throwable?) -> Unit
    ) {
        future.addListener({
            try {
                future.get()
                onDone(null)
            } catch (err: ExecutionException) {
                onDone(err.cause ?: err)
            }
        }, context.mainExecutor)
    }
}

/**
 * BroadcastReceiver for `AlarmManager.setExactAndAllowWhileIdle` (`ACTION_EXACT_WAKEUP`)
 * and `BOOT_COMPLETED` / `MY_PACKAGE_REPLACED`.
 *
 * On Android 12–15 (`API 31–35`), a BroadcastReceiver invoked by an exact alarm holds the
 * OS `POLICY_REASON_EXACT_ALARM` exemption to start `FerrislmForegroundService` from
 * background/Deep Doze (`IDLE`) and acquire a `PowerManager.PARTIAL_WAKE_LOCK` so headless
 * Vulkan Compute GPU queues (`VkDevice` / `VK_QUEUE_COMPUTE_BIT`) can run without an Activity.
 */
class FerrislmAlarmReceiver : BroadcastReceiver() {
    companion object {
        private const val LOG_TAG = "FerrislmScheduledScripts"
        private const val UNSET_DUE_AT_MS = -1L
        private const val SCHEDULED_SCRIPT_TURN_ID = "scheduled_script"
        private val RECEIVER_WAKE_LOCK_MS = TimeUnit.MINUTES.toMillis(2)
    }

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        val prefs = context.getSharedPreferences(ScheduledScriptWakeupContract.PREFS_NAME, Context.MODE_PRIVATE)

        when (action) {
            Intent.ACTION_BOOT_COMPLETED,
            Intent.ACTION_MY_PACKAGE_REPLACED -> {
                // Strictly ignore external broadcast extras on boot / package-replace recovery;
                // only arm persisted state stored in MODE_PRIVATE SharedPreferences.
                val storeDir = prefs.getString(ScheduledScriptWakeupContract.KEY_STORE_DIR, null)
                val dueAtMs = prefs.getLong(
                    ScheduledScriptWakeupContract.KEY_DUE_AT_MS,
                    UNSET_DUE_AT_MS
                )
                if (storeDir.isNullOrEmpty() || dueAtMs <= 0L) return
                val pendingResult = goAsync()
                try {
                    ScheduledScriptWakeupScheduler.arm(context, storeDir, dueAtMs) { err ->
                        try {
                            if (err != null) {
                                Log.e(LOG_TAG, "failed to re-arm scheduled script wakeup after $action", err)
                            }
                        } finally {
                            pendingResult.finish()
                        }
                    }
                } catch (err: Exception) {
                    Log.e(LOG_TAG, "failed dispatching boot re-arm after $action", err)
                    pendingResult.finish()
                }
            }
            ScheduledScriptWakeupContract.ACTION_EXACT_WAKEUP -> {
                val storeDir = prefs.getString(ScheduledScriptWakeupContract.KEY_STORE_DIR, null)
                    ?: intent.getStringExtra(ScheduledScriptWakeupContract.KEY_STORE_DIR)
                val dueAtMs = prefs.getLong(
                    ScheduledScriptWakeupContract.KEY_DUE_AT_MS,
                    intent.getLongExtra(ScheduledScriptWakeupContract.KEY_DUE_AT_MS, UNSET_DUE_AT_MS)
                )
                if (storeDir.isNullOrEmpty() || dueAtMs <= 0L) return
                val pendingResult = goAsync()
                val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
                val wakeLock = powerManager?.newWakeLock(
                    PowerManager.PARTIAL_WAKE_LOCK,
                    ScheduledScriptWakeupContract.WAKE_LOCK_TAG
                )?.apply {
                    setReferenceCounted(false)
                    acquire(RECEIVER_WAKE_LOCK_MS)
                }
                val releaseAndFinish = {
                    try {
                        if (wakeLock?.isHeld == true) {
                            wakeLock.release()
                        }
                    } catch (err: RuntimeException) {
                        Log.w(LOG_TAG, "failed releasing exact wakeup receiver wakelock", err)
                    } finally {
                        pendingResult.finish()
                    }
                }
                val ownerKey = ScheduledScriptWakeupContract.fgsOwnerKeyForDueAt(dueAtMs)
                val fgsIntent = Intent(context, FerrislmForegroundService::class.java).apply {
                    this.action = FerrislmForegroundService.ACTION_START
                    putExtra(FerrislmForegroundService.EXTRA_OWNER_KEY, ownerKey)
                    putExtra(FerrislmForegroundService.EXTRA_TURN_ID, SCHEDULED_SCRIPT_TURN_ID)
                }
                var fgsStarted = false
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        context.startForegroundService(fgsIntent)
                    } else {
                        context.startService(fgsIntent)
                    }
                    fgsStarted = true
                } catch (err: IllegalStateException) {
                    Log.w(LOG_TAG, "startForegroundService from exact alarm receiver deferred to worker", err)
                } catch (err: SecurityException) {
                    Log.w(LOG_TAG, "startForegroundService permission denied; deferring to worker", err)
                }
                try {
                    ScheduledScriptWakeupScheduler.enqueueImmediateWorker(
                        context = context,
                        storeDir = storeDir,
                        dueAtMs = dueAtMs,
                        fgsOwnerKey = ownerKey
                    ) { err ->
                        try {
                            if (err != null) {
                                Log.e(LOG_TAG, "exact wakeup worker trigger failed", err)
                                if (fgsStarted) {
                                    ScheduledScriptWakeupScheduler.releaseForegroundOwner(context, ownerKey)
                                }
                            }
                        } finally {
                            releaseAndFinish()
                        }
                    }
                } catch (err: Exception) {
                    Log.e(LOG_TAG, "exact wakeup enqueue threw synchronously", err)
                    if (fgsStarted) {
                        ScheduledScriptWakeupScheduler.releaseForegroundOwner(context, ownerKey)
                    }
                    releaseAndFinish()
                }
            }
        }
    }
}

/**
 * Flutter plugin registered by `MainActivity`; owns the Dart ↔ native channel.
 *
 * While the main engine is attached, [liveChannel] lets the worker fire due tasks in
 * that engine instead of booting a second one against the same store.
 */
class ScheduledScriptWakeupPlugin : FlutterPlugin, MethodChannel.MethodCallHandler {
    companion object {
        @Volatile
        var liveChannel: MethodChannel? = null
            private set
    }

    private var context: Context? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        liveChannel = MethodChannel(binding.binaryMessenger, ScheduledScriptWakeupContract.CHANNEL_NAME).also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        liveChannel?.setMethodCallHandler(null)
        liveChannel = null
        context = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        val appContext = context
        if (appContext == null) {
            result.error(ScheduledScriptWakeupContract.ERROR_DETACHED, "plugin detached from engine", null)
            return
        }
        val complete: (Throwable?) -> Unit = { err ->
            if (err == null) {
                result.success(null)
            } else {
                result.error(ScheduledScriptWakeupContract.ERROR_WORKMANAGER, err.message ?: err.toString(), null)
            }
        }
        when (call.method) {
            ScheduledScriptWakeupContract.METHOD_ARM -> {
                val storeDir = call.argument<String>(ScheduledScriptWakeupContract.KEY_STORE_DIR)
                val dueAtMs = call.argument<Number>(ScheduledScriptWakeupContract.KEY_DUE_AT_MS)?.toLong()
                if (storeDir.isNullOrEmpty() || dueAtMs == null) {
                    result.error(
                        ScheduledScriptWakeupContract.ERROR_INVALID_ARGUMENT,
                        "arm requires non-empty storeDir and integer dueAtMs",
                        null
                    )
                    return
                }
                ScheduledScriptWakeupScheduler.arm(appContext, storeDir, dueAtMs, complete)
            }
            ScheduledScriptWakeupContract.METHOD_CANCEL ->
                ScheduledScriptWakeupScheduler.cancel(appContext, complete)
            else -> result.notImplemented()
        }
    }
}

/**
 * WorkManager worker that runs due scheduled scripts at the armed instant.
 *
 * If the main Flutter engine is alive it asks it to fire (no second `ChatApp`);
 * otherwise it boots a headless engine on [ScheduledScriptWakeupContract.DART_ENTRYPOINT]
 * which initialises Rust against the recorded store directory, fires, and reports back.
 */
class FerrislmScheduledScriptWorker(
    context: Context,
    params: WorkerParameters
) : CoroutineWorker(context, params) {
    companion object {
        private const val LOG_TAG = "FerrislmScheduledScripts"
        const val NOTIFICATION_ID = 1002

        /** WorkManager stops non-foreground workers after ten minutes; stay under it. */
        private val RUN_TIMEOUT_MS = TimeUnit.MINUTES.toMillis(9)

        init {
            try {
                System.loadLibrary("flm_ffi")
            } catch (err: UnsatisfiedLinkError) {
                Log.w(LOG_TAG, "libflm_ffi.so not preloaded in companion init", err)
            }
        }

        /**
         * Direct Rust JNI headless entrypoint (`L109.C.1`) that ticks both `ScriptScheduler`
         * and `DurableOrchestrator` without spinning up a secondary `FlutterEngine` (~40-80 MB).
         *
         * Returns the next due instant in Unix milliseconds (`>= 0`), `-1L` when no further tasks
         * are armed, or `-2L` on error.
         */
        @JvmStatic
        external fun nativeFireDueScheduledTasks(storeDir: String): Long

        /**
         * Returns `true` when a headless scheduled Python script queued host OS side effects
         * (`CalendarContract`, Android intents, `BroadcastReceiver` subscriptions) requiring
         * `HostDeviceBridgePlugin` MethodChannel execution.
         */
        @JvmStatic
        external fun nativeHasPendingDeviceSideEffects(): Boolean
    }

    override suspend fun doWork(): Result {
        val dueAtMs = inputData.getLong(
            ScheduledScriptWakeupContract.KEY_DUE_AT_MS,
            ScheduledScriptWakeupContract.UNSET_DUE_AT_MS
        )
        val fgsOwnerKey = inputData.getString(ScheduledScriptWakeupContract.KEY_FGS_OWNER_KEY)
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: ScheduledScriptWakeupContract.fgsOwnerKeyForDueAt(dueAtMs, id.toString())
        val storeDir = inputData.getString(ScheduledScriptWakeupContract.KEY_STORE_DIR)
        if (storeDir.isNullOrEmpty()) {
            ScheduledScriptWakeupScheduler.releaseForegroundOwner(applicationContext, fgsOwnerKey)
            return Result.failure(failureData("missing ${ScheduledScriptWakeupContract.KEY_STORE_DIR} input"))
        }
        val powerManager = applicationContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val wakeLock = powerManager?.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK,
            ScheduledScriptWakeupContract.WAKE_LOCK_TAG
        )?.apply {
            setReferenceCounted(false)
            acquire(RUN_TIMEOUT_MS)
        }
        val inForeground = enterForegroundIfAllowed()
        var ranHeadless = false
        val outcome = try {
            withTimeout(RUN_TIMEOUT_MS) {
                val live = ScheduledScriptWakeupPlugin.liveChannel
                if (live != null) {
                    when (val liveOutcome = fireOnLiveEngine(live)) {
                        is WakeupOutcome.BridgeNotReady -> {
                            Log.w(
                                LOG_TAG,
                                "live Dart wake-up bridge not yet mounted; running direct headless JNI wake-up"
                            )
                            ranHeadless = true
                            fireHeadless(storeDir)
                        }
                        else -> liveOutcome
                    }
                } else {
                    ranHeadless = true
                    fireHeadless(storeDir)
                }
            }
        } catch (err: TimeoutCancellationException) {
            return Result.failure(failureData("wake-up exceeded ${RUN_TIMEOUT_MS}ms: ${err.message}"))
        } finally {
            try {
                if (wakeLock?.isHeld == true) {
                    wakeLock.release()
                }
            } catch (err: RuntimeException) {
                Log.w(LOG_TAG, "failed releasing scheduled script wakelock", err)
            }
            ScheduledScriptWakeupScheduler.releaseForegroundOwner(applicationContext, fgsOwnerKey)
        }
        return when (outcome) {
            is WakeupOutcome.BridgeNotReady -> {
                Log.e(LOG_TAG, "scheduled script wake-up bridge remained unready")
                Result.failure(failureData("fireDue not implemented by the Dart bridge"))
            }
            is WakeupOutcome.Failed -> {
                Log.e(LOG_TAG, "scheduled script wake-up failed: ${outcome.message}")
                Result.failure(failureData(outcome.message))
            }
            is WakeupOutcome.Done -> {
                val next = outcome.nextDueAtMs
                // The live engine re-arms or cancels itself through the plugin; headless runs must do it here.
                if (ranHeadless || ScheduledScriptWakeupPlugin.liveChannel == null) {
                    if (next != null) {
                        val armErr = ScheduledScriptWakeupScheduler.armSuspend(
                            applicationContext,
                            storeDir,
                            next
                        )
                        if (armErr != null) {
                            Log.e(LOG_TAG, "re-arm after headless run failed", armErr)
                        }
                    } else {
                        // Clear persisted prefs and exact alarm without calling cancelUniqueWork on this
                        // currently-finishing worker (which would mark this completed job CANCELLED).
                        ScheduledScriptWakeupScheduler.clearPersistedAndCancelExactAlarm(applicationContext)
                    }
                }
                val data = Data.Builder()
                    .putStringArray(ScheduledScriptWakeupContract.OUT_FIRED_TASK_IDS, outcome.firedTaskIds.toTypedArray())
                    .putBoolean(ScheduledScriptWakeupContract.OUT_RAN_IN_FOREGROUND, inForeground)
                if (next != null) data.putLong(ScheduledScriptWakeupContract.OUT_NEXT_DUE_AT_MS, next)
                Result.success(data.build())
            }
        }
    }

    private fun failureData(message: String): Data =
        Data.Builder().putString(ScheduledScriptWakeupContract.OUT_MESSAGE, message).build()

    /**
     * Promotes the job to a dataSync foreground service so long scripts are not killed.
     *
     * Android 12+ refuses foreground promotion from the background in some states
     * (`ForegroundServiceStartNotAllowedException`, an `IllegalStateException`); the
     * run then continues under the plain worker budget and reports that in its output.
     */
    private suspend fun enterForegroundIfAllowed(): Boolean = try {
        setForeground(buildForegroundInfo())
        true
    } catch (err: IllegalStateException) {
        Log.w(LOG_TAG, "foreground promotion refused; running under the worker budget", err)
        false
    }

    private fun buildForegroundInfo(): ForegroundInfo {
        ensureNotificationChannel()
        val notification: Notification =
            NotificationCompat.Builder(applicationContext, FerrislmForegroundService.CHANNEL_ID)
                .setContentTitle("Ferrislm Scheduled Scripts")
                .setContentText("Running due scheduled scripts")
                .setSmallIcon(android.R.drawable.ic_popup_sync)
                .setOngoing(true)
                .setPriority(NotificationCompat.PRIORITY_LOW)
                .build()
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            ForegroundInfo(NOTIFICATION_ID, notification)
        }
    }

    private fun ensureNotificationChannel() {
        FerrislmForegroundService.ensureNotificationChannel(applicationContext)
    }

    private suspend fun fireOnLiveEngine(channel: MethodChannel): WakeupOutcome =
        withContext(Dispatchers.Main) {
            suspendCancellableCoroutine { continuation ->
                channel.invokeMethod(
                    ScheduledScriptWakeupContract.METHOD_FIRE_DUE,
                    null,
                    object : MethodChannel.Result {
                        override fun success(result: Any?) {
                            if (continuation.isActive) continuation.resume(parseWakeupReply(result))
                        }

                        override fun error(errorCode: String, errorMessage: String?, errorDetails: Any?) {
                            if (continuation.isActive) {
                                continuation.resume(WakeupOutcome.Failed("$errorCode: ${errorMessage ?: ""}"))
                            }
                        }

                        override fun notImplemented() {
                            if (continuation.isActive) {
                                continuation.resume(WakeupOutcome.BridgeNotReady)
                            }
                        }
                    }
                )
            }
        }

    private suspend fun fireHeadless(storeDir: String): WakeupOutcome {
        try {
            val (nextDue, needsSideEffectFlush) = withContext(Dispatchers.IO) {
                val due = nativeFireDueScheduledTasks(storeDir)
                val pending = due != -2L && nativeHasPendingDeviceSideEffects()
                due to pending
            }
            if (nextDue == -2L) {
                return WakeupOutcome.Failed("nativeFireDueScheduledTasks returned -2L for storeDir=$storeDir")
            }
            if (needsSideEffectFlush) {
                val flushOutcome = runHeadlessFlutterEntrypoint(
                    entrypointName = ScheduledScriptWakeupContract.DART_FLUSH_DEVICE_ENTRYPOINT,
                    args = listOf(storeDir)
                )
                if (flushOutcome is WakeupOutcome.Failed) {
                    Log.w(LOG_TAG, "headless device side-effect flush failed: ${flushOutcome.message}")
                }
            }
            return WakeupOutcome.Done(
                firedTaskIds = emptyList(),
                nextDueAtMs = if (nextDue >= 0L) nextDue else null
            )
        } catch (err: UnsatisfiedLinkError) {
            Log.w(
                LOG_TAG,
                "nativeFireDueScheduledTasks JNI symbol unavailable; falling back to headless FlutterEngine",
                err
            )
        }
        return runHeadlessFlutterEntrypoint(
            entrypointName = ScheduledScriptWakeupContract.DART_ENTRYPOINT,
            args = listOf(storeDir)
        )
    }

    private suspend fun runHeadlessFlutterEntrypoint(
        entrypointName: String,
        args: List<String>,
    ): WakeupOutcome = withContext(Dispatchers.Main) {
        val loader = FlutterInjector.instance().flutterLoader()
        loader.startInitialization(applicationContext)
        loader.ensureInitializationComplete(applicationContext, null)
        val engine = FlutterEngine(applicationContext)
        engine.plugins.add(HostDeviceBridgePlugin())
        try {
            suspendCancellableCoroutine { continuation ->
                MethodChannel(engine.dartExecutor.binaryMessenger, ScheduledScriptWakeupContract.HEADLESS_CHANNEL_NAME)
                    .setMethodCallHandler { call, result ->
                        val outcome = when (call.method) {
                            ScheduledScriptWakeupContract.METHOD_DONE -> parseWakeupReply(call.arguments)
                            ScheduledScriptWakeupContract.METHOD_FAILED -> WakeupOutcome.Failed(
                                call.argument<String>(ScheduledScriptWakeupContract.KEY_MESSAGE)
                                    ?: "headless run failed without a message"
                            )
                            else -> WakeupOutcome.Failed("unexpected headless method ${call.method}")
                        }
                        result.success(null)
                        if (continuation.isActive) continuation.resume(outcome)
                    }
                engine.dartExecutor.executeDartEntrypoint(
                    DartExecutor.DartEntrypoint(
                        loader.findAppBundlePath(),
                        ScheduledScriptWakeupContract.DART_LIBRARY_URI,
                        entrypointName
                    ),
                    args
                )
            }
        } finally {
            engine.destroy()
        }
    }
}
