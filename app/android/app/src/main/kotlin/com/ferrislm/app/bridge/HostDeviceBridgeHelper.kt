package com.ferrislm.app.bridge

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import android.hardware.Sensor
import android.hardware.SensorManager
import android.location.Address
import android.location.Geocoder
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.CancellationSignal
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.provider.AlarmClock
import android.provider.MediaStore
import android.provider.Settings
import android.util.Log
import android.webkit.MimeTypeMap
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Android system provider helper routines for [HostDeviceBridgePlugin].
 *
 * Implements real queries against [CalendarContract] and [ContactsContract],
 * hardware motion detection via [SensorManager], and Termux `RUN_COMMAND_SERVICE`
 * (`com.termux.app.RunCommandService`) IPC for Android `apt`/`pkg` execution.
 */
object HostDeviceBridgeHelper {
    private const val LOG_TAG = "HostDeviceBridgeHelper"
    private const val CORRELATION_NONCE_BYTES = 16
    private const val FILE_PROVIDER_AUTHORITY_SUFFIX = ".fileprovider"
    private const val OUTBOUND_SHARE_CACHE_SUBDIR = "shared_outbound"
    private const val OUTBOUND_WORKSPACE_FILES_SUBDIR = "workspace"
    private const val ANDROID_DATA_DATA_PREFIX = "/data/data"
    private const val ANDROID_DATA_USER_PREFIX = "/data/user"
    private const val ANDROID_DATA_USER_DE_PREFIX = "/data/user_de"
    private const val MAX_OUTBOUND_SHARE_BYTES = 50L * 1024L * 1024L
    private const val DRIVING_SPEED_MPS = 6.0f
    private const val RUNNING_SPEED_MPS = 1.8f
    private const val WALKING_SPEED_MPS = 0.4f
    private const val LOCATION_FRESHNESS_MAX_AGE_MS = 2L * 60L * 1000L
    private const val LOCATION_CURRENT_FIX_TIMEOUT_MS = 4_000L
    private const val GEOCODER_TIMEOUT_MS = 3_000L
    private val locationExecutor: java.util.concurrent.ExecutorService =
        java.util.concurrent.Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "FerrislmLocationIo").apply { isDaemon = true }
        }
    private val POSIX_ENV_KEY_REGEX = Regex("^[A-Za-z_][A-Za-z0-9_]*$")
    private val ALLOWED_OUTBOUND_URI_SCHEMES = setOf(
        "https",
        "http",
        "mailto",
        "tel",
        "sms",
        "smsto",
        "geo"
    )
    private val BLOCKED_OUTBOUND_ACTIONS = setOf(
        Intent.ACTION_CALL,
        "android.intent.action.CALL_PRIVILEGED",
        Intent.ACTION_DELETE,
        "android.intent.action.UNINSTALL_PACKAGE",
        "android.intent.action.INSTALL_PACKAGE",
        TERMUX_RUN_COMMAND_ACTION
    )
    private val ALLOWED_DISPATCH_INTENT_ACTIONS = setOf(
        Intent.ACTION_VIEW,
        Intent.ACTION_SEND,
        Intent.ACTION_SEND_MULTIPLE,
        Intent.ACTION_SENDTO,
        Intent.ACTION_DIAL,
        Intent.ACTION_INSERT,
        Intent.ACTION_EDIT,
        Intent.ACTION_SEARCH,
        Intent.ACTION_WEB_SEARCH,
        Intent.ACTION_GET_CONTENT,
        Intent.ACTION_OPEN_DOCUMENT,
        Intent.ACTION_MAIN,
        AlarmClock.ACTION_SET_ALARM,
        AlarmClock.ACTION_SET_TIMER,
        AlarmClock.ACTION_SHOW_ALARMS,
        AlarmClock.ACTION_SHOW_TIMERS,
        MediaStore.ACTION_IMAGE_CAPTURE,
        MediaStore.ACTION_VIDEO_CAPTURE,
        Settings.ACTION_SETTINGS,
        Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
        Settings.ACTION_WIFI_SETTINGS,
        Settings.ACTION_BLUETOOTH_SETTINGS
    )
    private val SENSITIVE_PATH_PREFIXES = listOf("/proc", "/sys", "/dev")
    private val BLOCKED_APP_PRIVATE_DIR_NAMES = setOf(
        "shared_prefs",
        "databases",
        "app_flutter",
        "code_cache",
        "no_backup"
    )
    const val TERMUX_PACKAGE_NAME = "com.termux"
    const val TERMUX_RUN_COMMAND_PERMISSION = "com.termux.permission.RUN_COMMAND"
    const val TERMUX_RUN_COMMAND_ACTION = "com.termux.RUN_COMMAND"
    const val TERMUX_RUN_COMMAND_SERVICE = "com.termux.app.RunCommandService"
    const val TERMUX_PREFIX_DIR = "/data/data/com.termux/files/usr"
    const val TERMUX_BIN_DIR = "/data/data/com.termux/files/usr/bin"
    const val TERMUX_HOME_DIR = "/data/data/com.termux/files/home"
    const val TERMUX_BASH_PATH = "/data/data/com.termux/files/usr/bin/bash"
    const val TERMUX_APT_PATH = "/data/data/com.termux/files/usr/bin/apt"
    const val TERMUX_PKG_PATH = "/data/data/com.termux/files/usr/bin/pkg"
    private const val TERMUX_DATA_DIR_PREFIX = "/data/data/com.termux"
    private const val TERMUX_USER_DATA_DIR_PREFIX = "/data/user/0/com.termux"
    private const val ANDROID_SDCARD_PREFIX = "/sdcard"
    private const val ANDROID_EMULATED_STORAGE_PREFIX = "/storage/emulated/0"
    private const val EXTRA_COMMAND_PATH = "com.termux.RUN_COMMAND_PATH"
    private const val EXTRA_ARGUMENTS = "com.termux.RUN_COMMAND_ARGUMENTS"
    private const val EXTRA_WORKDIR = "com.termux.RUN_COMMAND_WORKDIR"
    private const val EXTRA_BACKGROUND = "com.termux.RUN_COMMAND_BACKGROUND"
    private const val EXTRA_RUNNER = "com.termux.RUN_COMMAND_RUNNER"
    private const val EXTRA_SESSION_ACTION = "com.termux.RUN_COMMAND_SESSION_ACTION"
    private const val EXTRA_PENDING_INTENT = "com.termux.RUN_COMMAND_PENDING_INTENT"
    private const val EXTRA_RESULT_BUNDLE = "result"
    private const val RESULT_KEY_STDOUT = "stdout"
    private const val RESULT_KEY_STDERR = "stderr"
    private const val RESULT_KEY_EXIT_CODE = "exitCode"
    private const val RESULT_KEY_ERR = "err"
    private const val RESULT_KEY_ERRMSG = "errmsg"
    private const val RUNNER_APP_SHELL = "app-shell"
    private const val RUNNER_TERMINAL_SESSION = "terminal-session"
    private const val SESSION_ACTION_SWITCH_TO_NEW = "0"
    private const val TERMUX_RESULT_ACTION_PREFIX =
        "com.ferrislm.app.action.TERMUX_RUN_COMMAND_RESULT."
    private const val DEFAULT_COMMAND_TIMEOUT_MS = 30_000L
    private val termuxRequestSeq = AtomicInteger(1000)
    private val secureRandom = SecureRandom()
    private val termuxCallbackHandler: Handler by lazy {
        val thread = HandlerThread("TermuxIpcCallbackThread").apply {
            isDaemon = true
            start()
        }
        Handler(thread.looper)
    }

    init {
        try {
            System.loadLibrary("flm_ffi")
        } catch (err: UnsatisfiedLinkError) {
            Log.d(LOG_TAG, "libflm_ffi preload skipped in helper init: ${err.message}")
        }
    }

    private var appContext: Context? = null

    private fun generateCorrelationNonce(): String {
        val bytes = ByteArray(CORRELATION_NONCE_BYTES)
        secureRandom.nextBytes(bytes)
        val sb = StringBuilder(CORRELATION_NONCE_BYTES * 2)
        for (b in bytes) {
            sb.append(String.format(Locale.US, "%02x", b.toInt() and 0xFF))
        }
        return sb.toString()
    }

    /**
     * Normalizes a caller-supplied working directory so `com.termux.app.RunCommandService`
     * never aborts `TermuxFileUtils.validateDirectoryFileExistenceAndPermissions` when
     * `ferrisLM` passes its own private `/data/user/0/com.ferrislm.app/...` sandbox path.
     */
    fun resolveTermuxWorkdir(workdir: String?): String {
        val trimmed = workdir?.trim() ?: return TERMUX_HOME_DIR
        if (trimmed.isEmpty()) {
            return TERMUX_HOME_DIR
        }
        val accessibleByTermux = trimmed.startsWith(TERMUX_DATA_DIR_PREFIX) ||
            trimmed.startsWith(TERMUX_USER_DATA_DIR_PREFIX) ||
            trimmed.startsWith(ANDROID_SDCARD_PREFIX) ||
            trimmed.startsWith(ANDROID_EMULATED_STORAGE_PREFIX)
        return if (accessibleByTermux) trimmed else TERMUX_HOME_DIR
    }

    /**
     * Registers the Android Termux `com.termux.RUN_COMMAND` IPC runner with Rust
     * `flm_agent::terminal::register_global_termux_ipc_runner`, establishing Rust
     * as the Single Source of Truth for both the AI Agent and the terminal pane.
     */
    @JvmStatic
    external fun nativeRegisterTermuxRunner(): Boolean

    fun init(ctx: Context) {
        appContext = ctx.applicationContext
        try {
            nativeRegisterTermuxRunner()
        } catch (err: Throwable) {
            Log.d(LOG_TAG, "nativeRegisterTermuxRunner skipped: ${err.message}")
        }
    }

    /**
     * Validates an outbound `android_intent` dispatch against strict action, URI scheme,
     * component, and self-package security policies. Returns `null` if allowed, or an
     * actionable denial reason string if blocked.
     */
    fun validateOutboundAndroidIntent(
        ctx: Context,
        mode: String,
        action: String,
        packageName: String?,
        componentName: String?,
        dataUri: String?
    ): String? {
        val selfPkg = ctx.packageName
        val cleanAction = action.trim()
        val cleanPkg = packageName?.trim().orEmpty()
        val cleanComp = componentName?.trim().orEmpty()
        val cleanUri = dataUri?.trim().orEmpty()

        if (cleanPkg.equals(selfPkg, ignoreCase = true) ||
            BridgeWireProtocol.hasPackagePrefix(cleanComp, selfPkg) ||
            cleanAction.startsWith(BridgeWireProtocol.INTERNAL_ACTION_PREFIX, ignoreCase = true)
        ) {
            return "Targeting internal $selfPkg components or actions is not permitted"
        }

        if (AndroidIntentDispatchMode.fromWire(mode) == AndroidIntentDispatchMode.QUERY_HANDLERS) {
            if (cleanUri.isNotEmpty()) {
                val schemeError = validateAllowedOutboundUriScheme(cleanUri)
                if (schemeError != null) return schemeError
            }
            return null
        }

        if (cleanAction in BLOCKED_OUTBOUND_ACTIONS || cleanAction !in ALLOWED_DISPATCH_INTENT_ACTIONS) {
            return "Outbound Android intent action '$cleanAction' is not in the security allowlist"
        }
        if (cleanComp.isNotEmpty()) {
            return "Explicit component targeting ('$cleanComp') is blocked for outbound intents"
        }
        if (cleanUri.isNotEmpty()) {
            val schemeError = validateAllowedOutboundUriScheme(cleanUri)
            if (schemeError != null) return schemeError
        }
        return null
    }

    /** Validates that [uriStr] uses one of the allowlisted external URI schemes (`https`, `http`, `mailto`, `tel`, `sms`, `smsto`, `geo`). */
    fun validateAllowedOutboundUriScheme(uriStr: String): String? {
        val parsed = try {
            Uri.parse(uriStr.trim())
        } catch (err: Exception) {
            return "Malformed URI '$uriStr': ${err.message}"
        }
        val scheme = parsed.scheme?.trim()?.lowercase(Locale.US).orEmpty()
        if (scheme.isEmpty() || scheme !in ALLOWED_OUTBOUND_URI_SCHEMES) {
            return "URI scheme '${scheme.ifEmpty { "<none>" }}' is blocked; allowed schemes are ${ALLOWED_OUTBOUND_URI_SCHEMES.joinToString(", ")}"
        }
        return null
    }

    private fun isPathAtOrInside(candidatePath: String, rootPath: String): Boolean {
        val trimmedRoot = rootPath.trimEnd(File.separatorChar)
        if (trimmedRoot.isEmpty()) return false
        return BridgeWireProtocol.isPathAtOrInsideNormalizedRoot(candidatePath, trimmedRoot)
    }

    private fun isStrictChildOf(candidatePath: String, dirFile: File): Boolean {
        val dirCanonical = try {
            dirFile.canonicalPath
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Unable to canonicalize share directory '${dirFile.path}': ${err.message}")
            return false
        }.trimEnd(File.separatorChar)
        if (dirCanonical.isEmpty()) return false
        return BridgeWireProtocol.isStrictChildOfNormalizedRoot(candidatePath, dirCanonical)
    }

    private fun addRawAndCanonicalPath(target: MutableSet<String>, dir: File?) {
        if (dir == null) return
        val raw = dir.path
        if (raw.isNotBlank()) target.add(raw)
        try {
            val canonical = dir.canonicalPath
            if (canonical.isNotBlank()) target.add(canonical)
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Canonical path lookup skipped for '$raw': ${err.message}")
        }
    }

    private fun collectAppPrivateRoots(ctx: Context): Set<String> {
        val roots = linkedSetOf(
            "$ANDROID_DATA_DATA_PREFIX/${ctx.packageName}",
            ANDROID_DATA_USER_PREFIX,
            ANDROID_DATA_USER_DE_PREFIX
        )
        addRawAndCanonicalPath(roots, ctx.dataDir)
        ctx.applicationInfo?.dataDir?.takeIf { it.isNotBlank() }?.let {
            addRawAndCanonicalPath(roots, File(it))
        }
        try {
            addRawAndCanonicalPath(roots, ctx.createDeviceProtectedStorageContext().dataDir)
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Device-protected dataDir lookup skipped: ${err.message}")
        }
        addRawAndCanonicalPath(roots, ctx.filesDir)
        addRawAndCanonicalPath(roots, ctx.cacheDir)
        return roots
    }

    /** Builds a `FileProvider`-backed `ACTION_SEND` chooser intent for sharing a local file path safely on Android N+. */
    fun buildShareFileChooserIntent(
        ctx: Context,
        rawPath: String,
        subject: String?,
        body: String?
    ): Pair<Intent?, String?> {
        val trimmed = rawPath.trim()
        val normalizedPath = if (trimmed.startsWith(BridgeWireProtocol.FILE_URI_PREFIX, ignoreCase = true)) {
            Uri.parse(trimmed).path.orEmpty()
        } else {
            trimmed
        }
        if (normalizedPath.isEmpty()) {
            return null to "ShareFile target path must not be empty"
        }
        val sourceFile = try {
            File(normalizedPath).canonicalFile
        } catch (err: Exception) {
            return null to "Unable to resolve ShareFile path '$normalizedPath': ${err.message}"
        }
        val canonicalPath = sourceFile.path
        if (SENSITIVE_PATH_PREFIXES.any { isPathAtOrInside(canonicalPath, it) }) {
            return null to "Sharing system pseudo-filesystem path '$canonicalPath' is blocked"
        }
        val outboundCacheDir = File(ctx.cacheDir, OUTBOUND_SHARE_CACHE_SUBDIR)
        val workspaceFilesDir = File(ctx.filesDir, OUTBOUND_WORKSPACE_FILES_SUBDIR)
        val dataDirs = linkedSetOf<File>().apply {
            ctx.dataDir?.let { add(it) }
            ctx.applicationInfo?.dataDir?.takeIf { it.isNotBlank() }?.let { add(File(it)) }
            add(File("$ANDROID_DATA_DATA_PREFIX/${ctx.packageName}"))
            try {
                ctx.createDeviceProtectedStorageContext().dataDir?.let { add(it) }
            } catch (err: Exception) {
                Log.d(LOG_TAG, "Device-protected dataDir check skipped: ${err.message}")
            }
        }
        for (baseDir in dataDirs) {
            for (blockedName in BLOCKED_APP_PRIVATE_DIR_NAMES) {
                val blockedDir = File(baseDir, blockedName)
                if (isPathAtOrInside(canonicalPath, blockedDir.path) ||
                    isStrictChildOf(canonicalPath, blockedDir)
                ) {
                    return null to "Sharing app-private internal directory '$blockedName' is blocked"
                }
            }
        }
        val isInAllowedOutboundDir = isStrictChildOf(canonicalPath, outboundCacheDir) ||
            isStrictChildOf(canonicalPath, workspaceFilesDir)
        val privateRoots = collectAppPrivateRoots(ctx)
        if (privateRoots.any { isPathAtOrInside(canonicalPath, it) } && !isInAllowedOutboundDir) {
            return null to "Sharing app-private internal path '$canonicalPath' is blocked"
        }
        if (!sourceFile.exists() || !sourceFile.isFile || !sourceFile.canRead()) {
            return null to "ShareFile path does not exist or is unreadable: $canonicalPath"
        }
        if (sourceFile.length() > MAX_OUTBOUND_SHARE_BYTES) {
            return null to "ShareFile exceeds maximum allowed size (${MAX_OUTBOUND_SHARE_BYTES} bytes)"
        }
        val shareableFile = if (isInAllowedOutboundDir) {
            sourceFile
        } else {
            if (!outboundCacheDir.exists() && !outboundCacheDir.mkdirs()) {
                return null to "Failed creating outbound share directory: ${outboundCacheDir.absolutePath}"
            }
            val safeName = sourceFile.name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "shared_file" }
            val staged = File(outboundCacheDir, "${System.currentTimeMillis()}_$safeName")
            try {
                sourceFile.copyTo(staged, overwrite = true)
            } catch (err: Exception) {
                return null to "Failed staging file for FileProvider sharing: ${err.message}"
            }
            staged
        }

        val contentUri = try {
            FileProvider.getUriForFile(
                ctx,
                "${ctx.packageName}$FILE_PROVIDER_AUTHORITY_SUFFIX",
                shareableFile
            )
        } catch (err: Exception) {
            return null to "FileProvider URI resolution failed: ${err.message}"
        }
        val ext = shareableFile.extension.lowercase(Locale.US)
        val mimeType = MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext) ?: "*/*"
        val sendIntent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, contentUri)
            if (!subject.isNullOrBlank()) {
                putExtra(Intent.EXTRA_SUBJECT, subject)
            }
            if (!body.isNullOrBlank()) {
                putExtra(Intent.EXTRA_TEXT, body)
            }
            clipData = ClipData.newRawUri(shareableFile.name, contentUri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(sendIntent, subject?.ifBlank { null } ?: "Share file").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return chooser to null
    }

    fun queryCalendar(
        ctx: Context,
        startIso: String,
        endIso: String,
        query: String?
    ): List<Map<String, Any>> {
        return when (val res = ContactsCalendarBridgeHelper.queryCalendar(ctx, startIso, endIso, query)) {
            is ProviderBridgeResult.Success -> res.value
            is ProviderBridgeResult.Failure -> {
                Log.w(LOG_TAG, "queryCalendar failed (${res.code}): ${res.message}")
                emptyList()
            }
        }
    }

    fun createCalendarEvent(
        ctx: Context,
        title: String,
        startIso: String,
        endIso: String,
        location: String,
        attendees: List<String>,
        notes: String? = null,
        reminderMinutes: Int? = null
    ): Map<String, Any> {
        return when (
            val res = ContactsCalendarBridgeHelper.createCalendarEvent(
                ctx = ctx,
                title = title,
                startIso = startIso,
                endIso = endIso,
                location = location,
                notes = notes,
                attendees = attendees,
                reminderMinutes = reminderMinutes
            )
        ) {
            is ProviderBridgeResult.Success -> res.value
            is ProviderBridgeResult.Failure -> throw IllegalStateException("${res.code}: ${res.message}")
        }
    }

    fun searchContacts(
        ctx: Context,
        query: String
    ): List<Map<String, Any>> {
        return when (val res = ContactsCalendarBridgeHelper.searchContacts(ctx, query)) {
            is ProviderBridgeResult.Success -> res.value
            is ProviderBridgeResult.Failure -> {
                Log.w(LOG_TAG, "searchContacts failed (${res.code}): ${res.message}")
                emptyList()
            }
        }
    }

    fun detectMotionState(ctx: Context, speedMps: Float): String {
        val sensorManager = ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val hasMotionSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR) != null ||
            sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null
        val finiteSpeed = speedMps.isFinite() && speedMps >= 0f
        return when {
            finiteSpeed && speedMps > DRIVING_SPEED_MPS -> "driving"
            finiteSpeed && speedMps > RUNNING_SPEED_MPS -> "running"
            finiteSpeed && speedMps > WALKING_SPEED_MPS -> "walking"
            hasMotionSensor -> "stationary"
            else -> "unknown"
        }
    }

    /**
     * Resolves a ranked device location fix off the main thread:
     * 1. Checks `ACCESS_FINE_LOCATION` / `ACCESS_COARSE_LOCATION`.
     * 2. Ranks `getLastKnownLocation` across enabled providers by freshness + accuracy.
     * 3. Falls back to `LocationManager.getCurrentLocation` (API 30+) with bounded timeout if missing or stale.
     * 4. Optionally reverse-geocodes via Android `Geocoder` and inspects audio output headphones state.
     */
    fun resolveDeviceLocationAsync(
        ctx: Context,
        coarse: Boolean,
        includeReverseGeocode: Boolean,
        onComplete: (ProviderBridgeResult<Map<String, Any>>) -> Unit
    ) {
        val appCtx = ctx.applicationContext ?: ctx
        val hasFine = appCtx.checkSelfPermission(android.Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED
        val hasCoarse = appCtx.checkSelfPermission(android.Manifest.permission.ACCESS_COARSE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED
        if (!hasFine && !hasCoarse) {
            onComplete(
                ProviderBridgeResult.Failure(
                    ContactsCalendarBridgeHelper.ERROR_PERMISSION_DENIED,
                    "ACCESS_FINE_LOCATION or ACCESS_COARSE_LOCATION permission is required"
                )
            )
            return
        }
        val mainHandler = Handler(Looper.getMainLooper())
        locationExecutor.execute {
            val outcome = resolveDeviceLocationBlocking(appCtx, coarse || !hasFine, includeReverseGeocode)
            mainHandler.post { onComplete(outcome) }
        }
    }

    private fun isBetterLocationCandidate(candidate: Location, currentBest: Location?, nowMs: Long): Boolean {
        if (currentBest == null) return true
        val candAge = (nowMs - candidate.time).coerceAtLeast(0L)
        val bestAge = (nowMs - currentBest.time).coerceAtLeast(0L)
        val candFresh = candAge <= LOCATION_FRESHNESS_MAX_AGE_MS
        val bestFresh = bestAge <= LOCATION_FRESHNESS_MAX_AGE_MS
        if (candFresh && !bestFresh) return true
        if (!candFresh && bestFresh) return false
        if (candFresh) {
            return candidate.accuracy < currentBest.accuracy ||
                (candidate.accuracy == currentBest.accuracy && candidate.time > currentBest.time)
        }
        return candidate.time > currentBest.time
    }

    private fun resolveDeviceLocationBlocking(
        ctx: Context,
        coarse: Boolean,
        includeReverseGeocode: Boolean
    ): ProviderBridgeResult<Map<String, Any>> {
        val locManager = ctx.getSystemService(Context.LOCATION_SERVICE) as? LocationManager
            ?: return ProviderBridgeResult.Failure("LOCATION_UNAVAILABLE", "LocationManager unavailable")
        val nowMs = System.currentTimeMillis()
        var bestLoc: Location? = null
        val enabledProviders = try {
            locManager.getProviders(true)
        } catch (err: SecurityException) {
            return ProviderBridgeResult.Failure(
                ContactsCalendarBridgeHelper.ERROR_PERMISSION_DENIED,
                "Location permission denied: ${err.message}"
            )
        }
        for (provider in enabledProviders) {
            val loc = try {
                locManager.getLastKnownLocation(provider)
            } catch (err: SecurityException) {
                Log.w(LOG_TAG, "Skipping location provider '$provider' due to permission: ${err.message}")
                null
            } ?: continue
            if (isBetterLocationCandidate(loc, bestLoc, nowMs)) {
                bestLoc = loc
            }
        }

        val isStale = bestLoc == null || (nowMs - bestLoc.time) > LOCATION_FRESHNESS_MAX_AGE_MS
        if (isStale && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val preferredProvider = pickCurrentLocationProvider(enabledProviders, coarse)
            if (preferredProvider != null) {
                val freshLoc = fetchCurrentLocationApi30(locManager, preferredProvider)
                if (freshLoc != null && isBetterLocationCandidate(freshLoc, bestLoc, System.currentTimeMillis())) {
                    bestLoc = freshLoc
                }
            }
        }

        val resolvedLoc = bestLoc ?: return ProviderBridgeResult.Failure(
            "LOCATION_UNAVAILABLE",
            "No location fix available from OS LocationManager"
        )
        val address = if (includeReverseGeocode) {
            reverseGeocodeLocation(ctx, resolvedLoc.latitude, resolvedLoc.longitude)
        } else {
            null
        }
        val locality = address?.locality ?: address?.subAdminArea ?: ""
        val country = address?.countryName ?: address?.countryCode ?: ""
        val streetAddress = address?.getAddressLine(0) ?: ""
        val motionState = detectMotionState(ctx, resolvedLoc.speed)
        val headphonesConnected = ClusterPowerNetworkHelper.isHeadphonesConnected(ctx)
        val latitude = resolvedLoc.latitude
        val longitude = resolvedLoc.longitude
        val accuracy = resolvedLoc.accuracy.toDouble()
        val payload = mutableMapOf<String, Any>(
            "latitude" to latitude,
            "latitude_deg" to latitude,
            "longitude" to longitude,
            "longitude_deg" to longitude,
            "accuracy_meters" to accuracy,
            "accuracy_m" to accuracy,
            "altitude_m" to resolvedLoc.altitude,
            "locality" to locality,
            "city" to locality,
            "country" to country,
            "timezone" to java.util.TimeZone.getDefault().id,
            "motion_state" to motionState,
            "headphones_connected" to headphonesConnected
        )
        if (streetAddress.isNotEmpty()) {
            payload["street_address"] = streetAddress
        }
        return ProviderBridgeResult.Success(payload)
    }

    private fun pickCurrentLocationProvider(enabledProviders: List<String>, coarse: Boolean): String? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            LocationManager.FUSED_PROVIDER in enabledProviders
        ) {
            return LocationManager.FUSED_PROVIDER
        }
        if (coarse && LocationManager.NETWORK_PROVIDER in enabledProviders) {
            return LocationManager.NETWORK_PROVIDER
        }
        if (LocationManager.GPS_PROVIDER in enabledProviders) {
            return LocationManager.GPS_PROVIDER
        }
        if (LocationManager.NETWORK_PROVIDER in enabledProviders) {
            return LocationManager.NETWORK_PROVIDER
        }
        return enabledProviders.firstOrNull()
    }

    private fun fetchCurrentLocationApi30(locManager: LocationManager, provider: String): Location? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        val latch = java.util.concurrent.CountDownLatch(1)
        val holder = java.util.concurrent.atomic.AtomicReference<Location?>(null)
        val signal = CancellationSignal()
        return try {
            locManager.getCurrentLocation(
                provider,
                signal,
                java.util.concurrent.Executor { runnable -> runnable.run() }
            ) { loc ->
                holder.set(loc)
                latch.countDown()
            }
            if (!latch.await(LOCATION_CURRENT_FIX_TIMEOUT_MS, java.util.concurrent.TimeUnit.MILLISECONDS)) {
                signal.cancel()
            }
            holder.get()
        } catch (err: Exception) {
            signal.cancel()
            Log.w(LOG_TAG, "LocationManager.getCurrentLocation($provider) failed: ${err.message}")
            null
        }
    }

    private fun reverseGeocodeLocation(ctx: Context, latitude: Double, longitude: Double): Address? {
        if (!Geocoder.isPresent()) return null
        return try {
            val geocoder = Geocoder(ctx, Locale.getDefault())
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val latch = java.util.concurrent.CountDownLatch(1)
                val holder = java.util.concurrent.atomic.AtomicReference<Address?>(null)
                geocoder.getFromLocation(
                    latitude,
                    longitude,
                    1,
                    object : Geocoder.GeocodeListener {
                        override fun onGeocode(addresses: MutableList<Address>) {
                            holder.set(addresses.firstOrNull())
                            latch.countDown()
                        }

                        override fun onError(errorMessage: String?) {
                            Log.d(LOG_TAG, "Reverse geocoding error: $errorMessage")
                            latch.countDown()
                        }
                    }
                )
                latch.await(GEOCODER_TIMEOUT_MS, java.util.concurrent.TimeUnit.MILLISECONDS)
                holder.get()
            } else {
                geocoder.getFromLocation(latitude, longitude, 1)?.firstOrNull()
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Reverse geocoding skipped: ${err.message}")
            null
        }
    }

    fun queryTermuxBridgeStatus(ctx: Context): Map<String, Any> {
        val packageInstalled = try {
            ctx.packageManager.getPackageInfo(TERMUX_PACKAGE_NAME, 0)
            true
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Termux package not detected: ${err.message}")
            false
        }
        val permissionGranted = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            ctx.checkSelfPermission(TERMUX_RUN_COMMAND_PERMISSION) == PackageManager.PERMISSION_GRANTED
        } else {
            true
        }
        val prefixAccessible = File(TERMUX_BIN_DIR).isDirectory || File(TERMUX_APT_PATH).exists()
        return mapOf(
            "installed" to packageInstalled,
            "run_command_permission_granted" to permissionGranted,
            "prefix_dir" to TERMUX_PREFIX_DIR,
            "bin_dir" to TERMUX_BIN_DIR,
            "home_dir" to TERMUX_HOME_DIR,
            "apt_path" to TERMUX_APT_PATH,
            "pkg_path" to TERMUX_PKG_PATH,
            "bash_path" to TERMUX_BASH_PATH,
            "prefix_accessible" to prefixAccessible,
            "service_component" to "$TERMUX_PACKAGE_NAME/$TERMUX_RUN_COMMAND_SERVICE"
        )
    }

    private fun buildEnvExportPrefix(env: Map<String, String>): String {
        if (env.isEmpty()) return ""
        val sb = StringBuilder()
        for ((key, value) in env) {
            val cleanKey = key.trim()
            if (!POSIX_ENV_KEY_REGEX.matches(cleanKey)) continue
            val escapedVal = value.replace("'", "'\\''")
            sb.append("export ").append(cleanKey).append("='").append(escapedVal).append("'; ")
        }
        return sb.toString()
    }

    private fun toJsonValue(raw: Any?): Any {
        return when (raw) {
            null -> JSONObject.NULL
            is List<*> -> JSONArray().apply {
                for (item in raw) put(toJsonValue(item))
            }
            is Array<*> -> JSONArray().apply {
                for (item in raw) put(toJsonValue(item))
            }
            is Map<*, *> -> JSONObject().apply {
                for ((k, v) in raw) {
                    if (k != null) put(k.toString(), toJsonValue(v))
                }
            }
            else -> raw
        }
    }

    private fun toJsonObject(map: Map<String, Any>): JSONObject {
        val json = JSONObject()
        for ((k, v) in map) {
            json.put(k, toJsonValue(v))
        }
        return json
    }

    /** Dispatches an outbound external app URI or `ShareFile` FileProvider chooser intent safely. */
    fun executeAppOpenIntent(
        ctx: Context,
        uriStr: String?,
        kindArg: String?,
        recipient: String?,
        subject: String?,
        body: String?
    ): ProviderBridgeResult<Boolean> {
        val cleanUri = uriStr?.trim().orEmpty()
        if (cleanUri.isEmpty()) {
            return ProviderBridgeResult.Failure(BridgeWireProtocol.ERR_INVALID_ARGS, "uri is required for app_open_intent")
        }
        val kind = (kindArg ?: recipient)?.trim()?.lowercase(Locale.US)
        if (AppOpenIntentKind.fromWire(kind) == AppOpenIntentKind.SHARE_FILE) {
            val (shareIntent, errMsg) = buildShareFileChooserIntent(ctx, cleanUri, subject, body)
            if (shareIntent == null) {
                return ProviderBridgeResult.Failure(BridgeWireProtocol.ERR_INTENT_BLOCKED, errMsg ?: "Unable to share file")
            }
            return try {
                ctx.startActivity(shareIntent)
                ProviderBridgeResult.Success(true)
            } catch (err: Exception) {
                Log.w(LOG_TAG, "executeAppOpenIntent ShareFile failed for '$cleanUri': ${err.message}")
                ProviderBridgeResult.Failure(BridgeWireProtocol.ERR_INTENT_FAILED, err.message ?: "Failed to launch ShareFile chooser")
            }
        }
        val schemeError = validateAllowedOutboundUriScheme(cleanUri)
        if (schemeError != null) {
            return ProviderBridgeResult.Failure(BridgeWireProtocol.ERR_INTENT_BLOCKED, schemeError)
        }
        val parsedUri = Uri.parse(cleanUri)
        val scheme = parsedUri.scheme?.lowercase(Locale.US).orEmpty()
        val intent = when (AppOpenUriScheme.fromWire(scheme)) {
            AppOpenUriScheme.MAILTO -> Intent(Intent.ACTION_SENDTO, parsedUri).apply {
                if (!subject.isNullOrBlank()) putExtra(Intent.EXTRA_SUBJECT, subject)
                if (!body.isNullOrBlank()) putExtra(Intent.EXTRA_TEXT, body)
            }
            AppOpenUriScheme.SMS -> Intent(Intent.ACTION_SENDTO, parsedUri).apply {
                if (!body.isNullOrBlank()) {
                    putExtra(BridgeWireProtocol.EXTRA_SMS_BODY, body)
                    putExtra(Intent.EXTRA_TEXT, body)
                }
                if (!subject.isNullOrBlank()) putExtra(Intent.EXTRA_SUBJECT, subject)
            }
            AppOpenUriScheme.TEL -> Intent(Intent.ACTION_DIAL, parsedUri)
            null -> Intent(Intent.ACTION_VIEW, parsedUri)
        }.apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            ctx.startActivity(intent)
            ProviderBridgeResult.Success(true)
        } catch (err: Exception) {
            Log.w(LOG_TAG, "executeAppOpenIntent failed for '$cleanUri': ${err.message}")
            ProviderBridgeResult.Success(false)
        }
    }

    /** Executes text-document extraction or ML Kit OCR off the main thread. */
    fun extractMediaOcrAsync(
        pathOrUri: String,
        onComplete: (ProviderBridgeResult<Map<String, Any>>) -> Unit
    ) {
        if (pathOrUri.isEmpty()) {
            onComplete(ProviderBridgeResult.Failure("OCR_UNAVAILABLE", "path_or_uri is required for media_ocr"))
            return
        }
        val f = File(pathOrUri)
        if (!f.exists() || !f.isFile) {
            onComplete(ProviderBridgeResult.Failure("OCR_UNAVAILABLE", "File not found for media_ocr: $pathOrUri"))
            return
        }
        val ext = f.extension.lowercase(Locale.US)
        val textExtensions = setOf("txt", "md", "json", "csv", "log", "xml", "yaml", "yml")
        if (ext in textExtensions && f.length() < 1_048_576L) {
            val outcome = try {
                val extracted = f.readText(Charsets.UTF_8).trim()
                ProviderBridgeResult.Success(
                    mapOf(
                        "text" to extracted,
                        "engine_name" to "utf8_text_document",
                        "latency_ms" to 1,
                        "blocks" to emptyList<Map<String, Any>>()
                    )
                )
            } catch (err: Exception) {
                ProviderBridgeResult.Failure("OCR_FAILED", "Failed reading text document: ${err.message}")
            }
            onComplete(outcome)
            return
        }
        val textRecognitionClass = try {
            Class.forName("com.google.mlkit.vision.text.TextRecognition")
        } catch (err: ClassNotFoundException) {
            onComplete(
                ProviderBridgeResult.Failure(
                    "OCR_UNAVAILABLE",
                    "MLKit TextRecognizer is not bundled on this Android device for image OCR (${err.message})"
                )
            )
            return
        }
        val bitmap = BitmapFactory.decodeFile(f.absolutePath)
        if (bitmap == null) {
            onComplete(
                ProviderBridgeResult.Failure(
                    "OCR_UNAVAILABLE",
                    "Unable to decode image bitmap for media_ocr: $pathOrUri"
                )
            )
            return
        }
        val startTime = System.currentTimeMillis()
        val mainHandler = Handler(Looper.getMainLooper())
        Thread {
            var recognizerObj: Any? = null
            val outcome: ProviderBridgeResult<Map<String, Any>> = try {
                val inputImageClass = Class.forName("com.google.mlkit.vision.common.InputImage")
                val inputImage = inputImageClass
                    .getMethod("fromBitmap", Bitmap::class.java, Int::class.javaPrimitiveType)
                    .invoke(null, bitmap, 0)
                val optionsClass = Class.forName("com.google.mlkit.vision.text.latin.TextRecognizerOptions")
                val defaultOptions = optionsClass.getField("DEFAULT_OPTIONS").get(null)
                val optionsInterface = Class.forName("com.google.mlkit.vision.text.TextRecognizerOptionsInterface")
                val recognizer = textRecognitionClass.getMethod("getClient", optionsInterface)
                    .invoke(null, defaultOptions)
                    ?: throw IllegalStateException("TextRecognition.getClient(DEFAULT_OPTIONS) returned null")
                recognizerObj = recognizer
                val taskObj = recognizer.javaClass.getMethod("process", inputImageClass).invoke(recognizer, inputImage)
                val tasksClass = Class.forName("com.google.android.gms.tasks.Tasks")
                val taskInterface = Class.forName("com.google.android.gms.tasks.Task")
                val visionText = tasksClass.getMethod("await", taskInterface).invoke(null, taskObj)
                val extractedText = (visionText?.javaClass?.getMethod("getText")?.invoke(visionText) as? String)
                    ?.trim() ?: ""
                val rawBlocks = (visionText?.javaClass?.getMethod("getTextBlocks")?.invoke(visionText) as? List<*>)
                    ?: emptyList<Any>()
                val blocks = ArrayList<Map<String, Any>>(rawBlocks.size)
                for (blk in rawBlocks) {
                    if (blk == null) continue
                    val blkText = (blk.javaClass.getMethod("getText").invoke(blk) as? String) ?: ""
                    val rect = blk.javaClass.getMethod("getBoundingBox").invoke(blk) as? Rect
                    blocks.add(
                        mapOf(
                            "text" to blkText,
                            "confidence" to 1.0,
                            "bounding_box" to mapOf(
                                "x" to (rect?.left?.toDouble() ?: 0.0),
                                "y" to (rect?.top?.toDouble() ?: 0.0),
                                "width" to (rect?.width()?.toDouble() ?: 0.0),
                                "height" to (rect?.height()?.toDouble() ?: 0.0)
                            )
                        )
                    )
                }
                val elapsedMs = (System.currentTimeMillis() - startTime).coerceAtLeast(1L).toInt()
                ProviderBridgeResult.Success(
                    mapOf(
                        "text" to extractedText,
                        "engine_name" to "mlkit_text_recognition",
                        "latency_ms" to elapsedMs,
                        "blocks" to blocks
                    )
                )
            } catch (err: Exception) {
                ProviderBridgeResult.Failure("OCR_FAILED", "MLKit TextRecognizer execution failed: ${err.message}")
            } finally {
                try {
                    recognizerObj?.javaClass?.getMethod("close")?.invoke(recognizerObj)
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "MLKit recognizer close cleanup skipped: ${err.message}")
                }
                bitmap.recycle()
            }
            mainHandler.post { onComplete(outcome) }
        }.start()
    }

    private fun buildTermuxResultMap(
        dispatched: Boolean,
        effectiveCommand: String,
        workdir: String,
        background: Boolean,
        stdout: String = "",
        stderr: String = "",
        exitCode: Int,
        errCode: Int,
        error: String = ""
    ): Map<String, Any> = mapOf(
        "dispatched" to dispatched,
        "action" to TERMUX_RUN_COMMAND_ACTION,
        "service_component" to "$TERMUX_PACKAGE_NAME/$TERMUX_RUN_COMMAND_SERVICE",
        "command_path" to TERMUX_BASH_PATH,
        "arguments" to listOf("-lc", effectiveCommand),
        "workdir" to workdir,
        "background" to background,
        "runner" to (if (background) RUNNER_APP_SHELL else RUNNER_TERMINAL_SESSION),
        "stdout" to stdout,
        "stderr" to stderr,
        "exit_code" to exitCode,
        "err_code" to errCode,
        "error" to error
    )

    fun executeTermuxRunCommandAsync(
        ctx: Context,
        command: String,
        workdir: String?,
        background: Boolean,
        env: Map<String, String> = emptyMap(),
        onResult: (Map<String, Any>) -> Unit
    ) {
        val resolvedWorkdir = resolveTermuxWorkdir(workdir)
        val runner = if (background) RUNNER_APP_SHELL else RUNNER_TERMINAL_SESSION
        val effectiveCommand = "${buildEnvExportPrefix(env)}$command"
        val packageInstalled = try {
            ctx.packageManager.getPackageInfo(TERMUX_PACKAGE_NAME, 0)
            true
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Termux package unavailable for RUN_COMMAND: ${err.message}")
            false
        }
        if (!packageInstalled) {
            val msg = "Termux package ($TERMUX_PACKAGE_NAME) is not installed on this device."
            onResult(buildTermuxResultMap(false, effectiveCommand, resolvedWorkdir, background, stderr = msg, exitCode = 127, errCode = 1, error = msg))
            return
        }
        val hasRunCommandPerm =
            ctx.checkSelfPermission(TERMUX_RUN_COMMAND_PERMISSION) == PackageManager.PERMISSION_GRANTED
        if (!hasRunCommandPerm) {
            val permError =
                "Permission $TERMUX_RUN_COMMAND_PERMISSION is not granted. Grant Termux RUN_COMMAND in Android App Settings and set allow-external-apps=true in ~/.termux/termux.properties."
            onResult(buildTermuxResultMap(false, effectiveCommand, resolvedWorkdir, background, stderr = permError, exitCode = 126, errCode = 1, error = permError))
            return
        }

        val reqId = termuxRequestSeq.incrementAndGet()
        val nonce = generateCorrelationNonce()
        val resultAction = "$TERMUX_RESULT_ACTION_PREFIX${reqId}_$nonce"
        val completed = AtomicBoolean(false)
        val callbackHandler = termuxCallbackHandler

        val callbackIntent = Intent(resultAction).apply { setPackage(ctx.packageName) }
        val pendingFlags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val pendingIntent = PendingIntent.getBroadcast(ctx, reqId, callbackIntent, pendingFlags)

        var receiverRef: BroadcastReceiver? = null
        var timeoutRunnable: Runnable? = null

        fun finish(resultMap: Map<String, Any>) {
            if (completed.compareAndSet(false, true)) {
                timeoutRunnable?.let { callbackHandler.removeCallbacks(it) }
                receiverRef?.let { r ->
                    try {
                        ctx.unregisterReceiver(r)
                    } catch (err: Exception) {
                        Log.d(LOG_TAG, "Termux callback receiver already unregistered: ${err.message}")
                    }
                }
                onResult(resultMap)
            }
        }

        val receiver = object : BroadcastReceiver() {
            override fun onReceive(c: Context?, intent: Intent?) {
                if (intent?.action != resultAction) return
                val resultBundle: Bundle? = intent.getBundleExtra(EXTRA_RESULT_BUNDLE)
                val stdout = resultBundle?.getString(RESULT_KEY_STDOUT)
                    ?: intent.getStringExtra(RESULT_KEY_STDOUT) ?: ""
                val rawStderr = resultBundle?.getString(RESULT_KEY_STDERR)
                    ?: intent.getStringExtra(RESULT_KEY_STDERR) ?: ""
                val errCode = if (resultBundle != null && resultBundle.containsKey(RESULT_KEY_ERR)) {
                    resultBundle.getInt(RESULT_KEY_ERR, 0)
                } else {
                    0
                }
                val errMsg = resultBundle?.getString(RESULT_KEY_ERRMSG) ?: ""
                val exitCode = when {
                    resultBundle != null && resultBundle.containsKey(RESULT_KEY_EXIT_CODE) ->
                        resultBundle.getInt(RESULT_KEY_EXIT_CODE, 0)
                    intent.hasExtra(RESULT_KEY_EXIT_CODE) ->
                        intent.getIntExtra(RESULT_KEY_EXIT_CODE, 0)
                    errCode != 0 -> if (errCode > 0) errCode else 1
                    else -> 0
                }
                val stderr = if (rawStderr.isEmpty() && errMsg.isNotEmpty()) errMsg else rawStderr
                finish(buildTermuxResultMap(true, effectiveCommand, resolvedWorkdir, background, stdout, stderr, exitCode, errCode, errMsg))
            }
        }
        receiverRef = receiver

        val intentFilter = IntentFilter(resultAction)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ctx.registerReceiver(receiver, intentFilter, null, callbackHandler, Context.RECEIVER_EXPORTED)
        } else {
            ctx.registerReceiver(receiver, intentFilter, null, callbackHandler)
        }

        val runnable = Runnable {
            val timeoutMsg = "Termux command timed out after ${DEFAULT_COMMAND_TIMEOUT_MS / 1000}s"
            finish(buildTermuxResultMap(true, effectiveCommand, resolvedWorkdir, background, stderr = timeoutMsg, exitCode = 124, errCode = 1, error = timeoutMsg))
        }
        timeoutRunnable = runnable
        callbackHandler.postDelayed(runnable, DEFAULT_COMMAND_TIMEOUT_MS)

        val runIntent = Intent(TERMUX_RUN_COMMAND_ACTION).apply {
            component = ComponentName(TERMUX_PACKAGE_NAME, TERMUX_RUN_COMMAND_SERVICE)
            putExtra(EXTRA_COMMAND_PATH, TERMUX_BASH_PATH)
            putExtra(EXTRA_ARGUMENTS, arrayOf("-lc", effectiveCommand))
            putExtra(EXTRA_WORKDIR, resolvedWorkdir)
            putExtra(EXTRA_BACKGROUND, background)
            putExtra(EXTRA_RUNNER, runner)
            putExtra(EXTRA_SESSION_ACTION, SESSION_ACTION_SWITCH_TO_NEW)
            putExtra(EXTRA_PENDING_INTENT, pendingIntent)
        }

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                ctx.startForegroundService(runIntent)
            } else {
                ctx.startService(runIntent)
            }
        } catch (err: Exception) {
            val baseDetail = err.message ?: "failed to start Termux RunCommandService"
            val errorDetail =
                "$baseDetail (verify allow-external-apps=true in ~/.termux/termux.properties and Android background service restrictions)"
            finish(buildTermuxResultMap(false, effectiveCommand, resolvedWorkdir, background, stderr = errorDetail, exitCode = 126, errCode = 1, error = errorDetail))
        }
    }

    /**
     * Synchronously dispatches a command to Android Termux `RunCommandService` IPC
     * and blocks the caller thread using a [java.util.concurrent.CountDownLatch] until
     * the one-shot [BroadcastReceiver] captures the exit code, stdout, and stderr.
     */
    fun executeTermuxRunCommandSync(
        ctx: Context,
        command: String,
        workdir: String?,
        background: Boolean,
        timeoutMs: Long = DEFAULT_COMMAND_TIMEOUT_MS,
        env: Map<String, String> = emptyMap()
    ): Map<String, Any> {
        val resolvedWorkdir = resolveTermuxWorkdir(workdir)
        val latch = java.util.concurrent.CountDownLatch(1)
        val resultHolder = java.util.concurrent.atomic.AtomicReference<Map<String, Any>>()
        executeTermuxRunCommandAsync(ctx, command, resolvedWorkdir, background, env) { res ->
            resultHolder.set(res)
            latch.countDown()
        }
        try {
            latch.await(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (err: InterruptedException) {
            Thread.currentThread().interrupt()
            Log.w(LOG_TAG, "Interrupted awaiting Termux IPC result latch", err)
        }
        val timeoutMsg = "Termux command timed out waiting on IPC result latch"
        return resultHolder.get() ?: buildTermuxResultMap(
            false,
            "${buildEnvExportPrefix(env)}$command",
            resolvedWorkdir,
            background,
            stderr = timeoutMsg,
            exitCode = 124,
            errCode = 1,
            error = timeoutMsg
        )
    }

    /**
     * JSON serialization wrapper for JNI invocation from Rust `AndroidHostDeviceTermuxRunner`.
     */
    @JvmStatic
    fun executeTermuxRunCommandSyncJson(
        command: String,
        workdir: String?,
        background: Boolean
    ): String {
        val ctx = appContext ?: run {
            val msg = "HostDeviceBridgeHelper appContext is not initialized"
            return toJsonObject(
                buildTermuxResultMap(false, command, workdir ?: TERMUX_HOME_DIR, background, stderr = msg, exitCode = 127, errCode = 1, error = msg)
            ).toString()
        }
        val result = executeTermuxRunCommandSync(ctx, command, workdir, background)
        return toJsonObject(result).toString()
    }
}
