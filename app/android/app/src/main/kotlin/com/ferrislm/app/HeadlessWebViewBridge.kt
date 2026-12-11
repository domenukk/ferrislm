package com.ferrislm.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.net.InetAddresses
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import android.view.View
import android.webkit.JavascriptInterface
import android.webkit.JsPromptResult
import android.webkit.JsResult
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import com.ferrislm.app.bridge.BridgeWireProtocol
import com.ferrislm.app.bridge.HeadlessWebViewAction
import com.ferrislm.app.bridge.LoopbackHostAlias
import com.ferrislm.app.bridge.RestrictedLoopbackHostname
import com.ferrislm.app.bridge.RestrictedSpecialHostname
import com.ferrislm.app.bridge.WebViewUriScheme
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Headless, ephemeral `android.webkit.WebView` sandbox host for Rust's `webview_inspect` tool.
 *
 * Registers via JNI (`nativeRegisterWebViewBridge`) into `crates/flm-ffi/src/domain_ffi/webview_bridge.rs`.
 * Mirrors `app/ios/Runner/HeadlessWebViewBridge.swift`:
 * - Real Chromium/Blink JavaScript, DOM, CSS, layout, and PNG canvas snapshots offscreen on the main Looper.
 * - Strict `WebViewClient` SSRF and workspace-containment enforcement across both
 *   `shouldOverrideUrlLoading` and `shouldInterceptRequest`.
 * - Safe JSON argument binding (zero raw selector/value string interpolation).
 * - LRU session pool capped at [MAX_SESSIONS] plus immediate teardown on memory pressure.
 */
object HeadlessWebViewBridge {
    private const val TAG = "HeadlessWebViewBridge"
    private const val NATIVE_LIB_NAME = "flm_ffi"
    private const val MAX_SESSIONS = 4
    private const val DEFAULT_VIEWPORT_WIDTH_PX = 390
    private const val DEFAULT_VIEWPORT_HEIGHT_PX = 844
    private const val OPERATION_TIMEOUT_SECONDS = 15L
    private const val POST_LOAD_SETTLE_DELAY_MS = 25L
    private const val HTTP_FORBIDDEN_STATUS = 403
    private const val PNG_COMPRESS_QUALITY = 100
    private const val DEFAULT_HTTP_PORT = 80
    private const val DEFAULT_HTTPS_PORT = 443
    private const val CALL_ID_PREFIX = "flm_js_"
    private const val CALL_ID_NONCE_BYTES = 16
    private const val HEX_DIGITS = "0123456789abcdef"
    private const val HEX_RADIX = 16
    private const val OCTAL_RADIX = 8
    private const val DECIMAL_RADIX = 10
    private const val IPV4_BYTE_COUNT = 4
    private const val IPV6_BYTE_COUNT = 16
    private const val BYTE_MASK = 0xFF
    private const val LOW_NIBBLE_MASK = 0x0F
    private const val NIBBLE_SHIFT = 4
    private const val UNSIGNED_INT32_MAX = 0xFFFF_FFFFL
    private const val UNSIGNED_INT24_MAX = 0xFF_FFFFL
    private const val UNSIGNED_INT16_MAX = 0xFFFFL
    private const val UNSIGNED_BYTE_MAX = 0xFFL
    private const val IPV4_UNSPECIFIED_OCTET = 0
    private const val IPV4_PRIVATE_10_OCTET = 10
    private const val IPV4_CGNAT_FIRST_OCTET = 100
    private const val IPV4_CGNAT_SECOND_MIN = 64
    private const val IPV4_CGNAT_SECOND_MAX = 127
    private const val IPV4_LOOPBACK_OCTET = 127
    private const val IPV4_LINK_LOCAL_FIRST_OCTET = 169
    private const val IPV4_LINK_LOCAL_SECOND_OCTET = 254
    private const val IPV4_PRIVATE_172_FIRST_OCTET = 172
    private const val IPV4_PRIVATE_172_SECOND_MIN = 16
    private const val IPV4_PRIVATE_172_SECOND_MAX = 31
    private const val IPV4_PRIVATE_192_FIRST_OCTET = 192
    private const val IPV4_PRIVATE_192_SECOND_OCTET = 168
    private const val IPV4_MULTICAST_MIN_OCTET = 224
    private const val IPV6_ULA_MASK = 0xFE
    private const val IPV6_ULA_PREFIX = 0xFC
    private const val IPV6_LINK_LOCAL_FIRST_BYTE = 0xFE
    private const val IPV6_LINK_LOCAL_SECOND_MASK = 0xC0
    private const val IPV6_LINK_LOCAL_SECOND_PREFIX = 0x80
    private const val IPV6_SITE_LOCAL_SECOND_PREFIX = 0xC0
    private const val IPV6_MULTICAST_FIRST_BYTE = 0xFF
    private const val IPV6_6TO4_BYTE_0 = 0x20
    private const val IPV6_6TO4_BYTE_1 = 0x02
    private const val IPV6_TEREDO_BYTE_0 = 0x20
    private const val IPV6_TEREDO_BYTE_1 = 0x01
    private const val IPV6_NAT64_BYTE_0 = 0x00
    private const val IPV6_NAT64_BYTE_1 = 0x64
    private const val IPV6_NAT64_BYTE_2 = 0xFF
    private const val IPV6_NAT64_BYTE_3 = 0x9B
    private const val IPV6_NAT64_LOCAL_BYTE_5 = 0x01

    private val callIdRandom = SecureRandom()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val registrationLock = Any()
    private val isRegistered = AtomicBoolean(false)
    private val appContextRef = AtomicReference<Context?>(null)

    // Accessed strictly on the Android main Looper.
    private val sessions = LinkedHashMap<String, HeadlessAndroidWebViewSession>()

    @JvmStatic
    private external fun nativeRegisterWebViewBridge(): Boolean

    @JvmStatic
    private external fun nativeUnregisterWebViewBridge()

    fun register(context: Context) {
        appContextRef.set(context.applicationContext)
        synchronized(registrationLock) {
            if (isRegistered.get()) return
            try {
                System.loadLibrary(NATIVE_LIB_NAME)
                val ok = nativeRegisterWebViewBridge()
                if (ok) {
                    isRegistered.set(true)
                } else {
                    Log.w(TAG, "nativeRegisterWebViewBridge returned false")
                }
            } catch (err: UnsatisfiedLinkError) {
                Log.w(TAG, "lib$NATIVE_LIB_NAME not ready during WebView bridge registration: ${err.message}")
            } catch (err: Throwable) {
                Log.w(TAG, "Failed registering Android HeadlessWebViewBridge: ${err.message}")
            }
        }
    }

    fun unregister() {
        synchronized(registrationLock) {
            if (isRegistered.compareAndSet(true, false)) {
                try {
                    nativeUnregisterWebViewBridge()
                } catch (err: Throwable) {
                    Log.w(TAG, "Failed unregistering Android HeadlessWebViewBridge: ${err.message}")
                }
            }
        }
        purgeAllSessions()
    }

    fun purgeAllSessions() {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            tearDownAllOnMain()
        } else {
            mainHandler.post { tearDownAllOnMain() }
        }
    }

    private fun tearDownAllOnMain() {
        for (session in sessions.values) {
            session.dispose()
        }
        sessions.clear()
    }

    /**
     * Synchronous JNI entrypoint invoked from Rust background agent threads.
     *
     * Marshals work onto the Android main Looper and waits up to [OPERATION_TIMEOUT_SECONDS]
     * for the `android.webkit.WebView` action to settle and return its JSON response string.
     */
    @JvmStatic
    fun dispatchSyncJson(reqJson: String): String {
        val request = try {
            NativeWebViewRequestPayload.parse(reqJson)
        } catch (err: Exception) {
            return encodeError("Failed to decode native WebView request JSON: ${err.message}")
        }

        if (Looper.myLooper() == Looper.getMainLooper()) {
            return encodeError(
                "native WebView action '${request.action}' must not block Android main thread synchronously"
            )
        }

        val latch = CountDownLatch(1)
        val resultRef = AtomicReference<String?>(null)
        mainHandler.post {
            executeOnMain(request) { responseJson ->
                if (resultRef.compareAndSet(null, responseJson)) {
                    latch.countDown()
                }
            }
        }

        val completed = try {
            latch.await(OPERATION_TIMEOUT_SECONDS, TimeUnit.SECONDS)
        } catch (err: InterruptedException) {
            Thread.currentThread().interrupt()
            return encodeError("native WebView action '${request.action}' interrupted: ${err.message}")
        }
        if (!completed) {
            return encodeError(
                "native WebView action '${request.action}' timed out after ${OPERATION_TIMEOUT_SECONDS}s"
            )
        }
        return resultRef.get()
            ?: encodeError("native WebView action '${request.action}' returned no data")
    }

    private fun getOrCreateSessionOnMain(
        sessionId: String,
        createIfMissing: Boolean
    ): HeadlessAndroidWebViewSession? {
        val existing = sessions.remove(sessionId)
        if (existing != null) {
            sessions[sessionId] = existing
            return existing
        }
        if (!createIfMissing) return null
        val ctx = appContextRef.get() ?: return null
        while (sessions.size >= MAX_SESSIONS) {
            val oldestKey = sessions.keys.firstOrNull() ?: break
            sessions.remove(oldestKey)?.dispose()
        }
        val created = HeadlessAndroidWebViewSession(
            context = ctx,
            sessionId = sessionId,
            viewportWidthPx = DEFAULT_VIEWPORT_WIDTH_PX,
            viewportHeightPx = DEFAULT_VIEWPORT_HEIGHT_PX,
            mainHandler = mainHandler
        )
        sessions[sessionId] = created
        return created
    }

    private fun executeOnMain(
        request: NativeWebViewRequestPayload,
        completion: (String) -> Unit
    ) {
        val settled = AtomicBoolean(false)
        val timeoutRunnable = Runnable {
            if (settled.compareAndSet(false, true)) {
                completion(encodeError("native WebView action '${request.action}' timed out on WebView"))
            }
        }
        mainHandler.postDelayed(
            timeoutRunnable,
            TimeUnit.SECONDS.toMillis(OPERATION_TIMEOUT_SECONDS) - 500L
        )
        val finish: (String) -> Unit = { reply ->
            mainHandler.removeCallbacks(timeoutRunnable)
            if (settled.compareAndSet(false, true)) {
                completion(reply)
            }
        }

        val sid = request.sessionId
        when (HeadlessWebViewAction.fromWire(request.action)) {
            HeadlessWebViewAction.CLOSE_SESSION -> {
                sessions.remove(sid)?.dispose()
                finish(encodeSimpleOk())
            }
            HeadlessWebViewAction.LOAD_HTML -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = true)
                    ?: return finish(encodeError("failed to initialize Android WebView session"))
                session.loadHtml(
                    html = request.html ?: "",
                    urlHint = request.url,
                    workspaceRoot = request.workspaceRoot,
                    allowExternalNavigation = request.allowExternalNavigation,
                    completion = finish
                )
            }
            HeadlessWebViewAction.NAVIGATE -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = true)
                    ?: return finish(encodeError("failed to initialize Android WebView session"))
                session.navigate(request, finish)
            }
            HeadlessWebViewAction.SNAPSHOT -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.inspectSnapshot(finish)
            }
            HeadlessWebViewAction.CLICK -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.click(request.selector, request.x, request.y, finish)
            }
            HeadlessWebViewAction.INPUT -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.input(request.selector ?: "", request.value ?: "", finish)
            }
            HeadlessWebViewAction.SELECT -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.select(request.selector ?: "", request.value ?: "", finish)
            }
            HeadlessWebViewAction.SCROLL -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.scroll(request.selector, request.deltaX ?: 0.0, request.deltaY ?: 0.0, finish)
            }
            HeadlessWebViewAction.PRESS_KEY -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.pressKey(request.key ?: "", request.selector, finish)
            }
            HeadlessWebViewAction.HOVER -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.hover(request.selector ?: "", finish)
            }
            HeadlessWebViewAction.EVALUATE_JS -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = true)
                    ?: return finish(encodeError("failed to initialize Android WebView session"))
                session.evaluateJs(request.script ?: "", finish)
            }
            HeadlessWebViewAction.SCREENSHOT -> {
                val session = getOrCreateSessionOnMain(sid, createIfMissing = false)
                    ?: return finish(encodeError("no active Android WebView session '$sid'"))
                session.captureScreenshot(finish)
            }
            null -> finish(encodeError("unsupported native WebView action '${request.action}'"))
        }
    }

    internal fun encodeSimpleOk(): String =
        JSONObject().put(BridgeWireProtocol.WEBVIEW_KEY_OK, true).toString()

    internal fun encodeError(message: String): String =
        JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_OK, false)
            .put(BridgeWireProtocol.WEBVIEW_KEY_ERROR, message)
            .toString()

    internal fun isPathContained(candidateCanonical: String, rootCanonical: String): Boolean {
        val trimmedRoot = rootCanonical.trimEnd(File.separatorChar)
        return BridgeWireProtocol.isPathAtOrInsideNormalizedRoot(candidateCanonical, trimmedRoot)
    }

    internal fun generateCallId(): String {
        val bytes = ByteArray(CALL_ID_NONCE_BYTES)
        callIdRandom.nextBytes(bytes)
        val out = StringBuilder(CALL_ID_PREFIX.length + CALL_ID_NONCE_BYTES * 2)
        out.append(CALL_ID_PREFIX)
        for (b in bytes) {
            val value = b.toInt() and BYTE_MASK
            out.append(HEX_DIGITS[value ushr NIBBLE_SHIFT])
            out.append(HEX_DIGITS[value and LOW_NIBBLE_MASK])
        }
        return out.toString()
    }

    internal fun isLoopbackHost(lowerHost: String): Boolean =
        LoopbackHostAlias.fromWire(lowerHost) != null

    internal fun normalizeLoopbackHost(lowerHost: String): String =
        LoopbackHostAlias.fromWire(lowerHost)?.canonicalHost ?: lowerHost

    internal fun authorityForUri(uri: Uri): String? {
        val scheme = uri.scheme?.lowercase(Locale.US) ?: return null
        val host = uri.host?.lowercase(Locale.US) ?: return null
        if (!isLoopbackHost(host)) return null
        val port = if (uri.port >= 0) {
            uri.port
        } else if (WebViewUriScheme.fromWire(scheme) == WebViewUriScheme.HTTPS) {
            DEFAULT_HTTPS_PORT
        } else {
            DEFAULT_HTTP_PORT
        }
        return "${normalizeLoopbackHost(host)}:$port"
    }

    /**
     * Returns `true` when [rawHost] resolves lexically to a loopback, link-local, unspecified,
     * or RFC1918/ULA private network address (without performing any blocking DNS lookup).
     */
    internal fun isRestrictedNetworkHost(rawHost: String?): Boolean {
        val trimmed = rawHost?.trim()?.lowercase(Locale.US) ?: return true
        var host = if (trimmed.startsWith(BridgeWireProtocol.IPV6_BRACKET_OPEN) &&
            trimmed.endsWith(BridgeWireProtocol.IPV6_BRACKET_CLOSE) &&
            trimmed.length >= 2
        ) {
            trimmed.substring(1, trimmed.length - 1)
        } else {
            trimmed
        }
        val zoneIdx = host.indexOf('%')
        if (zoneIdx >= 0) {
            host = host.substring(0, zoneIdx)
        }
        host = host.trimEnd('.')
        if (host.isEmpty()) return true
        if (RestrictedLoopbackHostname.fromWire(host) != null ||
            RestrictedSpecialHostname.fromWire(host) != null ||
            BridgeWireProtocol.RESTRICTED_HOST_SUFFIXES.any { host.endsWith(it) }
        ) {
            return true
        }
        if (host.contains(':')) {
            val addrBytes = try {
                InetAddresses.parseNumericAddress(host).address
            } catch (err: IllegalArgumentException) {
                Log.w(TAG, "Blocked unparseable IPv6 host literal '$rawHost': ${err.message}")
                return true
            }
            return when (addrBytes.size) {
                IPV4_BYTE_COUNT -> isRestrictedIpv4Bytes(addrBytes)
                IPV6_BYTE_COUNT -> isRestrictedIpv6Bytes(addrBytes)
                else -> true
            }
        }
        val ipv4Bytes = parseIpv4LiteralBytes(host)
        if (ipv4Bytes != null) {
            return isRestrictedIpv4Bytes(ipv4Bytes)
        }
        return false
    }

    private fun parseIpv4Segment(segment: String): Long? {
        if (segment.isEmpty()) return null
        val (radix, rawDigits) = when {
            segment.startsWith(BridgeWireProtocol.HEX_LITERAL_PREFIX) -> {
                val hex = segment.substring(2)
                if (hex.isEmpty() || hex.any { it !in '0'..'9' && it !in 'a'..'f' }) return null
                HEX_RADIX to hex
            }
            segment.length > 1 && segment[0] == '0' -> {
                if (segment.any { it !in '0'..'7' }) return null
                OCTAL_RADIX to segment
            }
            else -> {
                if (segment.any { it !in '0'..'9' }) return null
                DECIMAL_RADIX to segment
            }
        }
        val normalized = rawDigits.trimStart('0').ifEmpty { "0" }
        val parsed = normalized.toLongOrNull(radix) ?: return null
        return if (parsed in 0L..UNSIGNED_INT32_MAX) parsed else null
    }

    private fun parseIpv4LiteralBytes(host: String): ByteArray? {
        val parts = host.split('.')
        if (parts.size !in 1..IPV4_BYTE_COUNT) return null
        val nums = LongArray(parts.size)
        for (i in parts.indices) {
            nums[i] = parseIpv4Segment(parts[i]) ?: return null
        }
        return when (nums.size) {
            1 -> {
                val value = nums[0]
                byteArrayOf(
                    (value shr 24).toByte(),
                    (value shr 16).toByte(),
                    (value shr 8).toByte(),
                    value.toByte()
                )
            }
            2 -> {
                if (nums[0] > UNSIGNED_BYTE_MAX || nums[1] > UNSIGNED_INT24_MAX) return null
                byteArrayOf(
                    nums[0].toByte(),
                    (nums[1] shr 16).toByte(),
                    (nums[1] shr 8).toByte(),
                    nums[1].toByte()
                )
            }
            3 -> {
                if (nums[0] > UNSIGNED_BYTE_MAX ||
                    nums[1] > UNSIGNED_BYTE_MAX ||
                    nums[2] > UNSIGNED_INT16_MAX
                ) {
                    return null
                }
                byteArrayOf(
                    nums[0].toByte(),
                    nums[1].toByte(),
                    (nums[2] shr 8).toByte(),
                    nums[2].toByte()
                )
            }
            IPV4_BYTE_COUNT -> {
                if (nums.any { it > UNSIGNED_BYTE_MAX }) return null
                byteArrayOf(
                    nums[0].toByte(),
                    nums[1].toByte(),
                    nums[2].toByte(),
                    nums[3].toByte()
                )
            }
            else -> null
        }
    }

    private fun isRestrictedIpv4Bytes(bytes: ByteArray): Boolean {
        if (bytes.size != IPV4_BYTE_COUNT) return true
        val b0 = bytes[0].toInt() and BYTE_MASK
        val b1 = bytes[1].toInt() and BYTE_MASK
        return b0 == IPV4_UNSPECIFIED_OCTET ||
            b0 == IPV4_PRIVATE_10_OCTET ||
            (b0 == IPV4_CGNAT_FIRST_OCTET && b1 in IPV4_CGNAT_SECOND_MIN..IPV4_CGNAT_SECOND_MAX) ||
            b0 == IPV4_LOOPBACK_OCTET ||
            (b0 == IPV4_LINK_LOCAL_FIRST_OCTET && b1 == IPV4_LINK_LOCAL_SECOND_OCTET) ||
            (b0 == IPV4_PRIVATE_172_FIRST_OCTET && b1 in IPV4_PRIVATE_172_SECOND_MIN..IPV4_PRIVATE_172_SECOND_MAX) ||
            (b0 == IPV4_PRIVATE_192_FIRST_OCTET && b1 == IPV4_PRIVATE_192_SECOND_OCTET) ||
            b0 >= IPV4_MULTICAST_MIN_OCTET
    }

    private fun isRestrictedIpv6Bytes(bytes: ByteArray): Boolean {
        if (bytes.size != IPV6_BYTE_COUNT) return true
        if (bytes.all { it.toInt() == 0 }) return true
        val first15Zero = (0 until IPV6_BYTE_COUNT - 1).all { bytes[it].toInt() == 0 }
        if (first15Zero && (bytes[IPV6_BYTE_COUNT - 1].toInt() and BYTE_MASK) == 1) return true
        val b0 = bytes[0].toInt() and BYTE_MASK
        val b1 = bytes[1].toInt() and BYTE_MASK
        if (b0 == IPV6_MULTICAST_FIRST_BYTE) return true
        if ((b0 and IPV6_ULA_MASK) == IPV6_ULA_PREFIX) return true
        if (b0 == IPV6_LINK_LOCAL_FIRST_BYTE &&
            (b1 and IPV6_LINK_LOCAL_SECOND_MASK) == IPV6_LINK_LOCAL_SECOND_PREFIX
        ) {
            return true
        }
        if (b0 == IPV6_LINK_LOCAL_FIRST_BYTE &&
            (b1 and IPV6_LINK_LOCAL_SECOND_MASK) == IPV6_SITE_LOCAL_SECOND_PREFIX
        ) {
            return true
        }
        if (b0 == IPV6_6TO4_BYTE_0 && b1 == IPV6_6TO4_BYTE_1) return true
        if (b0 == IPV6_TEREDO_BYTE_0 &&
            b1 == IPV6_TEREDO_BYTE_1 &&
            bytes[2].toInt() == 0 &&
            bytes[3].toInt() == 0
        ) {
            return true
        }
        val isNat64Prefix = b0 == IPV6_NAT64_BYTE_0 &&
            b1 == IPV6_NAT64_BYTE_1 &&
            (bytes[2].toInt() and BYTE_MASK) == IPV6_NAT64_BYTE_2 &&
            (bytes[3].toInt() and BYTE_MASK) == IPV6_NAT64_BYTE_3
        if (isNat64Prefix &&
            bytes[4].toInt() == 0 &&
            (bytes[5].toInt() and BYTE_MASK) == IPV6_NAT64_LOCAL_BYTE_5
        ) {
            return true
        }
        val first10Zero = (0 until 10).all { bytes[it].toInt() == 0 }
        val isIpv4Mapped = first10Zero &&
            (bytes[10].toInt() and BYTE_MASK) == BYTE_MASK &&
            (bytes[11].toInt() and BYTE_MASK) == BYTE_MASK
        val isIpv4Compatible = first10Zero && bytes[10].toInt() == 0 && bytes[11].toInt() == 0
        val isIpv4Translated = (0 until 8).all { bytes[it].toInt() == 0 } &&
            (bytes[8].toInt() and BYTE_MASK) == BYTE_MASK &&
            (bytes[9].toInt() and BYTE_MASK) == BYTE_MASK &&
            bytes[10].toInt() == 0 &&
            bytes[11].toInt() == 0
        val isNat64WellKnown = isNat64Prefix && (4 until 12).all { bytes[it].toInt() == 0 }
        if (isIpv4Mapped || isIpv4Compatible || isIpv4Translated || isNat64WellKnown) {
            return isRestrictedIpv4Bytes(bytes.copyOfRange(12, IPV6_BYTE_COUNT))
        }
        return false
    }

    internal fun logWarn(message: String, err: Throwable? = null) {
        if (err != null) {
            Log.w(TAG, message, err)
        } else {
            Log.w(TAG, message)
        }
    }

    internal fun emptyForbiddenResponse(): WebResourceResponse = WebResourceResponse(
        BridgeWireProtocol.WEBVIEW_MIME_TEXT_PLAIN,
        BridgeWireProtocol.WEBVIEW_CHARSET_UTF8_LOWER,
        HTTP_FORBIDDEN_STATUS,
        BridgeWireProtocol.WEBVIEW_REASON_FORBIDDEN,
        emptyMap(),
        ByteArrayInputStream(ByteArray(0))
    )

    internal const val POST_SETTLE_MS: Long = POST_LOAD_SETTLE_DELAY_MS
    internal const val PNG_QUALITY: Int = PNG_COMPRESS_QUALITY
}

private data class NativeWebViewRequestPayload(
    val action: String,
    val sessionId: String,
    val html: String?,
    val url: String?,
    val filePath: String?,
    val workspaceRoot: String?,
    val allowExternalNavigation: Boolean,
    val selector: String?,
    val x: Double?,
    val y: Double?,
    val value: String?,
    val deltaX: Double?,
    val deltaY: Double?,
    val key: String?,
    val script: String?
) {
    companion object {
        private fun optNullableString(obj: JSONObject, key: String): String? =
            if (obj.has(key) && !obj.isNull(key)) obj.optString(key) else null

        private fun optNullableDouble(obj: JSONObject, key: String): Double? =
            if (obj.has(key) && !obj.isNull(key)) obj.optDouble(key) else null

        fun parse(rawJson: String): NativeWebViewRequestPayload {
            val obj = JSONObject(rawJson)
            return NativeWebViewRequestPayload(
                action = obj.getString(BridgeWireProtocol.WEBVIEW_KEY_ACTION),
                sessionId = obj.getString(BridgeWireProtocol.WEBVIEW_KEY_SESSION_ID),
                html = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_HTML),
                url = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_URL),
                filePath = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_FILE_PATH),
                workspaceRoot = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_WORKSPACE_ROOT),
                allowExternalNavigation = obj.optBoolean(
                    BridgeWireProtocol.WEBVIEW_KEY_ALLOW_EXTERNAL_NAVIGATION,
                    false
                ),
                selector = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_SELECTOR),
                x = optNullableDouble(obj, BridgeWireProtocol.WEBVIEW_KEY_X),
                y = optNullableDouble(obj, BridgeWireProtocol.WEBVIEW_KEY_Y),
                value = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_VALUE),
                deltaX = optNullableDouble(obj, BridgeWireProtocol.WEBVIEW_KEY_DELTA_X),
                deltaY = optNullableDouble(obj, BridgeWireProtocol.WEBVIEW_KEY_DELTA_Y),
                key = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_KEY),
                script = optNullableString(obj, BridgeWireProtocol.WEBVIEW_KEY_SCRIPT)
            )
        }
    }
}

private class HeadlessAndroidWebViewSession(
    context: Context,
    val sessionId: String,
    private val viewportWidthPx: Int,
    private val viewportHeightPx: Int,
    private val mainHandler: Handler
) {
    private val webView: WebView = WebView(context)
    private val pendingJsCallbacks = ConcurrentHashMap<String, (String) -> Unit>()

    @Volatile
    private var allowedWorkspaceRootPath: String? = null

    @Volatile
    private var allowedLoopbackAuthority: String? = null

    @Volatile
    private var allowExternalNavigation: Boolean = false

    private var currentUrlHint: String? = null
    private var pendingNavCompletion: ((Result<Unit>) -> Unit)? = null
    private var isDisposed: Boolean = false

    private inner class AsyncCallbackReceiver {
        @JavascriptInterface
        fun onAsyncResult(callId: String, payloadJson: String) {
            val callback = pendingJsCallbacks.remove(callId) ?: return
            mainHandler.post { callback(payloadJson) }
        }
    }

    init {
        configureWebView()
    }

    private fun configureWebView() {
        val settings: WebSettings = webView.settings
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.allowContentAccess = false
        settings.allowFileAccess = false
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
        settings.cacheMode = WebSettings.LOAD_NO_CACHE
        settings.loadsImagesAutomatically = true
        settings.javaScriptCanOpenWindowsAutomatically = false
        settings.setSupportMultipleWindows(false)

        webView.addJavascriptInterface(
            AsyncCallbackReceiver(),
            HeadlessWebViewScripts.JS_BRIDGE_OBJECT_NAME
        )

        webView.webChromeClient = object : WebChromeClient() {
            override fun onJsAlert(
                view: WebView?,
                url: String?,
                message: String?,
                result: JsResult?
            ): Boolean {
                result?.confirm()
                return true
            }

            override fun onJsConfirm(
                view: WebView?,
                url: String?,
                message: String?,
                result: JsResult?
            ): Boolean {
                result?.cancel()
                return true
            }

            override fun onJsPrompt(
                view: WebView?,
                url: String?,
                message: String?,
                defaultValue: String?,
                result: JsPromptResult?
            ): Boolean {
                result?.confirm(defaultValue ?: "")
                return true
            }
        }

        webView.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(
                view: WebView?,
                request: WebResourceRequest?
            ): Boolean {
                val uri = request?.url ?: return true
                return !isUriPermitted(uri)
            }

            override fun shouldInterceptRequest(
                view: WebView?,
                request: WebResourceRequest?
            ): WebResourceResponse? {
                val uri = request?.url ?: return HeadlessWebViewBridge.emptyForbiddenResponse()
                return if (isUriPermitted(uri)) {
                    null
                } else {
                    HeadlessWebViewBridge.emptyForbiddenResponse()
                }
            }

            override fun onPageStarted(view: WebView?, url: String?, favicon: Bitmap?) {
                super.onPageStarted(view, url, favicon)
                webView.evaluateJavascript(HeadlessWebViewScripts.BOOTSTRAP_HOOK_SCRIPT, null)
            }

            override fun onPageFinished(view: WebView?, url: String?) {
                super.onPageFinished(view, url)
                webView.evaluateJavascript(HeadlessWebViewScripts.BOOTSTRAP_HOOK_SCRIPT, null)
                val completion = pendingNavCompletion ?: return
                pendingNavCompletion = null
                mainHandler.postDelayed(
                    { completion(Result.success(Unit)) },
                    HeadlessWebViewBridge.POST_SETTLE_MS
                )
            }

            override fun onReceivedError(
                view: WebView?,
                request: WebResourceRequest?,
                error: WebResourceError?
            ) {
                super.onReceivedError(view, request, error)
                if (request?.isForMainFrame != true) return
                val completion = pendingNavCompletion ?: return
                pendingNavCompletion = null
                val desc = error?.description?.toString() ?: "WebView load error"
                completion(Result.failure(IllegalStateException(desc)))
            }
        }

        layoutOffscreen()
    }

    private fun layoutOffscreen() {
        val density = webView.resources.displayMetrics.density.coerceAtLeast(1f)
        val physicalWidth = (viewportWidthPx * density).toInt().coerceAtLeast(1)
        val physicalHeight = (viewportHeightPx * density).toInt().coerceAtLeast(1)
        val widthSpec = View.MeasureSpec.makeMeasureSpec(physicalWidth, View.MeasureSpec.EXACTLY)
        val heightSpec = View.MeasureSpec.makeMeasureSpec(physicalHeight, View.MeasureSpec.EXACTLY)
        webView.measure(widthSpec, heightSpec)
        webView.layout(0, 0, physicalWidth, physicalHeight)
    }

    private fun isUriPermitted(uri: Uri): Boolean {
        return when (WebViewUriScheme.fromWire(uri.scheme)) {
            WebViewUriScheme.ABOUT -> true
            WebViewUriScheme.FILE -> {
                val rootPath = allowedWorkspaceRootPath ?: return false
                val targetPath = uri.path ?: return false
                val canonicalTarget = try {
                    File(targetPath).canonicalPath
                } catch (err: Exception) {
                    HeadlessWebViewBridge.logWarn("Rejected unresolvable file URI path: $targetPath", err)
                    return false
                }
                HeadlessWebViewBridge.isPathContained(canonicalTarget, rootPath)
            }
            WebViewUriScheme.HTTP, WebViewUriScheme.HTTPS -> {
                val allowedAuthority = allowedLoopbackAuthority
                val loopbackCandidate = HeadlessWebViewBridge.authorityForUri(uri)
                if (allowedAuthority != null && loopbackCandidate == allowedAuthority) {
                    return true
                }
                if (!allowExternalNavigation) {
                    return false
                }
                !HeadlessWebViewBridge.isRestrictedNetworkHost(uri.host)
            }
            null -> false
        }
    }

    private fun beginNavigation(completion: (Result<Unit>) -> Unit) {
        pendingNavCompletion?.invoke(
            Result.failure(IllegalStateException("navigation superseded by a newer request"))
        )
        pendingNavCompletion = completion
    }

    fun loadHtml(
        html: String,
        urlHint: String?,
        workspaceRoot: String?,
        allowExternalNavigation: Boolean,
        completion: (String) -> Unit
    ) {
        this.allowExternalNavigation = allowExternalNavigation
        val parsedHint = urlHint?.takeIf { it.isNotEmpty() }?.let {
            try {
                Uri.parse(it)
            } catch (err: Exception) {
                HeadlessWebViewBridge.logWarn("Ignoring unparseable loadHtml urlHint '$it'", err)
                null
            }
        }
        val hintLoopbackAuthority = parsedHint
            ?.takeIf { WebViewUriScheme.fromWire(it.scheme)?.isHttpOrHttps == true }
            ?.let { HeadlessWebViewBridge.authorityForUri(it) }
        this.allowedLoopbackAuthority = hintLoopbackAuthority
        this.currentUrlHint = urlHint
        this.allowedWorkspaceRootPath = workspaceRoot?.takeIf { it.isNotEmpty() }?.let {
            try {
                File(it).canonicalPath
            } catch (err: Exception) {
                HeadlessWebViewBridge.logWarn("Ignoring unresolvable workspaceRoot '$it'", err)
                null
            }
        }
        webView.settings.allowFileAccess = this.allowedWorkspaceRootPath != null

        val baseUrl = if (parsedHint != null &&
            WebViewUriScheme.fromWire(parsedHint.scheme)?.isHttpOrHttps == true &&
            isUriPermitted(parsedHint)
        ) {
            urlHint
        } else {
            BridgeWireProtocol.WEBVIEW_ABOUT_BLANK_URL
        }

        beginNavigation { res ->
            if (res.isSuccess) {
                inspectSnapshot(completion)
            } else {
                completion(
                    HeadlessWebViewBridge.encodeError(
                        "Android WebView load_html failed: ${res.exceptionOrNull()?.message}"
                    )
                )
            }
        }
        webView.loadDataWithBaseURL(
            baseUrl,
            html,
            BridgeWireProtocol.WEBVIEW_MIME_TEXT_HTML,
            BridgeWireProtocol.WEBVIEW_CHARSET_UTF8,
            null
        )
    }

    fun navigate(request: NativeWebViewRequestPayload, completion: (String) -> Unit) {
        val nextAllowExternal = request.allowExternalNavigation

        val filePath = request.filePath
        if (!filePath.isNullOrEmpty()) {
            val targetFile = try {
                File(filePath).canonicalFile
            } catch (err: Exception) {
                return completion(
                    HeadlessWebViewBridge.encodeError("invalid workspace file path: ${err.message}")
                )
            }
            val rootFile = try {
                val rawRoot = request.workspaceRoot ?: targetFile.parent ?: "/"
                File(rawRoot).canonicalFile
            } catch (err: Exception) {
                return completion(
                    HeadlessWebViewBridge.encodeError("invalid workspace root path: ${err.message}")
                )
            }
            if (!HeadlessWebViewBridge.isPathContained(targetFile.path, rootFile.path)) {
                return completion(
                    HeadlessWebViewBridge.encodeError(
                        "PermissionDenied: file target escapes workspace root"
                    )
                )
            }
            this.allowExternalNavigation = nextAllowExternal
            this.allowedLoopbackAuthority = null
            this.allowedWorkspaceRootPath = rootFile.path
            this.currentUrlHint = request.url ?: targetFile.name
            webView.settings.allowFileAccess = true

            beginNavigation { res ->
                if (res.isSuccess) {
                    inspectSnapshot(completion)
                } else {
                    completion(
                        HeadlessWebViewBridge.encodeError(
                            "Android WebView file load failed: ${res.exceptionOrNull()?.message}"
                        )
                    )
                }
            }
            webView.loadUrl(Uri.fromFile(targetFile).toString())
            return
        }

        val rawUrl = request.url
        if (rawUrl.isNullOrEmpty()) {
            return completion(HeadlessWebViewBridge.encodeError("invalid navigate target URL"))
        }
        val parsed = Uri.parse(rawUrl)
        if (WebViewUriScheme.fromWire(parsed.scheme)?.isHttpOrHttps != true) {
            return completion(HeadlessWebViewBridge.encodeError("invalid navigate target URL"))
        }
        val candidateLoopback = HeadlessWebViewBridge.authorityForUri(parsed)
        val permitted = candidateLoopback != null ||
            (nextAllowExternal && !HeadlessWebViewBridge.isRestrictedNetworkHost(parsed.host))
        if (!permitted) {
            return completion(
                HeadlessWebViewBridge.encodeError(
                    "PermissionDenied: navigate target URL is blocked by network policy"
                )
            )
        }
        this.allowExternalNavigation = nextAllowExternal
        this.allowedWorkspaceRootPath = null
        this.allowedLoopbackAuthority = candidateLoopback
        this.currentUrlHint = rawUrl
        webView.settings.allowFileAccess = false

        beginNavigation { res ->
            if (res.isSuccess) {
                inspectSnapshot(completion)
            } else {
                completion(
                    HeadlessWebViewBridge.encodeError(
                        "Android WebView navigation failed: ${res.exceptionOrNull()?.message}"
                    )
                )
            }
        }
        webView.loadUrl(rawUrl)
    }

    private fun runAsyncJs(args: JSONObject, bodyJs: String, completion: (String) -> Unit) {
        if (isDisposed) {
            completion(HeadlessWebViewBridge.encodeError("Android WebView session closed"))
            return
        }
        val callId = HeadlessWebViewBridge.generateCallId()
        pendingJsCallbacks[callId] = completion
        val script = HeadlessWebViewScripts.wrapAsyncCall(callId, args, bodyJs)
        webView.evaluateJavascript(script, null)
    }

    private fun activeUrlHint(): String = currentUrlHint ?: webView.url ?: ""

    fun inspectSnapshot(completion: (String) -> Unit) {
        val args = JSONObject().put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.SNAPSHOT_BODY_JS, completion)
    }

    fun click(selector: String?, x: Double?, y: Double?, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector ?: JSONObject.NULL)
            .put(BridgeWireProtocol.WEBVIEW_KEY_X, x ?: JSONObject.NULL)
            .put(BridgeWireProtocol.WEBVIEW_KEY_Y, y ?: JSONObject.NULL)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.CLICK_BODY_JS, completion)
    }

    fun input(selector: String, value: String, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector)
            .put(BridgeWireProtocol.WEBVIEW_KEY_VALUE, value)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.INPUT_BODY_JS, completion)
    }

    fun select(selector: String, value: String, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector)
            .put(BridgeWireProtocol.WEBVIEW_KEY_VALUE, value)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.SELECT_BODY_JS, completion)
    }

    fun scroll(selector: String?, deltaX: Double, deltaY: Double, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector ?: JSONObject.NULL)
            .put(BridgeWireProtocol.WEBVIEW_KEY_JS_DELTA_X, deltaX)
            .put(BridgeWireProtocol.WEBVIEW_KEY_JS_DELTA_Y, deltaY)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.SCROLL_BODY_JS, completion)
    }

    fun pressKey(key: String, selector: String?, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_KEY, key)
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector ?: JSONObject.NULL)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.PRESS_KEY_BODY_JS, completion)
    }

    fun hover(selector: String, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SELECTOR, selector)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.HOVER_BODY_JS, completion)
    }

    fun evaluateJs(script: String, completion: (String) -> Unit) {
        val args = JSONObject()
            .put(BridgeWireProtocol.WEBVIEW_KEY_SCRIPT, script)
            .put(BridgeWireProtocol.WEBVIEW_KEY_URL_HINT, activeUrlHint())
        runAsyncJs(args, HeadlessWebViewScripts.EVALUATE_BODY_JS, completion)
    }

    fun captureScreenshot(completion: (String) -> Unit) {
        try {
            layoutOffscreen()
            val bitmap = Bitmap.createBitmap(
                viewportWidthPx,
                viewportHeightPx,
                Bitmap.Config.ARGB_8888
            )
            val canvas = Canvas(bitmap)
            val scaleX = viewportWidthPx.toFloat() / webView.width.coerceAtLeast(1).toFloat()
            val scaleY = viewportHeightPx.toFloat() / webView.height.coerceAtLeast(1).toFloat()
            canvas.scale(scaleX, scaleY)
            webView.draw(canvas)
            val out = ByteArrayOutputStream()
            bitmap.compress(Bitmap.CompressFormat.PNG, HeadlessWebViewBridge.PNG_QUALITY, out)
            bitmap.recycle()
            val encoded = Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
            val reply = JSONObject()
                .put(BridgeWireProtocol.WEBVIEW_KEY_OK, true)
                .put(
                    BridgeWireProtocol.WEBVIEW_KEY_SCREENSHOT_DATA_URL,
                    "${BridgeWireProtocol.WEBVIEW_DATA_URI_PNG_PREFIX}$encoded"
                )
                .toString()
            completion(reply)
        } catch (err: Exception) {
            completion(
                HeadlessWebViewBridge.encodeError(
                    "Android WebView screenshot failed: ${err.message}"
                )
            )
        }
    }

    fun dispose() {
        isDisposed = true
        pendingNavCompletion?.invoke(Result.failure(IllegalStateException("session closed")))
        pendingNavCompletion = null
        val closedError = HeadlessWebViewBridge.encodeError("session closed")
        for ((key, cb) in pendingJsCallbacks.entries.toList()) {
            if (pendingJsCallbacks.remove(key) != null) {
                cb(closedError)
            }
        }
        webView.stopLoading()
        webView.removeJavascriptInterface(HeadlessWebViewScripts.JS_BRIDGE_OBJECT_NAME)
        webView.loadUrl(BridgeWireProtocol.WEBVIEW_ABOUT_BLANK_URL)
        webView.clearHistory()
        webView.removeAllViews()
        webView.destroy()
    }
}
