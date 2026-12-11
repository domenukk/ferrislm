package com.ferrislm.app

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.webkit.JavascriptInterface
import android.webkit.JsPromptResult
import android.webkit.JsResult
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import com.ferrislm.app.bridge.BridgeWireProtocol
import com.ferrislm.app.bridge.SandboxWebViewMethod
import com.ferrislm.app.bridge.WebViewUriScheme
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Registers the visible, opaque-origin interactive [WebView] [PlatformView] factory so Studio
 * previews and in-chat HTML fences execute live HTML5/Canvas/JS directly inside the Android app.
 */
internal class SandboxWebViewPlatformViewFactory(
    private val messenger: BinaryMessenger
) : PlatformViewFactory(StandardMessageCodec.INSTANCE) {

    override fun create(context: Context, viewId: Int, args: Any?): PlatformView {
        val initialHtml = (args as? Map<*, *>)
            ?.get(BridgeWireProtocol.SANDBOX_WEBVIEW_ARG_HTML) as? String
            ?: EMPTY_HTML
        return SandboxWebViewPlatformView(context, messenger, viewId, initialHtml)
    }

    companion object {
        private const val EMPTY_HTML = ""

        fun register(flutterEngine: FlutterEngine) {
            flutterEngine.platformViewsController.registry.registerViewFactory(
                BridgeWireProtocol.SANDBOX_WEBVIEW_VIEW_TYPE,
                SandboxWebViewPlatformViewFactory(flutterEngine.dartExecutor.binaryMessenger)
            )
        }
    }
}

internal class SandboxWebViewPlatformView(
    context: Context,
    messenger: BinaryMessenger,
    viewId: Int,
    initialHtml: String
) : PlatformView, MethodChannel.MethodCallHandler {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val disposed = AtomicBoolean(false)
    private val channel = MethodChannel(
        messenger,
        "${BridgeWireProtocol.SANDBOX_WEBVIEW_CHANNEL_PREFIX}$viewId"
    )
    private val webView = WebView(context)

    init {
        configureWebView()
        channel.setMethodCallHandler(this)
        if (initialHtml.isNotEmpty()) {
            loadOpaqueHtml(initialHtml)
        }
    }

    override fun getView(): View = webView

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (disposed.get()) {
            result.success(false)
            return
        }
        when (SandboxWebViewMethod.fromWire(call.method)) {
            SandboxWebViewMethod.UPDATE_SRC_DOC -> {
                val html = call.argument<String>(BridgeWireProtocol.SANDBOX_WEBVIEW_ARG_HTML)
                if (html == null) {
                    result.error(
                        BridgeWireProtocol.ERR_INVALID_ARGS,
                        ERR_MISSING_HTML,
                        null
                    )
                    return
                }
                loadOpaqueHtml(html)
                result.success(true)
            }
            SandboxWebViewMethod.POST_COMMAND -> {
                val cmdJson =
                    call.argument<String>(BridgeWireProtocol.SANDBOX_WEBVIEW_ARG_COMMAND_JSON)
                if (cmdJson == null) {
                    result.error(
                        BridgeWireProtocol.ERR_INVALID_ARGS,
                        ERR_MISSING_COMMAND,
                        null
                    )
                    return
                }
                dispatchCommandJson(cmdJson)
                result.success(true)
            }
            SandboxWebViewMethod.DISPOSE -> {
                dispose()
                result.success(true)
            }
            null -> result.notImplemented()
        }
    }

    override fun dispose() {
        if (!disposed.compareAndSet(false, true)) return
        channel.setMethodCallHandler(null)
        mainHandler.post {
            try {
                webView.stopLoading()
                webView.removeJavascriptInterface(
                    BridgeWireProtocol.SANDBOX_WEBVIEW_OBSERVER_JS_NAME
                )
                webView.loadUrl(BridgeWireProtocol.SANDBOX_WEBVIEW_ABOUT_BLANK)
                webView.clearHistory()
                webView.destroy()
            } catch (err: Exception) {
                Log.w(LOG_TAG, "Error disposing sandbox WebView: ${err.message}", err)
            }
        }
    }

    private fun configureWebView() {
        val settings: WebSettings = webView.settings
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = false
        settings.allowContentAccess = false
        settings.allowFileAccess = false
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
        settings.cacheMode = WebSettings.LOAD_NO_CACHE
        settings.loadsImagesAutomatically = true
        settings.javaScriptCanOpenWindowsAutomatically = false
        settings.setSupportMultipleWindows(false)
        settings.useWideViewPort = true
        settings.loadWithOverviewMode = true

        // Keep swipe/drag gestures inside embedded Canvas/HTML5 games instead of parent drawers.
        webView.setOnTouchListener { view, event ->
            if (event.actionMasked == MotionEvent.ACTION_DOWN) {
                view.parent?.requestDisallowInterceptTouchEvent(true)
            }
            false
        }

        webView.addJavascriptInterface(
            ObserverJavascriptBridge(),
            BridgeWireProtocol.SANDBOX_WEBVIEW_OBSERVER_JS_NAME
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
                result?.confirm(defaultValue ?: EMPTY_TEXT)
                return true
            }
        }

        webView.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(
                view: WebView?,
                request: WebResourceRequest?
            ): Boolean {
                val uri = request?.url ?: return true
                return !isUriPermitted(uri, isMainFrame = request.isForMainFrame)
            }

            override fun shouldInterceptRequest(
                view: WebView?,
                request: WebResourceRequest?
            ): WebResourceResponse? {
                val uri = request?.url ?: return HeadlessWebViewBridge.emptyForbiddenResponse()
                return if (isUriPermitted(uri, isMainFrame = request.isForMainFrame)) {
                    null
                } else {
                    HeadlessWebViewBridge.emptyForbiddenResponse()
                }
            }
        }
    }

    private fun loadOpaqueHtml(html: String) {
        mainHandler.post {
            if (disposed.get()) return@post
            webView.loadDataWithBaseURL(
                null,
                html,
                BridgeWireProtocol.SANDBOX_WEBVIEW_MIME_HTML,
                BridgeWireProtocol.SANDBOX_WEBVIEW_ENCODING_UTF8,
                null
            )
        }
    }

    private fun dispatchCommandJson(commandJson: String) {
        val quoted = JSONObject.quote(commandJson)
        val script = "$POST_MSG_PREFIX$quoted$POST_MSG_SUFFIX"
        mainHandler.post {
            if (disposed.get()) return@post
            webView.evaluateJavascript(script, null)
        }
    }

    private inner class ObserverJavascriptBridge {
        @JavascriptInterface
        fun postMessage(payload: String?) {
            if (disposed.get() || payload.isNullOrEmpty()) return
            val bounded = if (payload.length > BridgeWireProtocol.SANDBOX_WEBVIEW_MAX_EVENT_CHARS) {
                Log.w(LOG_TAG, "Truncating oversized sandbox WebView event (${payload.length} chars)")
                payload.substring(0, BridgeWireProtocol.SANDBOX_WEBVIEW_MAX_EVENT_CHARS)
            } else {
                payload
            }
            mainHandler.post {
                if (disposed.get()) return@post
                channel.invokeMethod(BridgeWireProtocol.SANDBOX_WEBVIEW_CALLBACK_EVENT, bounded)
            }
        }
    }

    companion object {
        private const val LOG_TAG = "SandboxWebViewPlatform"
        private const val EMPTY_TEXT = ""
        private const val ERR_MISSING_HTML = "Missing required 'html' argument"
        private const val ERR_MISSING_COMMAND = "Missing required 'commandJson' argument"
        private const val POST_MSG_PREFIX = "try{window.postMessage(JSON.parse("
        private const val POST_MSG_SUFFIX =
            "),'*');}catch(e){if(window.console&&console.error){console.error(e);}}"

        internal fun isUriPermitted(uri: Uri, isMainFrame: Boolean): Boolean {
            val scheme = uri.scheme?.lowercase(Locale.US) ?: return false
            if (scheme == BridgeWireProtocol.SANDBOX_WEBVIEW_SCHEME_ABOUT) {
                return uri.toString().equals(
                    BridgeWireProtocol.SANDBOX_WEBVIEW_ABOUT_BLANK,
                    ignoreCase = true
                )
            }
            if (!isMainFrame &&
                (scheme == BridgeWireProtocol.SANDBOX_WEBVIEW_SCHEME_DATA ||
                    scheme == BridgeWireProtocol.SANDBOX_WEBVIEW_SCHEME_BLOB)
            ) {
                return true
            }
            val parsedScheme = WebViewUriScheme.fromWire(scheme) ?: return false
            if (parsedScheme != WebViewUriScheme.HTTP && parsedScheme != WebViewUriScheme.HTTPS) {
                return false
            }
            val host = uri.host?.lowercase(Locale.US) ?: return false
            return HeadlessWebViewBridge.isLoopbackHost(host)
        }
    }
}
