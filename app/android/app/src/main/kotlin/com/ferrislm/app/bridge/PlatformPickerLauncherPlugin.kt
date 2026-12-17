package com.ferrislm.app.bridge

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.webkit.MimeTypeMap
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.PluginRegistry
import java.io.IOException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * First-party Android `MethodChannel` handlers replacing `url_launcher` and `file_picker`.
 *
 * Channels:
 * - `com.ferrislm.app/url_launcher`:
 *   - `launchUrl({url, nonBrowserOnly})` -> `Boolean`
 * - `com.ferrislm.app/file_picker`:
 *   - `pickFiles({mimeTypes, allowMultiple, withData})` -> `List<Map<String, Any?>>?`
 *   - `pickDirectory({dialogTitle})` -> `String?`
 *   - `saveFile({fileName, bytes})` -> `String?`
 */
class PlatformPickerLauncherPlugin :
    FlutterPlugin,
    ActivityAware,
    PluginRegistry.ActivityResultListener {

    private var urlChannel: MethodChannel? = null
    private var pickerChannel: MethodChannel? = null
    private var appContext: Context? = null
    private var activityBinding: ActivityPluginBinding? = null
    private var pendingPickResult: MethodChannel.Result? = null
    private var pendingPickWithData: Boolean = true
    private var pendingFolderResult: MethodChannel.Result? = null
    private var pendingSaveResult: MethodChannel.Result? = null
    private var pendingSaveBytes: ByteArray? = null
    private val ioExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val mainHandler: Handler = Handler(Looper.getMainLooper())

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        appContext = binding.applicationContext
        urlChannel = MethodChannel(binding.binaryMessenger, URL_CHANNEL).also { ch ->
            ch.setMethodCallHandler { call, result -> handleUrlCall(call, result) }
        }
        pickerChannel = MethodChannel(binding.binaryMessenger, FILE_PICKER_CHANNEL).also { ch ->
            ch.setMethodCallHandler { call, result -> handlePickerCall(call, result) }
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        urlChannel?.setMethodCallHandler(null)
        pickerChannel?.setMethodCallHandler(null)
        urlChannel = null
        pickerChannel = null
        appContext = null
        ioExecutor.shutdown()
    }

    override fun onAttachedToActivity(binding: ActivityPluginBinding) {
        activityBinding = binding
        binding.addActivityResultListener(this)
    }

    override fun onDetachedFromActivityForConfigChanges() {
        detachActivity()
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) {
        onAttachedToActivity(binding)
    }

    override fun onDetachedFromActivity() {
        detachActivity()
    }

    private fun detachActivity() {
        activityBinding?.removeActivityResultListener(this)
        activityBinding = null
        pendingPickResult?.error(ERR_ACTIVITY_UNAVAILABLE, "activity detached during file pick", null)
        pendingPickResult = null
        pendingFolderResult?.error(ERR_ACTIVITY_UNAVAILABLE, "activity detached during folder pick", null)
        pendingFolderResult = null
        pendingSaveResult?.error(ERR_ACTIVITY_UNAVAILABLE, "activity detached during file save", null)
        pendingSaveResult = null
        pendingSaveBytes = null
    }

    private fun handleUrlCall(call: MethodCall, result: MethodChannel.Result) {
        if (call.method != METHOD_LAUNCH_URL) {
            result.notImplemented()
            return
        }
        val rawUrl = call.argument<String>(ARG_URL)?.trim().orEmpty()
        val nonBrowserOnly = call.argument<Boolean>(ARG_NON_BROWSER_ONLY) ?: false
        if (rawUrl.isEmpty()) {
            result.success(false)
            return
        }
        val uri = Uri.parse(rawUrl)
        val scheme = uri.scheme?.lowercase().orEmpty()
        if (scheme.isEmpty() || scheme in BLOCKED_URI_SCHEMES) {
            result.success(false)
            return
        }
        if (nonBrowserOnly &&
            Build.VERSION.SDK_INT < Build.VERSION_CODES.R &&
            scheme in BROWSER_URI_SCHEMES
        ) {
            result.success(false)
            return
        }
        val targetContext: Context = activityBinding?.activity ?: appContext ?: run {
            result.success(false)
            return
        }
        val intent = Intent(Intent.ACTION_VIEW, uri).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
            if (activityBinding == null) {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            if (nonBrowserOnly && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                addFlags(Intent.FLAG_ACTIVITY_REQUIRE_NON_BROWSER)
            }
        }
        try {
            targetContext.startActivity(intent)
            result.success(true)
        } catch (_: ActivityNotFoundException) {
            result.success(false)
        } catch (err: SecurityException) {
            result.error(ERR_SECURITY, err.message, null)
        }
    }

    private fun handlePickerCall(call: MethodCall, result: MethodChannel.Result) {
        val activity = activityBinding?.activity
        if (activity == null) {
            result.error(ERR_ACTIVITY_UNAVAILABLE, "no foreground activity for file dialog", null)
            return
        }
        when (call.method) {
            METHOD_PICK_FILES -> {
                if (pendingPickResult != null) {
                    result.error(ERR_BUSY, "file picker already active", null)
                    return
                }
                val allowMultiple = call.argument<Boolean>(ARG_ALLOW_MULTIPLE) ?: false
                val withData = call.argument<Boolean>(ARG_WITH_DATA) ?: true
                val explicitMimes = call.argument<List<String>>(ARG_MIME_TYPES)
                    ?.filter { it.isNotBlank() }
                    .orEmpty()
                val mimeTypes = if (explicitMimes.isNotEmpty()) {
                    explicitMimes
                } else {
                    val mimeMap = MimeTypeMap.getSingleton()
                    call.argument<List<String>>(ARG_ALLOWED_EXTENSIONS)
                        ?.map { it.trim().trimStart('.').lowercase() }
                        ?.mapNotNull { ext -> if (ext.isNotEmpty()) mimeMap.getMimeTypeFromExtension(ext) else null }
                        ?.distinct()
                        .orEmpty()
                }
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, allowMultiple)
                    if (mimeTypes.size == 1) {
                        type = mimeTypes[0]
                    } else {
                        type = "*/*"
                        if (mimeTypes.size > 1) {
                            putExtra(Intent.EXTRA_MIME_TYPES, mimeTypes.toTypedArray())
                        }
                    }
                }
                pendingPickResult = result
                pendingPickWithData = withData
                try {
                    activity.startActivityForResult(intent, REQ_PICK_FILES)
                } catch (err: ActivityNotFoundException) {
                    pendingPickResult = null
                    result.error(ERR_UNSUPPORTED, err.message, null)
                }
            }
            METHOD_PICK_DIRECTORY -> {
                if (pendingFolderResult != null) {
                    result.error(ERR_BUSY, "folder picker already active", null)
                    return
                }
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
                    addFlags(
                        Intent.FLAG_GRANT_READ_URI_PERMISSION or
                            Intent.FLAG_GRANT_WRITE_URI_PERMISSION or
                            Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION
                    )
                }
                pendingFolderResult = result
                try {
                    activity.startActivityForResult(intent, REQ_PICK_DIRECTORY)
                } catch (err: ActivityNotFoundException) {
                    pendingFolderResult = null
                    result.error(ERR_UNSUPPORTED, err.message, null)
                }
            }
            METHOD_SAVE_FILE -> {
                if (pendingSaveResult != null) {
                    result.error(ERR_BUSY, "save dialog already active", null)
                    return
                }
                val fileName = call.argument<String>(ARG_FILE_NAME)?.trim().orEmpty().ifEmpty { "export.dat" }
                val bytes = call.argument<ByteArray>(ARG_BYTES) ?: ByteArray(0)
                val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    putExtra(Intent.EXTRA_TITLE, fileName)
                }
                pendingSaveResult = result
                pendingSaveBytes = bytes
                try {
                    activity.startActivityForResult(intent, REQ_SAVE_FILE)
                } catch (err: ActivityNotFoundException) {
                    pendingSaveResult = null
                    pendingSaveBytes = null
                    result.error(ERR_UNSUPPORTED, err.message, null)
                }
            }
            else -> result.notImplemented()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        return when (requestCode) {
            REQ_PICK_FILES -> {
                val callback = pendingPickResult ?: return false
                val withData = pendingPickWithData
                pendingPickResult = null
                if (resultCode != Activity.RESULT_OK || data == null) {
                    callback.success(null)
                    return true
                }
                val uris = mutableListOf<Uri>()
                val clip = data.clipData
                if (clip != null) {
                    for (i in 0 until clip.itemCount) {
                        clip.getItemAt(i)?.uri?.let { uris.add(it) }
                    }
                } else {
                    data.data?.let { uris.add(it) }
                }
                val ctx = appContext ?: activityBinding?.activity
                if (ctx == null) {
                    callback.success(null)
                    return true
                }
                ioExecutor.execute {
                    try {
                        val payload = uris.map { uri -> readDocumentUri(ctx, uri, withData) }
                        mainHandler.post { callback.success(payload) }
                    } catch (err: IOException) {
                        mainHandler.post { callback.error(ERR_IO, err.message, null) }
                    } catch (err: SecurityException) {
                        mainHandler.post { callback.error(ERR_SECURITY, err.message, null) }
                    }
                }
                true
            }
            REQ_PICK_DIRECTORY -> {
                val callback = pendingFolderResult ?: return false
                pendingFolderResult = null
                val treeUri = if (resultCode == Activity.RESULT_OK) data?.data else null
                if (treeUri == null) {
                    callback.success(null)
                    return true
                }
                val ctx = appContext ?: activityBinding?.activity
                if (ctx != null && DocumentsContract.isTreeUri(treeUri)) {
                    try {
                        ctx.contentResolver.takePersistableUriPermission(
                            treeUri,
                            Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                        )
                    } catch (_: SecurityException) {
                        // Read-only providers may reject write persistence; URI still usable for session.
                    }
                }
                callback.success(treeUri.toString())
                true
            }
            REQ_SAVE_FILE -> {
                val callback = pendingSaveResult ?: return false
                val bytes = pendingSaveBytes ?: ByteArray(0)
                pendingSaveResult = null
                pendingSaveBytes = null
                val targetUri = if (resultCode == Activity.RESULT_OK) data?.data else null
                if (targetUri == null) {
                    callback.success(null)
                    return true
                }
                val ctx = appContext ?: activityBinding?.activity
                if (ctx == null) {
                    callback.error(ERR_ACTIVITY_UNAVAILABLE, "context unavailable writing saved file", null)
                    return true
                }
                ioExecutor.execute {
                    try {
                        ctx.contentResolver.openOutputStream(targetUri, "wt")?.use { out ->
                            out.write(bytes)
                            out.flush()
                        } ?: throw IOException("contentResolver returned null OutputStream")
                        mainHandler.post { callback.success(targetUri.toString()) }
                    } catch (err: IOException) {
                        mainHandler.post { callback.error(ERR_IO, err.message, null) }
                    } catch (err: SecurityException) {
                        mainHandler.post { callback.error(ERR_SECURITY, err.message, null) }
                    }
                }
                true
            }
            else -> false
        }
    }

    private fun readDocumentUri(ctx: Context, uri: Uri, withData: Boolean): Map<String, Any?> {
        var displayName = uri.lastPathSegment ?: "document"
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val col = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (col >= 0 && !cursor.isNull(col)) {
                    val candidate = cursor.getString(col)
                    if (!candidate.isNullOrBlank()) {
                        displayName = candidate
                    }
                }
            }
        }
        val bytes: ByteArray? = if (withData) {
            ctx.contentResolver.openInputStream(uri)?.use { stream -> stream.readBytes() } ?: ByteArray(0)
        } else {
            null
        }
        return mapOf(
            "name" to displayName,
            "path" to uri.toString(),
            "bytes" to bytes
        )
    }

    companion object {
        const val URL_CHANNEL = "com.ferrislm.app/url_launcher"
        const val FILE_PICKER_CHANNEL = "com.ferrislm.app/file_picker"
        private const val METHOD_LAUNCH_URL = "launchUrl"
        private const val METHOD_PICK_FILES = "pickFiles"
        private const val METHOD_PICK_DIRECTORY = "pickDirectory"
        private const val METHOD_SAVE_FILE = "saveFile"
        private const val ARG_URL = "url"
        private const val ARG_NON_BROWSER_ONLY = "nonBrowserOnly"
        private const val ARG_MIME_TYPES = "mimeTypes"
        private const val ARG_ALLOWED_EXTENSIONS = "allowedExtensions"
        private const val ARG_ALLOW_MULTIPLE = "allowMultiple"
        private const val ARG_WITH_DATA = "withData"
        private const val ARG_FILE_NAME = "fileName"
        private const val ARG_BYTES = "bytes"
        private const val REQ_PICK_FILES = 0x464C
        private const val REQ_PICK_DIRECTORY = 0x464D
        private const val REQ_SAVE_FILE = 0x464E
        private const val ERR_ACTIVITY_UNAVAILABLE = "activity_unavailable"
        private const val ERR_BUSY = "picker_busy"
        private const val ERR_UNSUPPORTED = "unsupported"
        private const val ERR_IO = "io_error"
        private const val ERR_SECURITY = "security_error"
        private val BLOCKED_URI_SCHEMES = setOf("javascript", "vbscript")
        private val BROWSER_URI_SCHEMES = setOf("http", "https", "data")
    }
}
