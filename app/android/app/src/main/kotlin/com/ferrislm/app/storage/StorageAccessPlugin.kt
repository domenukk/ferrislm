package com.ferrislm.app.storage

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.storage.StorageManager
import android.provider.DocumentsContract
import android.util.Base64
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.PluginRegistry
import java.io.FileNotFoundException
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Storage Access Framework bridge for the workspace file browser.
 *
 * Wire contract (must match `app/lib/src/core/platform/storage_access_bridge.dart`):
 * - `capabilities` -> `{canPickFolder, supportsDocumentTrees, supportsExternalFilesDirs}`
 * - `pickFolder` -> `{access, pathOrUri, displayName, writable}` or `null` when cancelled
 * - `persistedTreeUris` -> `[{uri, displayName, writable}]`
 * - `externalFilesDirs` -> `[{path, displayName, removable}]`
 * - `releaseTree(uri)` -> `null`
 * - `treeList(treeUri, relPath)` -> `[entry]`
 * - `treeRead(treeUri, relPath, maxBytes)` -> `{text?, bytesBase64?, truncated, mime}`
 * - `treeWrite(treeUri, relPath, text)` -> `entry`
 * - `treeDelete(treeUri, relPath)` -> `null`
 * - `treeMkdir(treeUri, relPath)` -> `entry`
 *
 * where `entry` is `{name, relPath, isDir, sizeBytes, modifiedAtMs?, mime}`.
 *
 * The plugin never requests `MANAGE_EXTERNAL_STORAGE`; every tree is user-granted
 * through `ACTION_OPEN_DOCUMENT_TREE` and persisted with `takePersistableUriPermission`.
 */
class StorageAccessPlugin :
    FlutterPlugin,
    ActivityAware,
    MethodChannel.MethodCallHandler,
    PluginRegistry.ActivityResultListener {

    private var channel: MethodChannel? = null
    private var context: Context? = null
    private var activityBinding: ActivityPluginBinding? = null
    private var pendingPick: MethodChannel.Result? = null
    private val ioExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        channel = MethodChannel(binding.binaryMessenger, CHANNEL_NAME).also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel?.setMethodCallHandler(null)
        channel = null
        context = null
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
        pendingPick?.error(
            ErrorCode.ACTIVITY_UNAVAILABLE,
            "activity detached while the folder picker was open",
            null
        )
        pendingPick = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        val appContext = context
        if (appContext == null) {
            result.error(ErrorCode.UNSUPPORTED, "plugin detached from engine", null)
            return
        }
        when (call.method) {
            METHOD_CAPABILITIES -> result.success(
                mapOf(
                    KEY_CAN_PICK_FOLDER to (activityBinding != null),
                    KEY_SUPPORTS_DOCUMENT_TREES to true,
                    KEY_SUPPORTS_EXTERNAL_FILES_DIRS to true
                )
            )
            METHOD_PICK_FOLDER -> launchFolderPicker(result)
            METHOD_PERSISTED_TREE_URIS -> runIo(result) { persistedTreeUris(appContext) }
            METHOD_EXTERNAL_FILES_DIRS -> runIo(result) { externalFilesDirs(appContext) }
            METHOD_RELEASE_TREE -> runIo(result) {
                releaseTree(appContext, requireString(call, ARG_URI))
                null
            }
            METHOD_TREE_LIST -> runIo(result) {
                DocumentTreeOps(appContext, requireTreeUri(call)).list(requireString(call, ARG_REL_PATH))
            }
            METHOD_TREE_READ -> runIo(result) {
                DocumentTreeOps(appContext, requireTreeUri(call)).read(
                    requireString(call, ARG_REL_PATH),
                    requireLong(call, ARG_MAX_BYTES)
                )
            }
            METHOD_TREE_WRITE -> runIo(result) {
                DocumentTreeOps(appContext, requireTreeUri(call)).write(
                    requireString(call, ARG_REL_PATH),
                    requireString(call, ARG_TEXT)
                )
            }
            METHOD_TREE_DELETE -> runIo(result) {
                DocumentTreeOps(appContext, requireTreeUri(call)).delete(requireString(call, ARG_REL_PATH))
                null
            }
            METHOD_TREE_MKDIR -> runIo(result) {
                DocumentTreeOps(appContext, requireTreeUri(call)).mkdir(requireString(call, ARG_REL_PATH))
            }
            else -> result.notImplemented()
        }
    }

    // ------------------------------------------------------------------
    // Folder picker
    // ------------------------------------------------------------------

    private fun launchFolderPicker(result: MethodChannel.Result) {
        val activity: Activity? = activityBinding?.activity
        if (activity == null) {
            result.error(ErrorCode.ACTIVITY_UNAVAILABLE, "no foreground activity to host the folder picker", null)
            return
        }
        if (pendingPick != null) {
            result.error(ErrorCode.INVALID_ARGUMENT, "a folder picker is already open", null)
            return
        }
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(
            Intent.FLAG_GRANT_READ_URI_PERMISSION or
                Intent.FLAG_GRANT_WRITE_URI_PERMISSION or
                Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION or
                Intent.FLAG_GRANT_PREFIX_URI_PERMISSION
        )
        pendingPick = result
        try {
            activity.startActivityForResult(intent, REQUEST_CODE_OPEN_TREE)
        } catch (err: android.content.ActivityNotFoundException) {
            pendingPick = null
            result.error(ErrorCode.UNSUPPORTED, "no document provider handles ACTION_OPEN_DOCUMENT_TREE: ${err.message}", null)
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQUEST_CODE_OPEN_TREE) return false
        val result = pendingPick ?: return true
        pendingPick = null
        val appContext = context
        val treeUri = data?.data
        if (resultCode != Activity.RESULT_OK || treeUri == null) {
            result.success(null)
            return true
        }
        if (appContext == null) {
            result.error(ErrorCode.UNSUPPORTED, "plugin detached from engine", null)
            return true
        }
        runIo(result) {
            val flags = Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            appContext.contentResolver.takePersistableUriPermission(treeUri, flags)
            val persisted = appContext.contentResolver.persistedUriPermissions.firstOrNull { it.uri == treeUri }
                ?: throw StorageAccessFailure(
                    ErrorCode.PERMISSION_DENIED,
                    "takePersistableUriPermission did not persist $treeUri"
                )
            mapOf(
                KEY_ACCESS to ACCESS_PLATFORM_DOCUMENT_TREE,
                KEY_PATH_OR_URI to treeUri.toString(),
                KEY_DISPLAY_NAME to DocumentTreeOps(appContext, treeUri).rootDisplayName(),
                KEY_WRITABLE to persisted.isWritePermission
            )
        }
        return true
    }

    // ------------------------------------------------------------------
    // Roots
    // ------------------------------------------------------------------

    private fun persistedTreeUris(appContext: Context): List<Map<String, Any>> =
        appContext.contentResolver.persistedUriPermissions
            .filter { it.isReadPermission && DocumentsContract.isTreeUri(it.uri) }
            .map { permission ->
                mapOf(
                    KEY_URI to permission.uri.toString(),
                    KEY_DISPLAY_NAME to DocumentTreeOps(appContext, permission.uri).rootDisplayName(),
                    KEY_WRITABLE to permission.isWritePermission
                )
            }

    private fun externalFilesDirs(appContext: Context): List<Map<String, Any>> {
        val storageManager = appContext.getSystemService(Context.STORAGE_SERVICE) as? StorageManager
            ?: throw StorageAccessFailure(ErrorCode.UNSUPPORTED, "StorageManager service unavailable")
        return appContext.getExternalFilesDirs(null)
            .filterNotNull()
            .filter { Environment.getExternalStorageState(it) == Environment.MEDIA_MOUNTED }
            .map { dir ->
                val volume = storageManager.getStorageVolume(dir)
                    ?: throw StorageAccessFailure(
                        ErrorCode.IO,
                        "StorageManager has no volume for ${dir.absolutePath}"
                    )
                val volumeDesc = volume.getDescription(appContext)
                val label = if (volume.isRemovable) {
                    "SD Card ($volumeDesc)"
                } else {
                    "App External Storage (Android/data)"
                }
                mapOf(
                    KEY_PATH to dir.absolutePath,
                    KEY_DISPLAY_NAME to label,
                    KEY_REMOVABLE to volume.isRemovable
                )
            }
    }

    private fun releaseTree(appContext: Context, uriString: String) {
        val uri = Uri.parse(uriString)
        val permission = appContext.contentResolver.persistedUriPermissions.firstOrNull { it.uri == uri }
            ?: throw StorageAccessFailure(ErrorCode.NOT_FOUND, "no persisted permission for $uriString")
        var flags = 0
        if (permission.isReadPermission) flags = flags or Intent.FLAG_GRANT_READ_URI_PERMISSION
        if (permission.isWritePermission) flags = flags or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
        appContext.contentResolver.releasePersistableUriPermission(uri, flags)
    }

    // ------------------------------------------------------------------
    // Plumbing
    // ------------------------------------------------------------------

    private fun runIo(result: MethodChannel.Result, block: () -> Any?) {
        ioExecutor.execute {
            val outcome: Outcome = try {
                Outcome.Ok(block())
            } catch (err: StorageAccessFailure) {
                Outcome.Failed(err.code, err.message ?: err.code)
            } catch (err: SecurityException) {
                Outcome.Failed(ErrorCode.PERMISSION_DENIED, err.message ?: "permission denied")
            } catch (err: FileNotFoundException) {
                Outcome.Failed(ErrorCode.NOT_FOUND, err.message ?: "not found")
            } catch (err: IOException) {
                Outcome.Failed(ErrorCode.IO, err.message ?: "I/O error")
            } catch (err: IllegalArgumentException) {
                Outcome.Failed(ErrorCode.INVALID_ARGUMENT, err.message ?: "invalid argument")
            } catch (err: UnsupportedOperationException) {
                Outcome.Failed(ErrorCode.UNSUPPORTED, err.message ?: "unsupported by document provider")
            }
            mainHandler.post {
                when (outcome) {
                    is Outcome.Ok -> result.success(outcome.value)
                    is Outcome.Failed -> result.error(outcome.code, outcome.message, null)
                }
            }
        }
    }

    private sealed class Outcome {
        class Ok(val value: Any?) : Outcome()
        class Failed(val code: String, val message: String) : Outcome()
    }

    private fun requireString(call: MethodCall, key: String): String =
        call.argument<String>(key)
            ?: throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "missing string argument '$key'")

    private fun requireLong(call: MethodCall, key: String): Long =
        call.argument<Number>(key)?.toLong()
            ?: throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "missing integer argument '$key'")

    private fun requireTreeUri(call: MethodCall): Uri {
        val uri = Uri.parse(requireString(call, ARG_TREE_URI))
        if (!DocumentsContract.isTreeUri(uri)) {
            throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "'$uri' is not a document tree URI")
        }
        return uri
    }

    companion object {
        const val CHANNEL_NAME = "com.ferrislm.app/storage_access"
        private const val REQUEST_CODE_OPEN_TREE = 0x5AF1

        private const val METHOD_CAPABILITIES = "capabilities"
        private const val METHOD_PICK_FOLDER = "pickFolder"
        private const val METHOD_PERSISTED_TREE_URIS = "persistedTreeUris"
        private const val METHOD_EXTERNAL_FILES_DIRS = "externalFilesDirs"
        private const val METHOD_RELEASE_TREE = "releaseTree"
        private const val METHOD_TREE_LIST = "treeList"
        private const val METHOD_TREE_READ = "treeRead"
        private const val METHOD_TREE_WRITE = "treeWrite"
        private const val METHOD_TREE_DELETE = "treeDelete"
        private const val METHOD_TREE_MKDIR = "treeMkdir"

        private const val ARG_URI = "uri"
        private const val ARG_TREE_URI = "treeUri"
        private const val ARG_REL_PATH = "relPath"
        private const val ARG_MAX_BYTES = "maxBytes"
        private const val ARG_TEXT = "text"

        private const val KEY_CAN_PICK_FOLDER = "canPickFolder"
        private const val KEY_SUPPORTS_DOCUMENT_TREES = "supportsDocumentTrees"
        private const val KEY_SUPPORTS_EXTERNAL_FILES_DIRS = "supportsExternalFilesDirs"
        private const val KEY_ACCESS = "access"
        private const val KEY_PATH_OR_URI = "pathOrUri"
        private const val KEY_DISPLAY_NAME = "displayName"
        private const val KEY_WRITABLE = "writable"
        private const val KEY_URI = "uri"
        private const val KEY_PATH = "path"
        private const val KEY_REMOVABLE = "removable"

        private const val ACCESS_PLATFORM_DOCUMENT_TREE = "platform_document_tree"
    }
}

/** Error codes shared with `StorageAccessErrorCode` on the Dart side. */
internal object ErrorCode {
    const val PERMISSION_DENIED = "permission_denied"
    const val NOT_FOUND = "not_found"
    const val NOT_A_DIRECTORY = "not_a_directory"
    const val NOT_A_FILE = "not_a_file"
    const val ALREADY_EXISTS = "already_exists"
    const val IO = "io"
    const val INVALID_ARGUMENT = "invalid_argument"
    const val UNSUPPORTED = "unsupported"
    const val ACTIVITY_UNAVAILABLE = "activity_unavailable"
}

/** Typed failure carrying a wire error code. */
internal class StorageAccessFailure(val code: String, message: String) : Exception(message)

/** A resolved SAF document with the columns the browser needs. */
internal data class DocumentInfo(
    val documentId: String,
    val name: String,
    val mime: String,
    val sizeBytes: Long,
    val lastModifiedMs: Long
) {
    val isDirectory: Boolean get() = mime == DocumentsContract.Document.MIME_TYPE_DIR
}

/**
 * `DocumentsContract` operations scoped to one persisted tree URI.
 *
 * Relative paths are resolved segment by segment from the tree root by display
 * name; `.`/`..`/empty segments are rejected so a path can never leave the tree.
 */
internal class DocumentTreeOps(private val context: Context, private val treeUri: Uri) {

    private val resolver = context.contentResolver
    private val rootDocumentId: String = DocumentsContract.getTreeDocumentId(treeUri)

    fun rootDisplayName(): String {
        val info = queryDocument(rootDocumentId)
            ?: throw StorageAccessFailure(ErrorCode.NOT_FOUND, "tree root document missing for $treeUri")
        return info.name
    }

    fun list(relPath: String): List<Map<String, Any?>> {
        val segments = splitRelPath(relPath)
        val dir = resolvePath(segments)
        if (!dir.isDirectory) {
            throw StorageAccessFailure(ErrorCode.NOT_A_DIRECTORY, "'$relPath' is not a directory")
        }
        return children(dir.documentId)
            .sortedWith(compareBy<DocumentInfo>({ !it.isDirectory }, { it.name.lowercase() }))
            .map { it.toEntryMap(joinRelPath(segments, it.name)) }
    }

    fun read(relPath: String, maxBytes: Long): Map<String, Any?> {
        if (maxBytes <= 0L) {
            throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "maxBytes must be positive, got $maxBytes")
        }
        val doc = resolvePath(splitRelPath(relPath))
        if (doc.isDirectory) {
            throw StorageAccessFailure(ErrorCode.NOT_A_FILE, "'$relPath' is a directory")
        }
        val stream = resolver.openInputStream(documentUri(doc.documentId))
            ?: throw StorageAccessFailure(ErrorCode.IO, "provider returned no stream for '$relPath'")
        val (bytes, truncated) = stream.use { readCapped(it, maxBytes) }
        val text = decodeUtf8Strict(bytes)
        return mapOf(
            KEY_TEXT to text,
            KEY_BYTES_BASE64 to if (text == null) Base64.encodeToString(bytes, Base64.NO_WRAP) else null,
            KEY_TRUNCATED to truncated,
            KEY_MIME to doc.mime
        )
    }

    fun write(relPath: String, text: String): Map<String, Any?> {
        val segments = splitRelPath(relPath)
        if (segments.isEmpty()) {
            throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "cannot write to the tree root")
        }
        val parentSegments = segments.dropLast(1)
        val name = segments.last()
        val parent = resolvePath(parentSegments)
        if (!parent.isDirectory) {
            throw StorageAccessFailure(ErrorCode.NOT_A_DIRECTORY, "parent of '$relPath' is not a directory")
        }
        val existing = children(parent.documentId).firstOrNull { it.name == name }
        val targetId = when {
            existing == null -> {
                val created = DocumentsContract.createDocument(
                    resolver,
                    documentUri(parent.documentId),
                    mimeForName(name),
                    name
                ) ?: throw StorageAccessFailure(ErrorCode.IO, "provider refused to create '$relPath'")
                DocumentsContract.getDocumentId(created)
            }
            existing.isDirectory -> throw StorageAccessFailure(ErrorCode.NOT_A_FILE, "'$relPath' is a directory")
            else -> existing.documentId
        }
        val output = resolver.openOutputStream(documentUri(targetId), OUTPUT_MODE_TRUNCATE)
            ?: throw StorageAccessFailure(ErrorCode.IO, "provider returned no output stream for '$relPath'")
        output.use { it.write(text.toByteArray(StandardCharsets.UTF_8)) }
        val written = queryDocument(targetId)
            ?: throw StorageAccessFailure(ErrorCode.IO, "document vanished after write: '$relPath'")
        return written.toEntryMap(joinRelPath(parentSegments, written.name))
    }

    fun delete(relPath: String) {
        val segments = splitRelPath(relPath)
        if (segments.isEmpty()) {
            throw StorageAccessFailure(ErrorCode.INVALID_ARGUMENT, "cannot delete the tree root")
        }
        val doc = resolvePath(segments)
        if (!DocumentsContract.deleteDocument(resolver, documentUri(doc.documentId))) {
            throw StorageAccessFailure(ErrorCode.IO, "provider refused to delete '$relPath'")
        }
    }

    fun mkdir(relPath: String): Map<String, Any?> {
        val segments = splitRelPath(relPath)
        if (segments.isEmpty()) {
            throw StorageAccessFailure(ErrorCode.ALREADY_EXISTS, "tree root already exists")
        }
        val parent = resolvePath(segments.dropLast(1))
        if (!parent.isDirectory) {
            throw StorageAccessFailure(ErrorCode.NOT_A_DIRECTORY, "parent of '$relPath' is not a directory")
        }
        val name = segments.last()
        if (children(parent.documentId).any { it.name == name }) {
            throw StorageAccessFailure(ErrorCode.ALREADY_EXISTS, "'$relPath' already exists")
        }
        val created = DocumentsContract.createDocument(
            resolver,
            documentUri(parent.documentId),
            DocumentsContract.Document.MIME_TYPE_DIR,
            name
        ) ?: throw StorageAccessFailure(ErrorCode.IO, "provider refused to create directory '$relPath'")
        val info = queryDocument(DocumentsContract.getDocumentId(created))
            ?: throw StorageAccessFailure(ErrorCode.IO, "directory vanished after creation: '$relPath'")
        return info.toEntryMap(relPath)
    }

    // ------------------------------------------------------------------
    // Resolution helpers
    // ------------------------------------------------------------------

    private fun resolvePath(segments: List<String>): DocumentInfo {
        var current = queryDocument(rootDocumentId)
            ?: throw StorageAccessFailure(ErrorCode.NOT_FOUND, "tree root document missing for $treeUri")
        for (segment in segments) {
            if (!current.isDirectory) {
                throw StorageAccessFailure(ErrorCode.NOT_A_DIRECTORY, "'${current.name}' is not a directory")
            }
            current = children(current.documentId).firstOrNull { it.name == segment }
                ?: throw StorageAccessFailure(ErrorCode.NOT_FOUND, "no entry named '$segment'")
        }
        return current
    }

    private fun documentUri(documentId: String): Uri =
        DocumentsContract.buildDocumentUriUsingTree(treeUri, documentId)

    private fun queryDocument(documentId: String): DocumentInfo? =
        resolver.query(documentUri(documentId), PROJECTION, null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) readInfo(cursor) else null
        }

    private fun children(documentId: String): List<DocumentInfo> {
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, documentId)
        val cursor = resolver.query(childrenUri, PROJECTION, null, null, null)
            ?: throw StorageAccessFailure(ErrorCode.IO, "provider returned no cursor for children of $documentId")
        return cursor.use {
            val out = ArrayList<DocumentInfo>(it.count)
            while (it.moveToNext()) out.add(readInfo(it))
            out
        }
    }

    private fun readInfo(cursor: android.database.Cursor): DocumentInfo {
        val mimeIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE)
        val sizeIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_SIZE)
        val modifiedIndex = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_LAST_MODIFIED)
        return DocumentInfo(
            documentId = cursor.getString(cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)),
            name = cursor.getString(cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)),
            mime = if (cursor.isNull(mimeIndex)) MIME_OCTET_STREAM else cursor.getString(mimeIndex),
            sizeBytes = if (cursor.isNull(sizeIndex)) 0L else cursor.getLong(sizeIndex),
            lastModifiedMs = if (cursor.isNull(modifiedIndex)) 0L else cursor.getLong(modifiedIndex)
        )
    }

    private fun DocumentInfo.toEntryMap(relPath: String): Map<String, Any?> = mapOf(
        KEY_NAME to name,
        KEY_REL_PATH to relPath,
        KEY_IS_DIR to isDirectory,
        KEY_SIZE_BYTES to if (isDirectory) 0L else sizeBytes,
        KEY_MODIFIED_AT_MS to if (lastModifiedMs > 0L) lastModifiedMs else null,
        KEY_MIME to mime
    )

    private fun splitRelPath(relPath: String): List<String> {
        if (relPath.isEmpty() || relPath == PATH_CURRENT) return emptyList()
        val segments = relPath.split(PATH_SEPARATOR)
        for (segment in segments) {
            if (segment.isEmpty() || segment == PATH_CURRENT || segment == PATH_PARENT) {
                throw StorageAccessFailure(
                    ErrorCode.INVALID_ARGUMENT,
                    "relative path '$relPath' contains an empty, '.', or '..' segment"
                )
            }
        }
        return segments
    }

    private fun joinRelPath(parent: List<String>, name: String): String =
        if (parent.isEmpty()) name else parent.joinToString(PATH_SEPARATOR) + PATH_SEPARATOR + name

    private fun readCapped(stream: InputStream, maxBytes: Long): Pair<ByteArray, Boolean> {
        val cap = if (maxBytes > Int.MAX_VALUE.toLong()) Int.MAX_VALUE else maxBytes.toInt()
        val buffer = java.io.ByteArrayOutputStream()
        val chunk = ByteArray(READ_CHUNK_BYTES)
        var total = 0
        while (total < cap) {
            val want = minOf(chunk.size, cap - total)
            val read = stream.read(chunk, 0, want)
            if (read < 0) break
            buffer.write(chunk, 0, read)
            total += read
        }
        val truncated = total >= cap && stream.read() >= 0
        return Pair(buffer.toByteArray(), truncated)
    }

    private fun decodeUtf8Strict(bytes: ByteArray): String? {
        val decoder = StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
        return try {
            decoder.decode(ByteBuffer.wrap(bytes)).toString()
        } catch (err: CharacterCodingException) {
            null
        }
    }

    private fun mimeForName(name: String): String {
        val extension = name.substringAfterLast('.', "")
        if (extension.isEmpty()) return MIME_OCTET_STREAM
        return android.webkit.MimeTypeMap.getSingleton()
            .getMimeTypeFromExtension(extension.lowercase())
            ?: MIME_OCTET_STREAM
    }

    private companion object {
        const val OUTPUT_MODE_TRUNCATE = "wt"
        const val PATH_SEPARATOR = "/"
        const val PATH_CURRENT = "."
        const val PATH_PARENT = ".."
        const val READ_CHUNK_BYTES = 64 * 1024
        const val MIME_OCTET_STREAM = "application/octet-stream"

        const val KEY_NAME = "name"
        const val KEY_REL_PATH = "relPath"
        const val KEY_IS_DIR = "isDir"
        const val KEY_SIZE_BYTES = "sizeBytes"
        const val KEY_MODIFIED_AT_MS = "modifiedAtMs"
        const val KEY_MIME = "mime"
        const val KEY_TEXT = "text"
        const val KEY_BYTES_BASE64 = "bytesBase64"
        const val KEY_TRUNCATED = "truncated"

        val PROJECTION = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
            DocumentsContract.Document.COLUMN_SIZE,
            DocumentsContract.Document.COLUMN_LAST_MODIFIED
        )
    }
}
