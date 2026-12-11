package com.ferrislm.app.bridge

import android.app.Activity
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.os.Process
import android.os.SystemClock
import android.provider.OpenableColumns
import android.system.Os
import android.system.OsConstants
import android.system.StructStat
import android.util.Log
import android.webkit.MimeTypeMap
import com.ferrislm.app.receiver.FerrislmBroadcastReceivers
import java.io.Closeable
import java.io.File
import java.io.FileDescriptor
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicReference

/**
 * Extracts and materializes inbound Android `ACTION_SEND` / `ACTION_SEND_MULTIPLE` stream and
 * `ClipData` URIs into bounded cache files off the main thread while enforcing symlink, special-file,
 * UID/provider ownership, private-directory containment, and per-stream timeout guards.
 */
object ShareIntentFileHelper {
    private const val LOG_TAG = "ShareIntentFileHelper"
    const val MAX_SHARED_FILES = 10
    const val MAX_SHARED_FILE_BYTES = 25L * 1024L * 1024L
    const val DEFAULT_STREAM_TIMEOUT_MS = 10_000L
    private const val COPY_BUFFER_BYTES = 64 * 1024
    private const val MAX_SANITIZED_NAME_CHARS = 96
    private const val SHARE_CACHE_SUBDIR = "shared_intake"
    private const val FALLBACK_FILE_PREFIX = "shared_item_"
    private const val STREAM_WORKER_THREAD_NAME = "FerrislmShareStreamCopy"
    private const val OPEN_MODE_READ = "r"
    private const val ZERO_PROVIDER_FLAGS = 0L
    private const val SCHEME_CONTENT = "content"
    private const val SCHEME_FILE = "file"
    private const val SCHEME_HTTP = "http"
    private const val SCHEME_HTTPS = "https"
    private const val PROC_SELF_FD_PREFIX = "/proc/self/fd/"
    private const val DELETED_FD_SUFFIX = " (deleted)"
    private const val BLOCKED_PROC_DIR = "/proc"
    private const val BLOCKED_SYS_DIR = "/sys"
    private const val BLOCKED_DEV_DIR = "/dev"
    private const val BLOCKED_DATA_DATA_PREFIX = "/data/data/"
    private const val BLOCKED_DATA_USER_DIR = "/data/user/"
    private const val BLOCKED_DATA_USER_DE_DIR = "/data/user_de/"

    private val streamCopyExecutor: ExecutorService =
        Executors.newCachedThreadPool { runnable ->
            Thread(runnable, STREAM_WORKER_THREAD_NAME).apply { isDaemon = true }
        }

    private class ActiveStreamResources {
        private val activeCloseable = AtomicReference<Closeable?>(null)
        private val partialOutputFile = AtomicReference<File?>(null)

        fun attachCloseable(resource: Closeable) {
            activeCloseable.set(resource)
        }

        fun attachOutputFile(file: File) {
            partialOutputFile.set(file)
        }

        fun abortAndCleanup() {
            val closeable = activeCloseable.getAndSet(null)
            if (closeable != null) {
                try {
                    closeable.close()
                } catch (err: Exception) {
                    Log.d(LOG_TAG, "Stream abort close note: ${err.message}")
                }
            }
            val partial = partialOutputFile.getAndSet(null)
            if (partial != null) {
                deleteIfExists(partial)
            }
        }
    }

    fun extractSharedPaths(
        context: Context,
        intent: Intent,
        perStreamTimeoutMs: Long = DEFAULT_STREAM_TIMEOUT_MS
    ): List<String> {
        val candidateUris = collectCandidateUris(intent)
        if (candidateUris.isEmpty()) {
            return emptyList()
        }
        val cacheDir = File(context.cacheDir, SHARE_CACHE_SUBDIR)
        if (!cacheDir.exists() && !cacheDir.mkdirs()) {
            Log.w(LOG_TAG, "Unable to create share intake cache directory: ${cacheDir.absolutePath}")
            return emptyList()
        }
        val resolvedPaths = ArrayList<String>(candidateUris.size)
        for ((index, uri) in candidateUris.withIndex()) {
            if (resolvedPaths.size >= MAX_SHARED_FILES) {
                break
            }
            val materialized = materializeSingleUriWithTimeout(
                context = context,
                cacheDir = cacheDir,
                uri = uri,
                index = index,
                timeoutMs = perStreamTimeoutMs
            )
            if (materialized != null) {
                resolvedPaths.add(materialized)
            }
        }
        return resolvedPaths
    }

    private fun materializeSingleUriWithTimeout(
        context: Context,
        cacheDir: File,
        uri: Uri,
        index: Int,
        timeoutMs: Long
    ): String? {
        val scheme = uri.scheme?.lowercase(Locale.US) ?: ""
        if (scheme == SCHEME_HTTP || scheme == SCHEME_HTTPS) {
            return uri.toString()
        }
        val boundedTimeoutMs = if (timeoutMs > 0L) timeoutMs else DEFAULT_STREAM_TIMEOUT_MS
        val resources = ActiveStreamResources()
        val deadlineElapsedMs = SystemClock.elapsedRealtime() + boundedTimeoutMs
        val future = streamCopyExecutor.submit(
            Callable<String?> {
                materializeLocalOrContentUri(
                    context = context,
                    cacheDir = cacheDir,
                    uri = uri,
                    scheme = scheme,
                    index = index,
                    deadlineElapsedMs = deadlineElapsedMs,
                    resources = resources
                )
            }
        )
        var outcome: String? = null
        try {
            outcome = future.get(boundedTimeoutMs, TimeUnit.MILLISECONDS)
        } catch (err: TimeoutException) {
            future.cancel(true)
            resources.abortAndCleanup()
            Log.w(LOG_TAG, "Timed out after ${boundedTimeoutMs}ms copying shared URI $uri (${err.message})")
        } catch (err: Exception) {
            future.cancel(true)
            resources.abortAndCleanup()
            Log.w(LOG_TAG, "Failed materializing shared URI $uri: ${err.message}")
        }
        return outcome
    }

    private fun collectCandidateUris(intent: Intent): List<Uri> {
        val seen = LinkedHashSet<Uri>()
        when (intent.action) {
            Intent.ACTION_SEND -> {
                extractSingleStreamUri(intent)?.let { seen.add(it) }
            }
            Intent.ACTION_SEND_MULTIPLE -> {
                for (uri in extractMultipleStreamUris(intent)) {
                    if (seen.size >= MAX_SHARED_FILES) {
                        break
                    }
                    seen.add(uri)
                }
            }
        }
        val clip = intent.clipData
        if (clip != null) {
            for (i in 0 until clip.itemCount) {
                if (seen.size >= MAX_SHARED_FILES) {
                    break
                }
                val itemUri = clip.getItemAt(i)?.uri
                if (itemUri != null) {
                    seen.add(itemUri)
                }
            }
        }
        return seen.toList()
    }

    @Suppress("DEPRECATION")
    private fun extractSingleStreamUri(intent: Intent): Uri? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            intent.getParcelableExtra(Intent.EXTRA_STREAM)
        }
    }

    @Suppress("DEPRECATION")
    private fun extractMultipleStreamUris(intent: Intent): List<Uri> {
        val list = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM)
        }
        return list?.filterNotNull() ?: emptyList()
    }

    private fun materializeLocalOrContentUri(
        context: Context,
        cacheDir: File,
        uri: Uri,
        scheme: String,
        index: Int,
        deadlineElapsedMs: Long,
        resources: ActiveStreamResources
    ): String? {
        return when (scheme) {
            SCHEME_CONTENT -> copyContentUriToCache(
                context = context,
                cacheDir = cacheDir,
                uri = uri,
                index = index,
                deadlineElapsedMs = deadlineElapsedMs,
                resources = resources
            )
            SCHEME_FILE -> copySafeFileUriToCache(
                context = context,
                cacheDir = cacheDir,
                uri = uri,
                index = index,
                deadlineElapsedMs = deadlineElapsedMs,
                resources = resources
            )
            else -> {
                Log.w(LOG_TAG, "Skipping unsupported shared URI scheme '$scheme': $uri")
                null
            }
        }
    }

    private fun isSelfOwnedContentAuthority(context: Context, authority: String): Boolean {
        val trimmed = authority.trim()
        if (trimmed.isEmpty()) {
            return true
        }
        val pkgLower = context.packageName.lowercase(Locale.US)
        if (trimmed.lowercase(Locale.US).startsWith(pkgLower)) {
            return true
        }
        val providerInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.packageManager.resolveContentProvider(
                trimmed,
                PackageManager.ComponentInfoFlags.of(ZERO_PROVIDER_FLAGS)
            )
        } else {
            @Suppress("DEPRECATION")
            context.packageManager.resolveContentProvider(trimmed, 0)
        }
        return providerInfo?.applicationInfo?.uid == Process.myUid()
    }

    private fun copyContentUriToCache(
        context: Context,
        cacheDir: File,
        uri: Uri,
        index: Int,
        deadlineElapsedMs: Long,
        resources: ActiveStreamResources
    ): String? {
        val authority = uri.authority ?: ""
        if (isSelfOwnedContentAuthority(context, authority)) {
            Log.w(LOG_TAG, "Rejected self-owned or missing-authority content URI: $uri")
            return null
        }
        val resolver = context.contentResolver
        val fileName = resolveSafeDisplayName(resolver, uri, index)
        val outFile = buildUniqueCacheFile(cacheDir, fileName)
        resources.attachOutputFile(outFile)
        var copiedPath: String? = null
        try {
            val afd = resolver.openAssetFileDescriptor(uri, OPEN_MODE_READ)
            if (afd == null) {
                Log.w(LOG_TAG, "ContentResolver returned null AssetFileDescriptor for $uri")
                return null
            }
            resources.attachCloseable(afd)
            afd.use { descriptor ->
                val st = Os.fstat(descriptor.fileDescriptor)
                if (st.st_uid == Process.myUid()) {
                    Log.w(LOG_TAG, "Rejected self-UID file descriptor from content URI: $uri")
                    return null
                }
                if (OsConstants.S_ISCHR(st.st_mode) ||
                    OsConstants.S_ISBLK(st.st_mode) ||
                    OsConstants.S_ISSOCK(st.st_mode)
                ) {
                    Log.w(LOG_TAG, "Rejected special device/socket descriptor from content URI: $uri")
                    return null
                }
                val declaredLen = descriptor.declaredLength
                if (declaredLen > MAX_SHARED_FILE_BYTES) {
                    Log.w(LOG_TAG, "Rejected oversized content URI ($declaredLen bytes): $uri")
                    return null
                }
                descriptor.createInputStream().use { input ->
                    copiedPath = copyBoundedStreamToFile(input, outFile, deadlineElapsedMs)
                }
            }
        } catch (err: Exception) {
            deleteIfExists(outFile)
            Log.w(LOG_TAG, "Failed copying shared content URI $uri: ${err.message}")
        }
        if (copiedPath == null) {
            deleteIfExists(outFile)
        }
        return copiedPath
    }

    private fun closeRawFdQuietly(fd: FileDescriptor) {
        try {
            if (fd.valid()) {
                Os.close(fd)
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Raw FileDescriptor close note: ${err.message}")
        }
    }

    private fun isVerifiedSharedCacheFile(
        st: StructStat,
        fdRealPath: String,
        sharedCacheCanonical: String
    ): Boolean {
        val cachePrefix = "$sharedCacheCanonical${File.separator}"
        if (!fdRealPath.startsWith(cachePrefix) || fdRealPath.endsWith(DELETED_FD_SUFFIX)) {
            return false
        }
        var sameInode = false
        try {
            val linkStat = Os.lstat(fdRealPath)
            sameInode = (linkStat.st_dev == st.st_dev && linkStat.st_ino == st.st_ino)
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Failed verifying shared cache inode for $fdRealPath: ${err.message}")
        }
        return sameInode
    }

    private fun isPathAtOrInsideDir(candidatePath: String, dirPath: String?): Boolean {
        if (dirPath.isNullOrBlank()) {
            return false
        }
        val trimmed = dirPath.trimEnd(File.separatorChar)
        if (trimmed.isEmpty()) {
            return false
        }
        return BridgeWireProtocol.isPathAtOrInsideNormalizedRoot(candidatePath, trimmed)
    }

    private fun isBlockedFdTargetPath(context: Context, fdRealPath: String): Boolean {
        if (fdRealPath.endsWith(DELETED_FD_SUFFIX) ||
            isPathAtOrInsideDir(fdRealPath, BLOCKED_PROC_DIR) ||
            isPathAtOrInsideDir(fdRealPath, BLOCKED_SYS_DIR) ||
            isPathAtOrInsideDir(fdRealPath, BLOCKED_DEV_DIR) ||
            isPathAtOrInsideDir(fdRealPath, "$BLOCKED_DATA_DATA_PREFIX${context.packageName}") ||
            isPathAtOrInsideDir(fdRealPath, BLOCKED_DATA_USER_DIR) ||
            isPathAtOrInsideDir(fdRealPath, BLOCKED_DATA_USER_DE_DIR)
        ) {
            return true
        }
        val appDataRaw = context.applicationInfo.dataDir
        val appDataCanonical = tryCanonicalPath(appDataRaw)
        val deDataRaw = context.createDeviceProtectedStorageContext().dataDir?.absolutePath
        val deDataCanonical = tryCanonicalPath(deDataRaw)
        val extFilesDir = context.getExternalFilesDir(null)
        val extFilesRaw = extFilesDir?.absolutePath
        val extFilesCanonical = tryCanonicalPath(extFilesRaw)
        return isPathAtOrInsideDir(fdRealPath, appDataRaw) ||
            isPathAtOrInsideDir(fdRealPath, appDataCanonical) ||
            isPathAtOrInsideDir(fdRealPath, deDataRaw) ||
            isPathAtOrInsideDir(fdRealPath, deDataCanonical) ||
            isPathAtOrInsideDir(fdRealPath, extFilesRaw) ||
            isPathAtOrInsideDir(fdRealPath, extFilesCanonical)
    }

    private fun tryCanonicalPath(rawPath: String?): String? {
        if (rawPath.isNullOrBlank()) {
            return null
        }
        var resolved: String? = null
        try {
            resolved = File(rawPath).canonicalPath
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Canonical path lookup note for $rawPath: ${err.message}")
        }
        return resolved
    }

    private fun copySafeFileUriToCache(
        context: Context,
        cacheDir: File,
        uri: Uri,
        index: Int,
        deadlineElapsedMs: Long,
        resources: ActiveStreamResources
    ): String? {
        val rawPath = uri.path ?: return null
        var outFile: File? = null
        var copiedPath: String? = null
        try {
            val openFlags = OsConstants.O_RDONLY or OsConstants.O_NOFOLLOW or OsConstants.O_NONBLOCK
            val rawFd = Os.open(rawPath, openFlags, 0)
            val pfd: ParcelFileDescriptor
            try {
                pfd = ParcelFileDescriptor.dup(rawFd)
            } finally {
                closeRawFdQuietly(rawFd)
            }
            resources.attachCloseable(pfd)
            var transferredToAutoClose = false
            try {
                val st = Os.fstat(pfd.fileDescriptor)
                if (!OsConstants.S_ISREG(st.st_mode) ||
                    st.st_size < 0L ||
                    st.st_size > MAX_SHARED_FILE_BYTES
                ) {
                    Log.w(LOG_TAG, "Rejected non-regular or oversized file:// descriptor: $uri")
                    return null
                }
                val fdInt = pfd.fd
                val fdRealPath = Os.readlink("$PROC_SELF_FD_PREFIX$fdInt")
                val sharedCacheCanonical = cacheDir.canonicalPath
                val insideSharedCache = isVerifiedSharedCacheFile(
                    st = st,
                    fdRealPath = fdRealPath,
                    sharedCacheCanonical = sharedCacheCanonical
                )
                if (st.st_uid == Process.myUid() && !insideSharedCache) {
                    Log.w(LOG_TAG, "Rejected self-UID file:// share outside intake cache: $fdRealPath")
                    return null
                }
                if (!insideSharedCache && isBlockedFdTargetPath(context, fdRealPath)) {
                    Log.w(LOG_TAG, "Rejected unsafe file:// share target path: $fdRealPath")
                    return null
                }
                val safeName = sanitizeFileName(File(fdRealPath).name, index, null)
                val targetFile = buildUniqueCacheFile(cacheDir, safeName)
                outFile = targetFile
                resources.attachOutputFile(targetFile)
                transferredToAutoClose = true
                ParcelFileDescriptor.AutoCloseInputStream(pfd).use { input ->
                    copiedPath = copyBoundedStreamToFile(input, targetFile, deadlineElapsedMs)
                }
            } finally {
                if (!transferredToAutoClose) {
                    pfd.close()
                }
            }
        } catch (err: Exception) {
            if (outFile != null) {
                deleteIfExists(outFile)
            }
            Log.w(LOG_TAG, "Failed copying shared file URI $uri: ${err.message}")
        }
        if (copiedPath == null && outFile != null) {
            deleteIfExists(outFile)
        }
        return copiedPath
    }

    private fun deleteIfExists(file: File) {
        if (file.exists() && !file.delete()) {
            Log.w(LOG_TAG, "Failed deleting partial shared intake cache file: ${file.absolutePath}")
        }
    }

    private fun copyBoundedStreamToFile(
        input: InputStream,
        outFile: File,
        deadlineElapsedMs: Long
    ): String? {
        var totalBytes = 0L
        val buffer = ByteArray(COPY_BUFFER_BYTES)
        FileOutputStream(outFile).use { output ->
            while (true) {
                if (Thread.currentThread().isInterrupted ||
                    SystemClock.elapsedRealtime() > deadlineElapsedMs
                ) {
                    throw IOException("Shared stream copy exceeded wall-clock timeout")
                }
                val read = input.read(buffer)
                if (read < 0) {
                    break
                }
                totalBytes += read
                if (totalBytes > MAX_SHARED_FILE_BYTES) {
                    output.close()
                    deleteIfExists(outFile)
                    Log.w(
                        LOG_TAG,
                        "Aborted shared stream exceeding $MAX_SHARED_FILE_BYTES bytes: ${outFile.name}"
                    )
                    return null
                }
                if (read > 0) {
                    output.write(buffer, 0, read)
                }
            }
        }
        return outFile.absolutePath
    }

    private fun resolveSafeDisplayName(
        resolver: ContentResolver,
        uri: Uri,
        index: Int
    ): String {
        var queriedName: String? = null
        try {
            resolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME),
                null,
                null,
                null
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val colIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (colIdx >= 0 && !cursor.isNull(colIdx)) {
                        queriedName = cursor.getString(colIdx)
                    }
                }
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "DISPLAY_NAME query note for $uri: ${err.message}")
        }
        val rawCandidate = queriedName?.takeIf { it.isNotBlank() } ?: uri.lastPathSegment
        var mimeType: String? = null
        try {
            mimeType = resolver.getType(uri)
        } catch (err: Exception) {
            Log.d(LOG_TAG, "getType lookup note for $uri: ${err.message}")
        }
        val fallbackExt = if (mimeType != null) {
            MimeTypeMap.getSingleton().getExtensionFromMimeType(mimeType)
        } else {
            null
        }
        return sanitizeFileName(rawCandidate, index, fallbackExt)
    }

    private fun sanitizeFileName(
        rawName: String?,
        index: Int,
        fallbackExt: String?
    ): String {
        val cleaned = (rawName ?: "")
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .replace("..", "_")
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('_', '.')
            .take(MAX_SANITIZED_NAME_CHARS)
        val base = cleaned.ifEmpty { "$FALLBACK_FILE_PREFIX$index" }
        if (base.contains('.') || fallbackExt.isNullOrBlank()) {
            return base
        }
        val safeExt = fallbackExt.lowercase(Locale.US).replace(Regex("[^a-z0-9]"), "")
        return if (safeExt.isNotEmpty()) "$base.$safeExt" else base
    }

    private fun buildUniqueCacheFile(cacheDir: File, safeName: String): File {
        val token = UUID.randomUUID().toString().substring(0, 8)
        return File(cacheDir, "${token}_$safeName")
    }

    fun buildActivityAiIntentPayload(
        activity: Activity,
        intent: Intent,
        nextIntentId: () -> String,
        perStreamTimeoutMs: Long = DEFAULT_STREAM_TIMEOUT_MS
    ): Map<String, Any>? {
        val sourcePackage = activity.callingPackage?.takeIf { it.isNotBlank() } ?: UNKNOWN_SOURCE_PACKAGE
        return buildContextAiIntentPayload(
            context = activity.applicationContext,
            intent = intent,
            sourcePackage = sourcePackage,
            nextIntentId = nextIntentId,
            perStreamTimeoutMs = perStreamTimeoutMs
        )
    }

    fun buildContextAiIntentPayload(
        context: Context,
        intent: Intent,
        sourcePackage: String,
        nextIntentId: () -> String,
        perStreamTimeoutMs: Long = DEFAULT_STREAM_TIMEOUT_MS
    ): Map<String, Any>? {
        val action = intent.action ?: return null
        val kind = when (action) {
            Intent.ACTION_PROCESS_TEXT -> KIND_PROCESS_SELECTED_TEXT
            Intent.ACTION_SEND, Intent.ACTION_SEND_MULTIPLE -> KIND_SHARE_SHEET_PAYLOAD
            Intent.ACTION_ASSIST -> KIND_ASSIST_INVOCATION
            else -> return null
        }
        val selectedText = (intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()
            ?: intent.getStringExtra(Intent.EXTRA_TEXT))?.trim() ?: ""
        val promptExtra = intent.getStringExtra(FerrislmBroadcastReceivers.EXTRA_PROMPT)?.trim() ?: ""
        val instruction = (intent.getStringExtra(FerrislmBroadcastReceivers.EXTRA_INSTRUCTION)
            ?: intent.getStringExtra(Intent.EXTRA_SUBJECT))?.trim() ?: ""
        val maxLen = FerrislmBroadcastReceivers.MAX_PROMPT_LENGTH
        if (selectedText.length > maxLen || instruction.length > maxLen || promptExtra.length > maxLen) {
            Log.w(LOG_TAG, "Rejected inbound activity intent ($action): extra exceeds $maxLen chars")
            return null
        }
        val sharedUris = if (kind == KIND_SHARE_SHEET_PAYLOAD) {
            extractSharedPaths(context, intent, perStreamTimeoutMs)
        } else {
            emptyList()
        }
        val effectiveText = selectedText.ifEmpty { promptExtra }
        if (kind == KIND_SHARE_SHEET_PAYLOAD && effectiveText.isEmpty() && sharedUris.isEmpty()) {
            return null
        }
        val resolvedSource = sourcePackage.trim().ifEmpty { UNKNOWN_SOURCE_PACKAGE }
        return buildAiIntentEnvelope(
            id = nextIntentId(),
            kind = kind,
            sourcePackage = resolvedSource,
            instruction = instruction,
            selectedText = effectiveText,
            sharedUris = sharedUris,
            expectsReply = (action == Intent.ACTION_PROCESS_TEXT)
        )
    }

    fun buildBroadcastAiIntentPayload(
        requestId: String,
        prompt: String,
        instruction: String,
        sourcePackage: String,
        nextIntentId: () -> String
    ): Map<String, Any>? {
        val trimmedPrompt = prompt.trim()
        val trimmedInstruction = instruction.trim().ifEmpty {
            FerrislmBroadcastReceivers.DEFAULT_AUTOMATION_INSTRUCTION
        }
        val maxLen = FerrislmBroadcastReceivers.MAX_PROMPT_LENGTH
        if (trimmedPrompt.isEmpty() || trimmedPrompt.length > maxLen || trimmedInstruction.length > maxLen) {
            Log.w(LOG_TAG, "Rejected broadcast AI intent request_id=$requestId: invalid payload bounds")
            return null
        }
        return buildAiIntentEnvelope(
            id = requestId.trim().ifEmpty { nextIntentId() },
            kind = KIND_AUTOMATION_TRIGGER,
            sourcePackage = sourcePackage.trim().ifEmpty { UNKNOWN_SOURCE_PACKAGE },
            instruction = trimmedInstruction,
            selectedText = trimmedPrompt,
            sharedUris = emptyList(),
            expectsReply = false
        )
    }

    private fun buildAiIntentEnvelope(
        id: String,
        kind: String,
        sourcePackage: String,
        instruction: String,
        selectedText: String,
        sharedUris: List<String>,
        expectsReply: Boolean
    ): Map<String, Any> = mapOf(
        KEY_INTENT_ID to id,
        KEY_KIND to kind,
        KEY_SOURCE_PACKAGE to sourcePackage,
        KEY_INSTRUCTION to instruction,
        KEY_SELECTED_TEXT to selectedText,
        KEY_SHARED_URIS to sharedUris,
        KEY_EXPECTS_REPLY to expectsReply,
        KEY_TAINTED to true
    )

    const val KIND_PROCESS_SELECTED_TEXT = "process_selected_text"
    const val KIND_SHARE_SHEET_PAYLOAD = "share_sheet_payload"
    const val KIND_ASSIST_INVOCATION = "assist_invocation"
    const val KIND_AUTOMATION_TRIGGER = "automation_trigger"
    const val KEY_INTENT_ID = "intent_id"
    const val KEY_KIND = "kind"
    private const val KEY_SOURCE_PACKAGE = "source_package"
    private const val KEY_INSTRUCTION = "instruction"
    private const val KEY_SELECTED_TEXT = "selected_text"
    private const val KEY_SHARED_URIS = "shared_uris"
    private const val KEY_EXPECTS_REPLY = "expects_reply"
    const val KEY_TAINTED = "tainted"
    private const val UNKNOWN_SOURCE_PACKAGE = "unknown"
}
