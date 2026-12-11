package com.ferrislm.app.bridge

import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.ferrislm.app.service.FerrislmForegroundService
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.MalformedURLException
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale

/**
 * WorkManager [CoroutineWorker] streaming model weight shards via HTTP `Range: bytes=<existing>-`
 * into `<dest>.part` with SHA-256 integrity verification and atomic rename (`L168.A.10`).
 */
class FerrislmDownloadWorker(
    appContext: Context,
    workerParams: WorkerParameters
) : CoroutineWorker(appContext, workerParams) {

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        val modelId = inputData.getString(KEY_MODEL_ID) ?: ""
        val downloadUrl = inputData.getString(KEY_DOWNLOAD_URL) ?: ""
        val destinationPath = inputData.getString(KEY_DESTINATION_PATH) ?: ""
        val expectedSha256 = inputData.getString(KEY_EXPECTED_SHA256)?.trim()?.lowercase(Locale.US)

        try {
            if (modelId.isEmpty() || downloadUrl.isEmpty() || destinationPath.isEmpty()) {
                return@withContext Result.failure(
                    Data.Builder()
                        .putString(KEY_ERROR, "model_id, download_url, and destination_path are required")
                        .build()
                )
            }

            tryPromoteWorkerForeground(modelId)

            if (tryNativeFfiDownload(downloadUrl, destinationPath, expectedSha256 ?: "")) {
                val destFile = File(destinationPath)
                val digest = if (destFile.isFile) computeFileSha256Hex(destFile) else ""
                return@withContext Result.success(
                    Data.Builder()
                        .putString(KEY_MODEL_ID, modelId)
                        .putString(KEY_DESTINATION_PATH, destFile.absolutePath)
                        .putString(KEY_SHA256, digest)
                        .putLong(KEY_BYTES_WRITTEN, destFile.length())
                        .build()
                )
            }

            val destFile = File(destinationPath)
            val parentDir = destFile.parentFile
            if (parentDir != null && !parentDir.exists() && !parentDir.mkdirs()) {
                return@withContext Result.failure(
                    Data.Builder()
                        .putString(KEY_ERROR, "Failed creating destination directory: ${parentDir.absolutePath}")
                        .build()
                )
            }
            val partFile = File("${destFile.absolutePath}.part")

            for (attempt in 0..MAX_STALE_PART_RETRIES) {
                val existingBytes = if (attempt == 0 && partFile.isFile) partFile.length() else 0L
                var connection: HttpURLConnection? = null
                try {
                    val url = URL(downloadUrl)
                    val opened = (url.openConnection() as? HttpURLConnection)
                        ?: return@withContext Result.failure(
                            Data.Builder()
                                .putString(KEY_ERROR, "Unsupported non-HTTP URL scheme: $downloadUrl")
                                .build()
                        )
                    connection = opened
                    opened.connectTimeout = CONNECT_TIMEOUT_MS
                    opened.readTimeout = READ_TIMEOUT_MS
                    opened.instanceFollowRedirects = true
                    opened.requestMethod = HTTP_METHOD_GET
                    if (existingBytes > 0L) {
                        opened.setRequestProperty(HEADER_RANGE, "bytes=$existingBytes-")
                    }
                    opened.connect()

                    val status = opened.responseCode
                    var retryFromByteZero = false
                    val appendMode: Boolean = when (status) {
                        HttpURLConnection.HTTP_PARTIAL -> {
                            val contentRangeHeader = opened.getHeaderField(HEADER_CONTENT_RANGE)
                            if (existingBytes <= 0L ||
                                !matchesExpectedRangeStart(contentRangeHeader, existingBytes)
                            ) {
                                Log.w(
                                    TAG,
                                    "HTTP 206 for model=$modelId with mismatched Content-Range " +
                                        "(existingBytes=$existingBytes, contentRange=$contentRangeHeader); " +
                                        "deleting stale .part file"
                                )
                                if (partFile.exists() && !partFile.delete()) {
                                    Log.w(TAG, "Failed deleting mismatched .part file: ${partFile.absolutePath}")
                                }
                                if (existingBytes > 0L && attempt < MAX_STALE_PART_RETRIES) {
                                    retryFromByteZero = true
                                    false
                                } else {
                                    return@withContext Result.failure(
                                        Data.Builder()
                                            .putString(
                                                KEY_ERROR,
                                                "HTTP 206 Content-Range mismatch for $downloadUrl " +
                                                    "(expected start=$existingBytes, Content-Range=$contentRangeHeader)"
                                            )
                                            .build()
                                    )
                                }
                            } else {
                                true
                            }
                        }
                        HttpURLConnection.HTTP_OK -> false
                        HTTP_RANGE_NOT_SATISFIABLE -> {
                            val contentRangeHeader = opened.getHeaderField(HEADER_CONTENT_RANGE)
                            val remoteTotalBytes = parseUnsatisfiedContentRangeTotal(contentRangeHeader)
                            val exactSizeConfirmed = remoteTotalBytes != null &&
                                remoteTotalBytes > 0L &&
                                existingBytes == remoteTotalBytes
                            if (!exactSizeConfirmed) {
                                Log.w(
                                    TAG,
                                    "HTTP 416 for model=$modelId with unconfirmed size " +
                                        "(existingBytes=$existingBytes, contentRange=$contentRangeHeader); " +
                                        "deleting stale .part file"
                                )
                                if (partFile.exists() && !partFile.delete()) {
                                    Log.w(TAG, "Failed deleting stale .part file: ${partFile.absolutePath}")
                                }
                                if (existingBytes > 0L && attempt < MAX_STALE_PART_RETRIES) {
                                    retryFromByteZero = true
                                } else {
                                    return@withContext Result.failure(
                                        Data.Builder()
                                            .putString(
                                                KEY_ERROR,
                                                "HTTP 416 Range Not Satisfiable for $downloadUrl " +
                                                    "(Content-Range=$contentRangeHeader)"
                                            )
                                            .build()
                                    )
                                }
                            }
                            true
                        }
                        in HTTP_SERVER_ERROR_MIN..HTTP_SERVER_ERROR_MAX, HTTP_TOO_MANY_REQUESTS -> {
                            return@withContext Result.retry()
                        }
                        else -> {
                            return@withContext Result.failure(
                                Data.Builder()
                                    .putString(KEY_ERROR, "HTTP status $status for $downloadUrl")
                                    .build()
                            )
                        }
                    }

                    if (retryFromByteZero) {
                        continue
                    }

                    if (status != HTTP_RANGE_NOT_SATISFIABLE) {
                        val contentLen = opened.contentLengthLong
                        val totalExpected = if (appendMode && contentLen > 0L) {
                            existingBytes + contentLen
                        } else {
                            contentLen
                        }
                        var bytesWritten = if (appendMode) existingBytes else 0L
                        var lastProgressEmitMs = 0L
                        val buffer = ByteArray(STREAM_BUFFER_BYTES)

                        opened.inputStream.use { input ->
                            FileOutputStream(partFile, appendMode).use { output ->
                                while (true) {
                                    if (isStopped) {
                                        return@withContext Result.retry()
                                    }
                                    val read = input.read(buffer)
                                    if (read < 0) break
                                    if (read > 0) {
                                        output.write(buffer, 0, read)
                                        bytesWritten += read.toLong()
                                        val nowElapsedMs = SystemClock.elapsedRealtime()
                                        if (lastProgressEmitMs == 0L ||
                                            nowElapsedMs - lastProgressEmitMs >= PROGRESS_EMIT_INTERVAL_MS
                                        ) {
                                            lastProgressEmitMs = nowElapsedMs
                                            setProgressAsync(
                                                Data.Builder()
                                                    .putString(KEY_MODEL_ID, modelId)
                                                    .putLong(KEY_BYTES_WRITTEN, bytesWritten)
                                                    .putLong(KEY_TOTAL_BYTES, totalExpected)
                                                    .build()
                                            )
                                        }
                                    }
                                }
                                output.fd.sync()
                            }
                        }

                        if (bytesWritten > 0L) {
                            setProgressAsync(
                                Data.Builder()
                                    .putString(KEY_MODEL_ID, modelId)
                                    .putLong(KEY_BYTES_WRITTEN, bytesWritten)
                                    .putLong(KEY_TOTAL_BYTES, totalExpected)
                                    .build()
                            )
                        }

                        if (totalExpected > 0L && bytesWritten != totalExpected) {
                            Log.w(
                                TAG,
                                "Incomplete shard download for model=$modelId: wrote $bytesWritten of $totalExpected bytes"
                            )
                            if (bytesWritten > totalExpected && partFile.exists() && !partFile.delete()) {
                                Log.w(TAG, "Failed deleting oversized .part file: ${partFile.absolutePath}")
                            }
                            return@withContext Result.failure(
                                Data.Builder()
                                    .putString(KEY_MODEL_ID, modelId)
                                    .putLong(KEY_BYTES_WRITTEN, bytesWritten)
                                    .putLong(KEY_TOTAL_BYTES, totalExpected)
                                    .putString(
                                        KEY_ERROR,
                                        "Truncated shard download for $modelId: wrote $bytesWritten of $totalExpected bytes"
                                    )
                                    .build()
                            )
                        }
                    }

                    val actualSha256 = computeFileSha256Hex(partFile)
                    if (!expectedSha256.isNullOrEmpty() && actualSha256 != expectedSha256) {
                        if (partFile.exists() && !partFile.delete()) {
                            Log.w(TAG, "Failed deleting checksum-mismatched .part file: ${partFile.absolutePath}")
                        }
                        return@withContext Result.failure(
                            Data.Builder()
                                .putString(
                                    KEY_ERROR,
                                    "SHA-256 mismatch for $modelId: expected $expectedSha256, got $actualSha256"
                                )
                                .build()
                        )
                    }

                    atomicRenamePartToDest(partFile, destFile)

                    return@withContext Result.success(
                        Data.Builder()
                            .putString(KEY_MODEL_ID, modelId)
                            .putString(KEY_DESTINATION_PATH, destFile.absolutePath)
                            .putString(KEY_SHA256, actualSha256)
                            .putLong(KEY_BYTES_WRITTEN, destFile.length())
                            .build()
                    )
                } catch (err: CancellationException) {
                    throw err
                } catch (err: MalformedURLException) {
                    Log.e(TAG, "Permanent malformed download URL for model=$modelId: ${err.message}", err)
                    return@withContext Result.failure(
                        Data.Builder()
                            .putString(KEY_ERROR, "Malformed download URL: ${err.message}")
                            .build()
                    )
                } catch (err: SecurityException) {
                    Log.e(TAG, "Permanent security error downloading model=$modelId: ${err.message}", err)
                    return@withContext Result.failure(
                        Data.Builder()
                            .putString(KEY_ERROR, "Security error during download: ${err.message}")
                            .build()
                    )
                } catch (err: IllegalArgumentException) {
                    Log.e(TAG, "Permanent invalid argument downloading model=$modelId: ${err.message}", err)
                    return@withContext Result.failure(
                        Data.Builder()
                            .putString(KEY_ERROR, "Invalid download argument: ${err.message}")
                            .build()
                    )
                } catch (err: Exception) {
                    Log.w(TAG, "Shard download interrupted for model=$modelId: ${err.message}", err)
                    return@withContext Result.retry()
                } finally {
                    connection?.disconnect()
                }
            }

            Result.failure(
                Data.Builder()
                    .putString(KEY_ERROR, "Download failed after stale .part reset for $downloadUrl")
                    .build()
            )
        } finally {
            stopDownloadForegroundService(applicationContext, modelId)
        }
    }

    private fun tryPromoteWorkerForeground(modelId: String) {
        try {
            FerrislmForegroundService.ensureNotificationChannel(applicationContext)
            val notification = NotificationCompat.Builder(
                applicationContext,
                FerrislmForegroundService.CHANNEL_ID
            )
                .setContentTitle("Downloading Model")
                .setContentText("Model: $modelId")
                .setSmallIcon(android.R.drawable.stat_sys_download)
                .setOngoing(true)
                .setPriority(NotificationCompat.PRIORITY_LOW)
                .build()
            val foregroundInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ForegroundInfo(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                )
            } else {
                ForegroundInfo(
                    NOTIFICATION_ID,
                    notification
                )
            }
            setForegroundAsync(foregroundInfo)
        } catch (err: CancellationException) {
            throw err
        } catch (err: Exception) {
            Log.w(
                TAG,
                "WorkManager setForegroundAsync denied by OS for model=$modelId: ${err.message}",
                err
            )
        }
    }

    companion object {
        const val TAG = "ferrislm_model_download"
        const val NOTIFICATION_ID = 1003
        const val KEY_MODEL_ID = "model_id"
        const val KEY_DOWNLOAD_URL = "download_url"
        const val KEY_DESTINATION_PATH = "destination_path"
        const val KEY_EXPECTED_SHA256 = "expected_sha256"
        const val KEY_SHA256 = "sha256"
        const val KEY_BYTES_WRITTEN = "bytes_written"
        const val KEY_TOTAL_BYTES = "total_bytes"
        const val KEY_ALLOW_METERED = "allow_metered"
        const val KEY_ERROR = "error"

        private const val UNIQUE_WORK_PREFIX = "ferrislm_shard_download_"
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 30_000
        private const val STREAM_BUFFER_BYTES = 64 * 1024
        private const val PROGRESS_EMIT_INTERVAL_MS = 250L
        private const val MAX_STALE_PART_RETRIES = 1
        private const val HTTP_METHOD_GET = "GET"
        private const val HEADER_RANGE = "Range"
        private const val HEADER_CONTENT_RANGE = "Content-Range"
        private const val HTTP_RANGE_NOT_SATISFIABLE = 416
        private const val HTTP_TOO_MANY_REQUESTS = 429
        private const val HTTP_SERVER_ERROR_MIN = 500
        private const val HTTP_SERVER_ERROR_MAX = 599
        private const val CONTENT_RANGE_UNKNOWN_TOTAL = "*"
        private val CONTENT_RANGE_UNSATISFIED_REGEX =
            Regex("^bytes\\s+\\*/(\\d+)$", RegexOption.IGNORE_CASE)
        private val CONTENT_RANGE_BYTES_REGEX =
            Regex("^bytes\\s+(\\d+)-(\\d+)/(\\d+|\\*)$", RegexOption.IGNORE_CASE)

        internal fun parseUnsatisfiedContentRangeTotal(headerValue: String?): Long? {
            val trimmed = headerValue?.trim() ?: return null
            val match = CONTENT_RANGE_UNSATISFIED_REGEX.matchEntire(trimmed) ?: return null
            return match.groupValues[1].toLongOrNull()
        }

        internal fun matchesExpectedRangeStart(headerValue: String?, expectedStart: Long): Boolean {
            if (expectedStart <= 0L) return false
            val trimmed = headerValue?.trim() ?: return false
            val match = CONTENT_RANGE_BYTES_REGEX.matchEntire(trimmed) ?: return false
            val start = match.groupValues[1].toLongOrNull() ?: return false
            val end = match.groupValues[2].toLongOrNull() ?: return false
            if (start != expectedStart || end < start) return false
            val totalRaw = match.groupValues[3]
            if (totalRaw != CONTENT_RANGE_UNKNOWN_TOTAL) {
                val total = totalRaw.toLongOrNull() ?: return false
                if (end >= total) return false
            }
            return true
        }

        @JvmStatic
        external fun nativeDownloadShardRange(
            downloadUrl: String,
            destinationPath: String,
            expectedSha256: String
        ): Boolean

        private fun tryNativeFfiDownload(
            downloadUrl: String,
            destinationPath: String,
            expectedSha256: String
        ): Boolean {
            return try {
                nativeDownloadShardRange(downloadUrl, destinationPath, expectedSha256)
            } catch (err: CancellationException) {
                throw err
            } catch (err: UnsatisfiedLinkError) {
                Log.d(TAG, "Native FFI download symbol unavailable, using HTTP worker", err)
                false
            } catch (err: Throwable) {
                Log.w(TAG, "Native FFI download invocation failed, falling back to HTTP worker", err)
                false
            }
        }

        internal fun startDownloadForegroundService(
            context: Context,
            modelId: String,
            downloadUrl: String = "",
            destinationPath: String = ""
        ) {
            FerrislmForegroundService.startDownloadForegroundService(
                context = context,
                modelId = modelId,
                downloadUrl = downloadUrl.ifEmpty { null },
                destinationPath = destinationPath.ifEmpty { null }
            )
        }

        internal fun stopDownloadForegroundService(context: Context, modelId: String) {
            FerrislmForegroundService.stopDownloadForegroundService(context, modelId)
        }

        internal fun computeFileSha256Hex(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(STREAM_BUFFER_BYTES)
            FileInputStream(file).use { fis ->
                while (true) {
                    val n = fis.read(buffer)
                    if (n < 0) break
                    if (n > 0) {
                        digest.update(buffer, 0, n)
                    }
                }
            }
            val hashBytes = digest.digest()
            val sb = StringBuilder(hashBytes.size * 2)
            for (b in hashBytes) {
                sb.append(String.format(Locale.US, "%02x", b))
            }
            return sb.toString()
        }

        internal fun atomicRenamePartToDest(partFile: File, destFile: File) {
            try {
                Files.move(
                    partFile.toPath(),
                    destFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE
                )
            } catch (err: AtomicMoveNotSupportedException) {
                Log.d(TAG, "Atomic move unsupported across filesystem, using replace move", err)
                Files.move(
                    partFile.toPath(),
                    destFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING
                )
            }
        }

        @JvmStatic
        @JvmOverloads
        fun enqueue(
            context: Context,
            modelId: String,
            downloadUrl: String,
            destinationPath: String,
            expectedSha256: String? = null,
            allowMetered: Boolean = false
        ): Boolean {
            if (modelId.isEmpty() || downloadUrl.isEmpty() || destinationPath.isEmpty()) {
                return false
            }
            val inputBuilder = Data.Builder()
                .putString(KEY_MODEL_ID, modelId)
                .putString(KEY_DOWNLOAD_URL, downloadUrl)
                .putString(KEY_DESTINATION_PATH, destinationPath)
                .putBoolean(KEY_ALLOW_METERED, allowMetered)
            if (!expectedSha256.isNullOrBlank()) {
                inputBuilder.putString(KEY_EXPECTED_SHA256, expectedSha256)
            }
            val requiredNetwork = if (allowMetered) {
                NetworkType.CONNECTED
            } else {
                NetworkType.UNMETERED
            }
            val constraints = Constraints.Builder()
                .setRequiredNetworkType(requiredNetwork)
                .build()
            val request = OneTimeWorkRequestBuilder<FerrislmDownloadWorker>()
                .setConstraints(constraints)
                .setInputData(inputBuilder.build())
                .addTag(TAG)
                .build()

            try {
                WorkManager.getInstance(context).enqueueUniqueWork(
                    "$UNIQUE_WORK_PREFIX$modelId",
                    ExistingWorkPolicy.KEEP,
                    request
                )
            } catch (err: Exception) {
                Log.w(TAG, "WorkManager enqueueUniqueWork deferred: ${err.message}", err)
            }

            startDownloadForegroundService(
                context = context,
                modelId = modelId,
                downloadUrl = downloadUrl,
                destinationPath = destinationPath
            )
            return true
        }

        @JvmStatic
        fun cancel(context: Context, modelId: String): Boolean {
            if (modelId.isEmpty()) {
                return false
            }
            try {
                WorkManager.getInstance(context).cancelUniqueWork("$UNIQUE_WORK_PREFIX$modelId")
            } catch (err: Exception) {
                Log.w(TAG, "WorkManager cancelUniqueWork deferred: ${err.message}", err)
            }
            stopDownloadForegroundService(context, modelId)
            return true
        }
    }
}
