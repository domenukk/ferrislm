package com.ferrislm.app.bridge

import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

/**
 * Native Android clipboard bridge serving `com.ferrislm.app/clipboard`.
 *
 * Reads image bytes from `ClipboardManager.primaryClip` (`content://` URIs copied
 * from screenshots, browsers, or Gboard) on a background worker thread with a strict
 * byte ceiling and magic-header check so UI frames never stall and non-image items are skipped.
 */
object ClipboardBridgeHelper {
    const val CHANNEL_NAME = "com.ferrislm.app/clipboard"
    private const val METHOD_GET_CLIPBOARD_IMAGE = "getClipboardImage"
    private const val IMAGE_MIME_PREFIX = "image/"
    private const val MAX_CLIPBOARD_IMAGE_BYTES = 25 * 1024 * 1024
    private const val IO_BUFFER_BYTES = 8192
    private const val LOG_TAG = "ClipboardBridgeHelper"

    private val ioExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "flm-clipboard-io").apply { isDaemon = true }
    }
    private val mainHandler = Handler(Looper.getMainLooper())

    fun handleMethodCall(
        context: Context,
        call: MethodCall,
        result: MethodChannel.Result
    ) {
        when (call.method) {
            METHOD_GET_CLIPBOARD_IMAGE -> {
                val appContext = context.applicationContext ?: context
                ioExecutor.execute {
                    val bytes = readClipboardImageBytes(appContext)
                    mainHandler.post {
                        result.success(bytes)
                    }
                }
            }
            else -> result.notImplemented()
        }
    }

    private fun readClipboardImageBytes(context: Context): ByteArray? {
        val manager = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            ?: return null
        val clip = try {
            manager.primaryClip
        } catch (err: SecurityException) {
            Log.w(LOG_TAG, "Clipboard access denied by Android privacy policy: ${err.message}", err)
            return null
        } ?: return null

        val description = clip.description
        val descriptionHasImage = (0 until description.mimeTypeCount).any { idx ->
            description.getMimeType(idx).startsWith(IMAGE_MIME_PREFIX, ignoreCase = true)
        }

        for (i in 0 until clip.itemCount) {
            val uri: Uri = clip.getItemAt(i)?.uri ?: continue
            val resolvedMime = try {
                context.contentResolver.getType(uri)
            } catch (err: SecurityException) {
                Log.w(LOG_TAG, "Unable to query MIME type for clipboard URI $uri: ${err.message}", err)
                null
            }
            val isCandidateImage = if (!resolvedMime.isNullOrBlank()) {
                resolvedMime.startsWith(IMAGE_MIME_PREFIX, ignoreCase = true)
            } else {
                descriptionHasImage
            }
            if (!isCandidateImage) continue

            val bytes = readBoundedUriBytes(context, uri)
            if (bytes != null && bytes.isNotEmpty() && hasRecognizedImageHeader(bytes)) {
                return bytes
            }
        }
        return null
    }

    private const val ISO_BMFF_MIN_HEADER_BYTES = 12
    private const val ISO_BMFF_FTYP_OFFSET = 4
    private const val ISO_BMFF_BRAND_OFFSET = 8
    private const val ISO_BMFF_BOX_LEN = 4
    private const val ISO_BMFF_FTYP_TAG = "ftyp"
    private val ISO_BMFF_IMAGE_BRANDS = setOf(
        "heic",
        "heix",
        "hevc",
        "hevx",
        "heim",
        "heis",
        "mif1",
        "msf1",
        "avif",
        "avis"
    )

    private fun hasRecognizedImageHeader(bytes: ByteArray): Boolean {
        if (bytes.size >= 8 &&
            bytes[0] == 0x89.toByte() &&
            bytes[1] == 0x50.toByte() &&
            bytes[2] == 0x4E.toByte() &&
            bytes[3] == 0x47.toByte()
        ) {
            return true // PNG
        }
        if (bytes.size >= 3 &&
            bytes[0] == 0xFF.toByte() &&
            bytes[1] == 0xD8.toByte() &&
            bytes[2] == 0xFF.toByte()
        ) {
            return true // JPEG
        }
        if (bytes.size >= 6 &&
            bytes[0] == 0x47.toByte() &&
            bytes[1] == 0x49.toByte() &&
            bytes[2] == 0x46.toByte() &&
            bytes[3] == 0x38.toByte()
        ) {
            return true // GIF
        }
        if (bytes.size >= 12 &&
            bytes[0] == 0x52.toByte() &&
            bytes[1] == 0x49.toByte() &&
            bytes[2] == 0x46.toByte() &&
            bytes[3] == 0x46.toByte() &&
            bytes[8] == 0x57.toByte() &&
            bytes[9] == 0x45.toByte() &&
            bytes[10] == 0x42.toByte() &&
            bytes[11] == 0x50.toByte()
        ) {
            return true // WebP
        }
        if (bytes.size >= 2 &&
            bytes[0] == 0x42.toByte() &&
            bytes[1] == 0x4D.toByte()
        ) {
            return true // BMP
        }
        if (bytes.size >= ISO_BMFF_MIN_HEADER_BYTES) {
            val boxType = String(bytes, ISO_BMFF_FTYP_OFFSET, ISO_BMFF_BOX_LEN, Charsets.US_ASCII)
            if (boxType == ISO_BMFF_FTYP_TAG) {
                val majorBrand = String(
                    bytes,
                    ISO_BMFF_BRAND_OFFSET,
                    ISO_BMFF_BOX_LEN,
                    Charsets.US_ASCII
                ).lowercase()
                if (majorBrand in ISO_BMFF_IMAGE_BRANDS) {
                    return true // HEIC / HEIF / AVIF
                }
            }
        }
        return false
    }

    private fun readBoundedUriBytes(context: Context, uri: Uri): ByteArray? {
        return try {
            context.contentResolver.openInputStream(uri)?.use { input ->
                val out = ByteArrayOutputStream()
                val buf = ByteArray(IO_BUFFER_BYTES)
                var total = 0
                while (true) {
                    val read = input.read(buf)
                    if (read < 0) break
                    if (read == 0) continue
                    total += read
                    if (total > MAX_CLIPBOARD_IMAGE_BYTES) {
                        Log.w(LOG_TAG, "Clipboard image exceeded ${MAX_CLIPBOARD_IMAGE_BYTES}B cap; skipped")
                        return null
                    }
                    out.write(buf, 0, read)
                }
                out.toByteArray()
            }
        } catch (err: Exception) {
            Log.w(LOG_TAG, "Failed reading clipboard image URI $uri: ${err.message}", err)
            null
        }
    }
}
