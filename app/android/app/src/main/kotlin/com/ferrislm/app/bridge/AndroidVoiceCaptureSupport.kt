package com.ferrislm.app.bridge

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.speech.SpeechRecognizer
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Action taken by [AndroidVoiceRecorderSession] when [SpeechRecognizer.onError] fires
 * while recording is still active (after any eligible offline-to-online retry).
 */
internal enum class AndroidSpeechErrorAction {
    /** Destroy the failed recognizer and keep `AudioRecord` WAV capture alive. */
    KEEP_AUDIO_RECORD_ALIVE,

    /** Stop waiting for further speech and notify Dart to finalize cleanly with buffered transcript/WAV. */
    FINALIZE_WITH_COMMITTED_TRANSCRIPT,

    /** Stop capture and emit `onError` to Dart with the diagnostic message. */
    ABORT_AND_REPORT_ERROR,
}

/**
 * Pure PCM16/WAV encoding, Android voice-settings launcher, transcript joining,
 * and [SpeechRecognizer] error mapping helpers for [AndroidVoiceCaptureHelper].
 */
internal object AndroidVoiceCaptureSupport {
    private const val LOG_TAG = "AndroidVoiceCapture"
    private const val WAV_HEADER_BYTES = 44
    private const val WAV_RIFF_OVERHEAD_BYTES = 36
    private const val WAV_FMT_SUBCHUNK_SIZE = 16
    private const val WAV_AUDIO_FORMAT_PCM: Short = 1
    private const val WAV_BLOCK_ALIGN: Short =
        (AndroidVoiceCaptureHelper.CHANNEL_COUNT * AndroidVoiceCaptureHelper.BYTES_PER_SAMPLE).toShort()

    private val RIFF_MAGIC = byteArrayOf(0x52, 0x49, 0x46, 0x46) // "RIFF"
    private val WAVE_FMT_MAGIC = byteArrayOf(
        0x57, 0x41, 0x56, 0x45, 0x66, 0x6D, 0x74, 0x20 // "WAVEfmt "
    )
    private val DATA_MAGIC = byteArrayOf(0x64, 0x61, 0x74, 0x61) // "data"

    fun encodePcm16MonoWav(pcmBytes: ByteArray, sampleRateHz: Int): ByteArray {
        val alignedDataSize = pcmBytes.size and 1.inv()
        val byteRate = sampleRateHz * AndroidVoiceCaptureHelper.CHANNEL_COUNT *
            AndroidVoiceCaptureHelper.BYTES_PER_SAMPLE
        val riffChunkSize = WAV_RIFF_OVERHEAD_BYTES + alignedDataSize
        val out = ByteBuffer.allocate(WAV_HEADER_BYTES + alignedDataSize)
            .order(ByteOrder.LITTLE_ENDIAN)
        out.put(RIFF_MAGIC)
        out.putInt(riffChunkSize)
        out.put(WAVE_FMT_MAGIC)
        out.putInt(WAV_FMT_SUBCHUNK_SIZE)
        out.putShort(WAV_AUDIO_FORMAT_PCM)
        out.putShort(AndroidVoiceCaptureHelper.CHANNEL_COUNT.toShort())
        out.putInt(sampleRateHz)
        out.putInt(byteRate)
        out.putShort(WAV_BLOCK_ALIGN)
        out.putShort(AndroidVoiceCaptureHelper.BITS_PER_SAMPLE.toShort())
        out.put(DATA_MAGIC)
        out.putInt(alignedDataSize)
        if (alignedDataSize > 0) {
            out.put(pcmBytes, 0, alignedDataSize)
        }
        return out.array()
    }

    fun openOfflineSpeechSettings(ctx: Context): Boolean {
        val candidateActions = listOf(
            AndroidVoiceCaptureHelper.ACTION_VOICE_INPUT_SETTINGS,
            Settings.ACTION_INPUT_METHOD_SETTINGS,
            Settings.ACTION_SETTINGS
        )
        for (action in candidateActions) {
            val settingsIntent = Intent(action).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            try {
                ctx.startActivity(settingsIntent)
                Log.i(LOG_TAG, "Opened Android voice/speech settings via action=$action")
                return true
            } catch (err: ActivityNotFoundException) {
                Log.w(LOG_TAG, "Settings action $action unavailable on device: ${err.message}")
            } catch (err: SecurityException) {
                Log.w(LOG_TAG, "Settings action $action denied by OS: ${err.message}")
            }
        }
        Log.w(LOG_TAG, "Failed to open Android voice input settings: no settings activity available")
        return false
    }

    fun composeSessionTranscript(committed: String, current: String): String {
        val base = committed.trim()
        val next = current.trim()
        if (base.isEmpty()) return next
        if (next.isEmpty()) return base
        if (next.equals(base, ignoreCase = true) || next.startsWith("$base ", ignoreCase = true)) {
            return next
        }
        return "$base $next"
    }

    fun isGracefulPostUtteranceError(error: Int): Boolean =
        error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
            error == SpeechRecognizer.ERROR_NO_MATCH

    fun classifyRecognitionError(
        error: Int,
        usingDirectAudioRecord: Boolean,
        hasCommittedTranscript: Boolean,
        isExhaustedOfflinePackError: Boolean
    ): AndroidSpeechErrorAction {
        if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
            return AndroidSpeechErrorAction.ABORT_AND_REPORT_ERROR
        }
        if (error == SpeechRecognizer.ERROR_AUDIO) {
            return if (hasCommittedTranscript) {
                AndroidSpeechErrorAction.FINALIZE_WITH_COMMITTED_TRANSCRIPT
            } else {
                AndroidSpeechErrorAction.ABORT_AND_REPORT_ERROR
            }
        }
        if (isExhaustedOfflinePackError && !hasCommittedTranscript) {
            return AndroidSpeechErrorAction.ABORT_AND_REPORT_ERROR
        }
        if (usingDirectAudioRecord) {
            return AndroidSpeechErrorAction.KEEP_AUDIO_RECORD_ALIVE
        }
        if (hasCommittedTranscript) {
            return AndroidSpeechErrorAction.FINALIZE_WITH_COMMITTED_TRANSCRIPT
        }
        return AndroidSpeechErrorAction.ABORT_AND_REPORT_ERROR
    }

    fun mapSpeechRecognizerError(error: Int): String =
        when (error) {
            SpeechRecognizer.ERROR_AUDIO ->
                AndroidVoiceCaptureHelper.MSG_ERROR_AUDIO
            SpeechRecognizer.ERROR_CLIENT ->
                AndroidVoiceCaptureHelper.MSG_ERROR_CLIENT
            SpeechRecognizer.ERROR_SERVER ->
                AndroidVoiceCaptureHelper.MSG_ERROR_SERVER
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
                AndroidVoiceCaptureHelper.MSG_ERROR_INSUFFICIENT_PERMISSIONS
            SpeechRecognizer.ERROR_NO_MATCH ->
                AndroidVoiceCaptureHelper.MSG_ERROR_NO_MATCH
            SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
                AndroidVoiceCaptureHelper.MSG_ERROR_SPEECH_TIMEOUT
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY ->
                AndroidVoiceCaptureHelper.MSG_ERROR_RECOGNIZER_BUSY
            SpeechRecognizer.ERROR_NETWORK,
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
                AndroidVoiceCaptureHelper.MSG_ERROR_NETWORK
            SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ->
                AndroidVoiceCaptureHelper.MSG_ERROR_LANGUAGE_NOT_SUPPORTED
            SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
                AndroidVoiceCaptureHelper.MSG_ERROR_LANGUAGE_UNAVAILABLE
            else -> "Speech recognition failed (Android error code $error)."
        }
}
