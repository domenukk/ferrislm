package com.ferrislm.app.bridge

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.OutputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

internal object AndroidVoiceCaptureHelper {
    private const val LOG_TAG = "AndroidVoiceCapture"

    const val SAMPLE_RATE_HZ = 16_000
    const val CHANNEL_COUNT = 1
    const val BITS_PER_SAMPLE = 16
    const val BYTES_PER_SAMPLE = BITS_PER_SAMPLE / 8
    const val BYTE_RATE = SAMPLE_RATE_HZ * CHANNEL_COUNT * BYTES_PER_SAMPLE
    const val PCM_FRAME_DURATION_MS = 40
    const val PCM_CHUNK_BYTES = (SAMPLE_RATE_HZ * BYTES_PER_SAMPLE * PCM_FRAME_DURATION_MS) / 1000
    const val MAX_RECORDED_DURATION_SECONDS = 300
    const val MAX_RECORDED_PCM_BYTES = SAMPLE_RATE_HZ * BYTES_PER_SAMPLE * MAX_RECORDED_DURATION_SECONDS
    const val FINAL_RESULTS_WAIT_TIMEOUT_MS = 1500L
    const val AUDIO_THREAD_JOIN_TIMEOUT_MS = 400L
    const val PIPE_QUEUE_CAPACITY = 64
    const val PIPE_POLL_TIMEOUT_MS = 25L
    const val PIPE_WRITER_DRAIN_TIMEOUT_MS = 100L
    const val PIPE_WRITER_FORCE_JOIN_TIMEOUT_MS = 100L
    const val UTTERANCE_RESTART_DELAY_MS = 150L
    const val MAX_UTTERANCE_RESTARTS = 12
    const val UI_PCM_BATCH_BYTES = PCM_CHUNK_BYTES * 2
    const val UI_PCM_MAX_PENDING_BYTES = PCM_CHUNK_BYTES * 10

    private const val MIN_BUFFER_MULTIPLIER = 2
    private const val CHUNK_BUFFER_MULTIPLIER = 4

    const val DEFAULT_RECORDING_FILENAME = "voice_recording.wav"
    const val KEY_TRANSCRIPT = "transcript"
    const val KEY_DIAGNOSTIC_ERROR = "diagnosticError"
    const val KEY_FILENAME = "filename"
    const val KEY_WAV_BYTES = "wavBytes"
    const val METHOD_ON_PCM_FRAME = "onPcmFrame"
    const val METHOD_ON_TRANSCRIPT_DELTA = "onTranscriptDelta"
    const val METHOD_ON_SESSION_ENDED = "onSessionEnded"
    const val METHOD_ON_ERROR = "onError"
    const val METHOD_OPEN_VOICE_INPUT_SETTINGS = "openVoiceInputSettings"
    const val METHOD_OPEN_VOICE_INPUT_SETTINGS_SNAKE = "open_voice_input_settings"
    const val ACTION_VOICE_INPUT_SETTINGS = Settings.ACTION_VOICE_INPUT_SETTINGS
    const val ERR_PERMISSION_DENIED = "PERMISSION_DENIED"
    const val ERR_VOICE_CAPTURE_UNAVAILABLE = "VOICE_CAPTURE_UNAVAILABLE"
    const val ERR_STT_START_FAILED = "STT_START_FAILED"
    const val ERR_VOICE_SETTINGS_UNAVAILABLE = "VOICE_SETTINGS_UNAVAILABLE"

    const val MSG_ERROR_VOICE_SETTINGS_UNAVAILABLE =
        "Unable to open Android voice input settings on this device."
    const val MSG_ERROR_AUDIO = "Microphone audio recording error."
    const val MSG_ERROR_CLIENT = "Speech recognition client error."
    const val MSG_ERROR_SERVER = "Speech recognition service error."
    const val MSG_ERROR_INSUFFICIENT_PERMISSIONS =
        "Microphone permission is required for speech recognition."
    const val MSG_ERROR_NO_MATCH =
        "No speech recognized. Please speak clearly and try again."
    const val MSG_ERROR_SPEECH_TIMEOUT =
        "No speech input detected before timeout."
    const val MSG_ERROR_RECOGNIZER_BUSY =
        "Speech recognizer is busy; please try again."
    const val MSG_ERROR_NETWORK =
        "Speech recognition network error (offline pack may be missing)."
    const val MSG_ERROR_LANGUAGE_NOT_SUPPORTED =
        "Offline speech language pack is not supported for this locale."
    const val MSG_ERROR_LANGUAGE_UNAVAILABLE =
        "Offline speech language pack is not installed. Download it in Android Speech Services settings."
    const val MSG_ERROR_ONLINE_FALLBACK_INFIX = " Online fallback also failed: "

    private const val CAPTURE_THREAD_NAME = "FerrislmAndroidVoiceCapture"
    private const val PIPE_WRITER_THREAD_NAME = "FerrislmAndroidVoicePipeWriter"
    private const val STOPPER_THREAD_NAME = "FerrislmAndroidVoiceStopper"

    /**
     * Wraps raw 16-bit signed little-endian mono PCM bytes in a standard 44-byte RIFF/WAVE header.
     */
    fun encodePcm16MonoWav(
        pcmBytes: ByteArray,
        sampleRateHz: Int = SAMPLE_RATE_HZ
    ): ByteArray = AndroidVoiceCaptureSupport.encodePcm16MonoWav(pcmBytes, sampleRateHz)

    internal fun createInitializedAudioRecord(ctx: Context): AudioRecord? {
        if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            return null
        }
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) {
            Log.w(LOG_TAG, "AudioRecord.getMinBufferSize returned invalid size: $minBuf")
            return null
        }
        val bufferSize = maxOf(
            minBuf * MIN_BUFFER_MULTIPLIER,
            PCM_CHUNK_BYTES * CHUNK_BUFFER_MULTIPLIER
        )
        val audioSources = intArrayOf(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC
        )
        for (source in audioSources) {
            var candidate: AudioRecord? = null
            try {
                candidate = AudioRecord(
                    source,
                    SAMPLE_RATE_HZ,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize
                )
                if (candidate.state == AudioRecord.STATE_INITIALIZED) {
                    return candidate
                }
                Log.w(LOG_TAG, "AudioRecord not initialized for source=$source (state=${candidate.state})")
                candidate.release()
            } catch (err: Exception) {
                Log.w(LOG_TAG, "AudioRecord init failed for source=$source: ${err.message}")
                try {
                    candidate?.release()
                } catch (releaseErr: Exception) {
                    Log.d(LOG_TAG, "AudioRecord cleanup skipped after init failure: ${releaseErr.message}")
                }
            }
        }
        return null
    }

    internal fun captureThreadName(): String = CAPTURE_THREAD_NAME
    internal fun pipeWriterThreadName(): String = PIPE_WRITER_THREAD_NAME
    internal fun stopperThreadName(): String = STOPPER_THREAD_NAME

    /**
     * Opens Android's Voice Input / Offline Speech Recognition settings so users can download
     * missing offline language packs when `ERROR_LANGUAGE_UNAVAILABLE` occurs.
     */
    fun openOfflineSpeechSettings(ctx: Context): Boolean =
        AndroidVoiceCaptureSupport.openOfflineSpeechSettings(ctx)

    fun handleOpenOfflineSpeechSettings(ctx: Context, result: MethodChannel.Result) {
        if (openOfflineSpeechSettings(ctx)) {
            result.success(true)
        } else {
            result.error(
                ERR_VOICE_SETTINGS_UNAVAILABLE,
                MSG_ERROR_VOICE_SETTINGS_UNAVAILABLE,
                null
            )
        }
    }
}

/**
 * Manages one Android voice capture session: real 16 kHz mono PCM16 capture via [AudioRecord]
 * (emitting live `onPcmFrame` chunks and bounded WAV recording) paired with [SpeechRecognizer]
 * via a lock-free API 33+ `EXTRA_AUDIO_SOURCE` pipe writer or graceful `< API 33` / no-STT fallbacks.
 */
internal class AndroidVoiceRecorderSession(
    private val channelVoiceDictation: MethodChannel?
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val pcmLock = Any()
    private val pipeReadLock = Any()
    private val uiPcmLock = Any()
    private val pcmBuffer = ByteArrayOutputStream()
    private val uiPcmBuffer = ByteArrayOutputStream()
    private val pipeQueue = ArrayBlockingQueue<ByteArray>(AndroidVoiceCaptureHelper.PIPE_QUEUE_CAPACITY)
    private var capturedPcmBytes = 0

    @Volatile
    private var latestTranscript: String = ""
    @Volatile
    private var committedTranscript: String = ""
    @Volatile
    private var lastEmittedTranscript: String = ""
    @Volatile
    private var lastDiagnosticError: String? = null
    private val isRunning = AtomicBoolean(false)
    private val pipeWriterOpen = AtomicBoolean(false)
    private val pipeGeneration = AtomicInteger(0)
    private val uiPcmFlushScheduled = AtomicBoolean(false)
    private val utteranceRestartCount = AtomicInteger(0)
    private val stopRequested = AtomicBoolean(false)
    private val sessionEndedNotified = AtomicBoolean(false)
    private val isFinalized = AtomicBoolean(false)
    private val finalResultDelivered = AtomicBoolean(false)
    private val startReplied = AtomicBoolean(false)
    private val hasRetriedWithoutOfflinePref = AtomicBoolean(false)

    @Volatile
    private var initialOfflinePackErrorCode: Int? = null
    @Volatile
    private var sessionContext: Context? = null
    @Volatile
    private var audioRecord: AudioRecord? = null
    @Volatile
    private var captureThread: Thread? = null
    @Volatile
    private var pipeWriterThread: Thread? = null
    private var pipeReadFd: ParcelFileDescriptor? = null
    @Volatile
    private var speechRecognizer: SpeechRecognizer? = null
    @Volatile
    private var usingDirectAudioRecord = false
    private var onFinalResultsOrError: (() -> Unit)? = null
    private var pendingFinalizeRunnable: Runnable? = null
    @Volatile
    private var pendingRestartRunnable: Runnable? = null
    private var pendingStopResult: MethodChannel.Result? = null

    private fun runOnMainThread(action: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            action()
        } else {
            mainHandler.post(action)
        }
    }

    private fun replyStartSuccess(result: MethodChannel.Result, started: Boolean) {
        if (startReplied.compareAndSet(false, true)) {
            result.success(started)
        }
    }

    private fun replyStartError(
        result: MethodChannel.Result,
        code: String,
        message: String
    ) {
        if (startReplied.compareAndSet(false, true)) {
            result.error(code, message, null)
        }
    }

    fun start(ctx: Context, result: MethodChannel.Result) {
        if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            replyStartError(
                result,
                AndroidVoiceCaptureHelper.ERR_PERMISSION_DENIED,
                "Microphone permission (RECORD_AUDIO) is required for voice recording."
            )
            return
        }
        sessionContext = ctx.applicationContext
        val sttAvailable = SpeechRecognizer.isRecognitionAvailable(ctx)
        val supportsPipeAudioSource = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU

        runOnMainThread {
            if (stopRequested.get() || isFinalized.get()) {
                replyStartSuccess(result, false)
                return@runOnMainThread
            }
            try {
                when {
                    supportsPipeAudioSource && sttAvailable -> startPipedAudioRecordAndStt(ctx, result)
                    !sttAvailable -> startPureAudioRecordOnly(ctx, result)
                    else -> startLegacySpeechRecognizerOnly(ctx, result)
                }
            } catch (err: Exception) {
                Log.w(LOG_TAG, "Failed starting Android voice capture session: ${err.message}")
                abortAndRelease(deliverPendingResult = false)
                replyStartError(
                    result,
                    AndroidVoiceCaptureHelper.ERR_STT_START_FAILED,
                    "Failed starting Android voice capture: ${err.message}"
                )
            }
        }
    }

    private fun startPipedAudioRecordAndStt(ctx: Context, result: MethodChannel.Result) {
        if (stopRequested.get() || isFinalized.get()) {
            replyStartSuccess(result, false)
            return
        }
        val record = AndroidVoiceCaptureHelper.createInitializedAudioRecord(ctx)
        if (record == null) {
            Log.w(LOG_TAG, "AudioRecord unavailable on API 33+; falling back to direct SpeechRecognizer")
            startLegacySpeechRecognizerOnly(ctx, result)
            return
        }
        val pipe = try {
            ParcelFileDescriptor.createPipe()
        } catch (err: IOException) {
            Log.w(
                LOG_TAG,
                "ParcelFileDescriptor.createPipe() failed; continuing with pure AudioRecord: ${err.message}"
            )
            null
        }
        val readEnd = pipe?.get(0)
        val writeEnd = pipe?.get(1)
        val writeStream = if (writeEnd != null) {
            ParcelFileDescriptor.AutoCloseOutputStream(writeEnd)
        } else {
            null
        }
        if (!beginAudioRecordLoop(record, readEnd, writeEnd, writeStream)) {
            closeLocalPipeEnds(readEnd, writeEnd, writeStream)
            if (stopRequested.get() || isFinalized.get()) {
                replyStartSuccess(result, false)
                return
            }
            Log.w(LOG_TAG, "AudioRecord.startRecording() failed on API 33+; falling back to direct SpeechRecognizer")
            startLegacySpeechRecognizerOnly(ctx, result)
            return
        }
        if (readEnd != null &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            !stopRequested.get() &&
            !isFinalized.get()
        ) {
            try {
                val recognizer = createAndAttachRecognizer(ctx)
                speechRecognizer = recognizer
                recognizer.startListening(
                    buildPipedSttIntent(readEnd = readEnd, preferOffline = true)
                )
            } catch (err: Exception) {
                Log.w(
                    LOG_TAG,
                    "SpeechRecognizer with EXTRA_AUDIO_SOURCE failed; keeping pure AudioRecord WAV capture: ${err.message}"
                )
                destroySpeechRecognizerSafely()
                signalPipeWriterShutdown(forceCloseReadEnd = true)
            }
        }
        replyStartSuccess(result, true)
    }

    private fun startPureAudioRecordOnly(ctx: Context, result: MethodChannel.Result) {
        if (stopRequested.get() || isFinalized.get()) {
            replyStartSuccess(result, false)
            return
        }
        val record = AndroidVoiceCaptureHelper.createInitializedAudioRecord(ctx)
        if (record == null || !beginAudioRecordLoop(record, null, null, null)) {
            if (stopRequested.get() || isFinalized.get()) {
                replyStartSuccess(result, false)
                return
            }
            replyStartError(
                result,
                AndroidVoiceCaptureHelper.ERR_VOICE_CAPTURE_UNAVAILABLE,
                "Android SpeechRecognizer is unavailable and AudioRecord could not initialize."
            )
            return
        }
        Log.i(LOG_TAG, "Started pure AudioRecord WAV capture (SpeechRecognizer unavailable on device)")
        replyStartSuccess(result, true)
    }

    private fun startLegacySpeechRecognizerOnly(ctx: Context, result: MethodChannel.Result) {
        if (stopRequested.get() || isFinalized.get()) {
            replyStartSuccess(result, false)
            return
        }
        usingDirectAudioRecord = false
        isRunning.set(true)
        val recognizer = createAndAttachRecognizer(ctx)
        speechRecognizer = recognizer
        recognizer.startListening(buildBaseSttIntent(preferOffline = true))
        replyStartSuccess(result, true)
    }

    private fun buildBaseSttIntent(preferOffline: Boolean = true): Intent =
        Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, preferOffline)
        }

    private fun buildPipedSttIntent(
        readEnd: ParcelFileDescriptor,
        preferOffline: Boolean = true
    ): Intent =
        buildBaseSttIntent(preferOffline = preferOffline).apply {
            putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, readEnd)
            putExtra(
                RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT,
                AndroidVoiceCaptureHelper.CHANNEL_COUNT
            )
            putExtra(
                RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING,
                AudioFormat.ENCODING_PCM_16BIT
            )
            putExtra(
                RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE,
                AndroidVoiceCaptureHelper.SAMPLE_RATE_HZ
            )
        }

    private fun startPipeWriterForGeneration(
        generation: Int,
        writeStream: OutputStream,
        writeEnd: ParcelFileDescriptor?
    ) {
        pipeWriterOpen.set(true)
        val writerWorker = Thread(
            { runPipeWriterLoop(generation, writeStream, writeEnd) },
            AndroidVoiceCaptureHelper.pipeWriterThreadName()
        ).apply { isDaemon = true }
        pipeWriterThread = writerWorker
        writerWorker.start()
    }

    private fun recreatePipeAndStartWriter(): ParcelFileDescriptor? {
        if (stopRequested.get() || isFinalized.get() || !isRunning.get()) {
            return null
        }
        val pipe = try {
            ParcelFileDescriptor.createPipe()
        } catch (err: IOException) {
            Log.w(LOG_TAG, "Failed to recreate STT audio pipe: ${err.message}")
            return null
        }
        val newReadEnd = pipe[0]
        val newWriteEnd = pipe[1]
        val newWriteStream = ParcelFileDescriptor.AutoCloseOutputStream(newWriteEnd)
        val nextGen = pipeGeneration.incrementAndGet()
        val previousWriter = pipeWriterThread
        pipeQueue.clear()
        val previousReadEnd = synchronized(pipeReadLock) {
            val prev = pipeReadFd
            pipeReadFd = newReadEnd
            prev
        }
        closeLocalPipeEnds(previousReadEnd, null, null)
        previousWriter?.interrupt()
        startPipeWriterForGeneration(nextGen, newWriteStream, newWriteEnd)
        return newReadEnd
    }

    private fun startRecognizerAttempt(preferOffline: Boolean): Boolean {
        if (stopRequested.get() || isFinalized.get()) return false
        val ctx = sessionContext ?: return false
        return try {
            destroySpeechRecognizerSafely()
            if (usingDirectAudioRecord) {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return false
                val freshReadEnd = recreatePipeAndStartWriter() ?: return false
                val recognizer = createAndAttachRecognizer(ctx)
                speechRecognizer = recognizer
                recognizer.startListening(
                    buildPipedSttIntent(readEnd = freshReadEnd, preferOffline = preferOffline)
                )
            } else {
                val recognizer = createAndAttachRecognizer(ctx)
                speechRecognizer = recognizer
                recognizer.startListening(buildBaseSttIntent(preferOffline = preferOffline))
            }
            true
        } catch (err: Exception) {
            Log.w(LOG_TAG, "SpeechRecognizer restart (preferOffline=$preferOffline) failed: ${err.message}")
            destroySpeechRecognizerSafely()
            false
        }
    }

    private fun retrySpeechRecognizerWithoutOfflinePreference(): Boolean =
        startRecognizerAttempt(preferOffline = false)

    private fun clearOfflinePackFallbackState() {
        initialOfflinePackErrorCode = null
        lastDiagnosticError = null
    }

    private fun scheduleUtteranceRestart() {
        clearOfflinePackFallbackState()
        cancelPendingRestart()
        val runnable = Runnable {
            pendingRestartRunnable = null
            if (stopRequested.get() || isFinalized.get() || !isRunning.get()) return@Runnable
            val preferOffline = !hasRetriedWithoutOfflinePref.get()
            if (!startRecognizerAttempt(preferOffline = preferOffline)) {
                finalResultDelivered.set(true)
                if (!usingDirectAudioRecord && committedTranscript.isNotEmpty()) {
                    notifySessionEnded()
                }
            }
        }
        pendingRestartRunnable = runnable
        mainHandler.postDelayed(runnable, AndroidVoiceCaptureHelper.UTTERANCE_RESTART_DELAY_MS)
    }

    private fun notifySessionEnded() {
        if (stopRequested.get() || isFinalized.get()) return
        if (!sessionEndedNotified.compareAndSet(false, true)) return
        cancelPendingRestart()
        destroySpeechRecognizerSafely()
        finalResultDelivered.set(true)
        isRunning.set(false)
        if (usingDirectAudioRecord) {
            stopAudioRecordSafely()
            signalPipeWriterShutdown(forceCloseReadEnd = true)
        }
        runOnMainThread {
            if (!isFinalized.get()) {
                channelVoiceDictation?.invokeMethod(
                    AndroidVoiceCaptureHelper.METHOD_ON_SESSION_ENDED,
                    null
                )
            }
        }
    }

    private fun cancelPendingRestart() {
        pendingRestartRunnable?.let { mainHandler.removeCallbacks(it) }
        pendingRestartRunnable = null
    }

    private fun beginAudioRecordLoop(
        record: AudioRecord,
        readEnd: ParcelFileDescriptor?,
        writeEnd: ParcelFileDescriptor?,
        writeStream: OutputStream?
    ): Boolean {
        if (stopRequested.get() || isFinalized.get()) {
            releaseUnstartedAudioRecord(record)
            return false
        }
        try {
            record.startRecording()
        } catch (err: Exception) {
            Log.w(LOG_TAG, "AudioRecord.startRecording() threw: ${err.message}")
            releaseUnstartedAudioRecord(record)
            return false
        }
        if (stopRequested.get() || isFinalized.get()) {
            try {
                record.stop()
            } catch (err: Exception) {
                Log.d(LOG_TAG, "AudioRecord.stop() after concurrent cancel skipped: ${err.message}")
            }
            releaseUnstartedAudioRecord(record)
            return false
        }

        audioRecord = record
        synchronized(pipeReadLock) {
            pipeReadFd = readEnd
        }
        usingDirectAudioRecord = true
        isRunning.set(true)

        if (writeStream != null) {
            startPipeWriterForGeneration(pipeGeneration.incrementAndGet(), writeStream, writeEnd)
        }

        val worker = Thread(
            { runAudioCaptureLoop(record) },
            AndroidVoiceCaptureHelper.captureThreadName()
        ).apply {
            isDaemon = true
        }
        captureThread = worker
        worker.start()
        return true
    }

    private fun runAudioCaptureLoop(record: AudioRecord) {
        val readBuf = ByteArray(AndroidVoiceCaptureHelper.PCM_CHUNK_BYTES)
        try {
            while (isRunning.get() && !stopRequested.get()) {
                val bytesRead = try {
                    record.read(readBuf, 0, readBuf.size)
                } catch (err: Exception) {
                    Log.w(LOG_TAG, "AudioRecord.read() stopped with error: ${err.message}")
                    break
                }
                if (bytesRead < 0) {
                    Log.w(LOG_TAG, "AudioRecord.read() returned error code $bytesRead")
                    break
                }
                if (bytesRead == 0) {
                    continue
                }
                val chunk = readBuf.copyOf(bytesRead)
                appendPcmBytes(chunk)
                enqueueChunkForPipeWriter(chunk)
                if (isRunning.get() && !stopRequested.get()) {
                    enqueueUiPcmFrame(chunk)
                }
            }
        } finally {
            // Single owner of AudioRecord.release(): guaranteed never to race with stop/abort.
            if (audioRecord === record) {
                audioRecord = null
            }
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    record.stop()
                }
            } catch (err: Exception) {
                Log.d(LOG_TAG, "AudioRecord.stop() in capture finally skipped: ${err.message}")
            }
            try {
                record.release()
            } catch (err: Exception) {
                Log.d(LOG_TAG, "AudioRecord.release() in capture finally skipped: ${err.message}")
            }
        }
    }

    private fun enqueueChunkForPipeWriter(chunk: ByteArray) {
        if (!pipeWriterOpen.get()) return
        if (!pipeQueue.offer(chunk)) {
            // Non-blocking backpressure when recognizer stalls: drop oldest pipe frame only;
            // pcmBuffer always retains 100% lossless microphone audio.
            pipeQueue.poll()
            pipeQueue.offer(chunk)
        }
    }

    private fun enqueueUiPcmFrame(chunk: ByteArray) {
        val shouldSchedule = synchronized(uiPcmLock) {
            val pending = uiPcmBuffer.size()
            if (pending + chunk.size > AndroidVoiceCaptureHelper.UI_PCM_MAX_PENDING_BYTES) {
                uiPcmBuffer.reset()
            }
            uiPcmBuffer.write(chunk)
            uiPcmBuffer.size() >= AndroidVoiceCaptureHelper.UI_PCM_BATCH_BYTES
        }
        if (shouldSchedule && uiPcmFlushScheduled.compareAndSet(false, true)) {
            mainHandler.post {
                uiPcmFlushScheduled.set(false)
                if (!isRunning.get() || stopRequested.get() || isFinalized.get()) {
                    synchronized(uiPcmLock) { uiPcmBuffer.reset() }
                    return@post
                }
                val batch = synchronized(uiPcmLock) {
                    val bytes = uiPcmBuffer.toByteArray()
                    uiPcmBuffer.reset()
                    bytes
                }
                if (batch.isNotEmpty()) {
                    channelVoiceDictation?.invokeMethod(
                        AndroidVoiceCaptureHelper.METHOD_ON_PCM_FRAME,
                        batch
                    )
                }
            }
        }
    }

    private fun runPipeWriterLoop(
        generation: Int,
        writeStream: OutputStream,
        writeEnd: ParcelFileDescriptor?
    ) {
        try {
            while (pipeGeneration.get() == generation) {
                val chunk = try {
                    pipeQueue.poll(
                        AndroidVoiceCaptureHelper.PIPE_POLL_TIMEOUT_MS,
                        TimeUnit.MILLISECONDS
                    )
                } catch (err: InterruptedException) {
                    Log.d(LOG_TAG, "Pipe writer interrupted: ${err.message}")
                    break
                }
                if (pipeGeneration.get() != generation) {
                    break
                }
                if (chunk == null) {
                    if (!pipeWriterOpen.get()) {
                        break
                    }
                    continue
                }
                try {
                    writeStream.write(chunk)
                } catch (err: IOException) {
                    Log.d(LOG_TAG, "SpeechRecognizer pipe closed early; stopping pipe writer: ${err.message}")
                    break
                }
            }
        } finally {
            if (pipeGeneration.get() == generation) {
                pipeWriterOpen.set(false)
                pipeQueue.clear()
            }
            closeLocalPipeEnds(null, writeEnd, writeStream)
        }
    }

    private fun appendPcmBytes(chunk: ByteArray) {
        if (chunk.isEmpty()) return
        synchronized(pcmLock) {
            val remaining = AndroidVoiceCaptureHelper.MAX_RECORDED_PCM_BYTES - capturedPcmBytes
            if (remaining <= 0) return
            val toWrite = minOf(chunk.size, remaining) and 1.inv()
            if (toWrite > 0) {
                pcmBuffer.write(chunk, 0, toWrite)
                capturedPcmBytes += toWrite
            }
        }
    }

    private fun createAndAttachRecognizer(ctx: Context): SpeechRecognizer {
        val recognizer = SpeechRecognizer.createSpeechRecognizer(ctx)
        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {
                // Real PCM16 frames are forwarded directly via AudioRecord / onBufferReceived.
            }

            override fun onBufferReceived(buffer: ByteArray?) {
                if (isFinalized.get() ||
                    speechRecognizer !== recognizer ||
                    usingDirectAudioRecord ||
                    buffer == null ||
                    buffer.isEmpty()
                ) {
                    return
                }
                val copy = buffer.copyOf()
                appendPcmBytes(copy)
                mainHandler.post {
                    if (isRunning.get() && !isFinalized.get()) {
                        channelVoiceDictation?.invokeMethod(
                            AndroidVoiceCaptureHelper.METHOD_ON_PCM_FRAME,
                            copy
                        )
                    }
                }
            }

            override fun onEndOfSpeech() {}

            override fun onError(error: Int) {
                if (isFinalized.get() || speechRecognizer !== recognizer) return
                val message = mapSpeechRecognizerError(error)
                if (isOfflineLanguagePackError(error) &&
                    !stopRequested.get() &&
                    !isFinalized.get() &&
                    hasRetriedWithoutOfflinePref.compareAndSet(false, true)
                ) {
                    initialOfflinePackErrorCode = error
                    Log.w(
                        LOG_TAG,
                        "Android SpeechRecognizer offline language pack error ($error: $message); " +
                            "retrying once with EXTRA_PREFER_OFFLINE=false"
                    )
                    if (retrySpeechRecognizerWithoutOfflinePreference()) {
                        return
                    }
                }
                val hasCommittedTranscript = committedTranscript.isNotEmpty()
                val isGracefulPause = hasCommittedTranscript &&
                    AndroidVoiceCaptureSupport.isGracefulPostUtteranceError(error)
                val effectiveMessage = formatEffectiveErrorMessage(error, message)
                if (isGracefulPause) {
                    Log.d(
                        LOG_TAG,
                        "Android SpeechRecognizer post-utterance pause ($error) after committed transcript"
                    )
                } else {
                    Log.w(LOG_TAG, "Android SpeechRecognizer error ($error): $effectiveMessage")
                    if (error != SpeechRecognizer.ERROR_CLIENT || lastDiagnosticError == null) {
                        lastDiagnosticError = effectiveMessage
                    }
                }
                finalResultDelivered.set(true)
                if (stopRequested.get()) {
                    destroySpeechRecognizerSafely()
                    runOnMainThread { onFinalResultsOrError?.invoke() }
                    return
                }
                val isExhaustedOfflinePackError =
                    isOfflineLanguagePackError(error) || initialOfflinePackErrorCode != null
                when (
                    AndroidVoiceCaptureSupport.classifyRecognitionError(
                        error = error,
                        usingDirectAudioRecord = usingDirectAudioRecord,
                        hasCommittedTranscript = hasCommittedTranscript,
                        isExhaustedOfflinePackError = isExhaustedOfflinePackError
                    )
                ) {
                    AndroidSpeechErrorAction.KEEP_AUDIO_RECORD_ALIVE -> {
                        destroySpeechRecognizerSafely()
                        signalPipeWriterShutdown(forceCloseReadEnd = true)
                    }
                    AndroidSpeechErrorAction.FINALIZE_WITH_COMMITTED_TRANSCRIPT -> {
                        notifySessionEnded()
                    }
                    AndroidSpeechErrorAction.ABORT_AND_REPORT_ERROR -> {
                        stopRequested.set(true)
                        isRunning.set(false)
                        if (usingDirectAudioRecord) {
                            stopAudioRecordSafely()
                            signalPipeWriterShutdown(forceCloseReadEnd = true)
                        }
                        destroySpeechRecognizerSafely()
                        val reportedMessage = if (error == SpeechRecognizer.ERROR_CLIENT) {
                            message
                        } else {
                            effectiveMessage
                        }
                        runOnMainThread {
                            if (!isFinalized.get()) {
                                channelVoiceDictation?.invokeMethod(
                                    AndroidVoiceCaptureHelper.METHOD_ON_ERROR,
                                    reportedMessage
                                )
                            }
                        }
                    }
                }
            }

            override fun onResults(results: Bundle?) {
                if (isFinalized.get() || speechRecognizer !== recognizer) return
                val best = extractBestRecognitionText(results)
                if (best.isNotEmpty()) {
                    clearOfflinePackFallbackState()
                    val combined = composeSessionTranscript(committedTranscript, best)
                    committedTranscript = combined
                    emitTranscriptIfChanged(combined)
                }
                if (stopRequested.get() || isFinalized.get()) {
                    finalResultDelivered.set(true)
                    runOnMainThread { onFinalResultsOrError?.invoke() }
                    return
                }
                destroySpeechRecognizerSafely()
                if (best.isNotEmpty() &&
                    utteranceRestartCount.getAndIncrement() < AndroidVoiceCaptureHelper.MAX_UTTERANCE_RESTARTS
                ) {
                    runOnMainThread { scheduleUtteranceRestart() }
                } else {
                    finalResultDelivered.set(true)
                    if (!usingDirectAudioRecord && committedTranscript.isNotEmpty()) {
                        notifySessionEnded()
                    }
                }
            }

            override fun onPartialResults(partialResults: Bundle?) {
                if (isFinalized.get() || speechRecognizer !== recognizer) return
                val best = extractBestRecognitionText(partialResults)
                if (best.isNotEmpty()) {
                    clearOfflinePackFallbackState()
                    emitTranscriptIfChanged(composeSessionTranscript(committedTranscript, best))
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        return recognizer
    }

    private fun emitTranscriptIfChanged(fullTranscript: String) {
        if (fullTranscript.isEmpty() || fullTranscript == lastEmittedTranscript) return
        lastEmittedTranscript = fullTranscript
        latestTranscript = fullTranscript
        runOnMainThread {
            if (!isFinalized.get()) {
                channelVoiceDictation?.invokeMethod(
                    AndroidVoiceCaptureHelper.METHOD_ON_TRANSCRIPT_DELTA,
                    fullTranscript
                )
            }
        }
    }

    fun stopAndFinalize(result: MethodChannel.Result) {
        if (!stopRequested.compareAndSet(false, true)) {
            runOnMainThread {
                result.success(
                    mapOf(
                        AndroidVoiceCaptureHelper.KEY_TRANSCRIPT to latestTranscript,
                        AndroidVoiceCaptureHelper.KEY_FILENAME to
                            AndroidVoiceCaptureHelper.DEFAULT_RECORDING_FILENAME
                    )
                )
            }
            return
        }
        pendingStopResult = result
        isRunning.set(false)
        cancelPendingRestart()
        synchronized(uiPcmLock) { uiPcmBuffer.reset() }
        stopAudioRecordSafely()

        val worker = captureThread
        captureThread = null
        val writer = pipeWriterThread
        pipeWriterThread = null
        if (worker != null || writer != null) {
            Thread(
                {
                    if (worker != null) {
                        try {
                            worker.join(AndroidVoiceCaptureHelper.AUDIO_THREAD_JOIN_TIMEOUT_MS)
                        } catch (err: InterruptedException) {
                            Thread.currentThread().interrupt()
                            Log.d(LOG_TAG, "Interrupted while joining AudioRecord capture thread: ${err.message}")
                        }
                    }
                    // Signal clean EOF to SpeechRecognizer first; if recognizer stalled on a full pipe,
                    // close pipeReadFd after brief drain timeout to force immediate EPIPE unblock.
                    pipeWriterOpen.set(false)
                    if (writer != null) {
                        try {
                            writer.join(AndroidVoiceCaptureHelper.PIPE_WRITER_DRAIN_TIMEOUT_MS)
                        } catch (err: InterruptedException) {
                            Thread.currentThread().interrupt()
                            Log.d(LOG_TAG, "Interrupted waiting for pipe writer drain: ${err.message}")
                        }
                        if (writer.isAlive) {
                            closePipeReadSafely()
                            pipeQueue.clear()
                            writer.interrupt()
                            try {
                                writer.join(AndroidVoiceCaptureHelper.PIPE_WRITER_FORCE_JOIN_TIMEOUT_MS)
                            } catch (err: InterruptedException) {
                                Thread.currentThread().interrupt()
                                Log.d(LOG_TAG, "Interrupted joining force-unblocked pipe writer: ${err.message}")
                            }
                        }
                    }
                    mainHandler.post { finishStopOnMainThread(result) }
                },
                AndroidVoiceCaptureHelper.stopperThreadName()
            ).apply {
                isDaemon = true
                start()
            }
        } else {
            runOnMainThread { finishStopOnMainThread(result) }
        }
    }

    private fun finishStopOnMainThread(result: MethodChannel.Result) {
        if (isFinalized.get()) return
        val recognizer = speechRecognizer
        if (recognizer != null && !finalResultDelivered.get()) {
            val timeoutRunnable = Runnable { finalizeResponseOnMainThread(result) }
            pendingFinalizeRunnable = timeoutRunnable
            onFinalResultsOrError = {
                mainHandler.removeCallbacks(timeoutRunnable)
                pendingFinalizeRunnable = null
                finalizeResponseOnMainThread(result)
            }
            try {
                recognizer.stopListening()
                mainHandler.postDelayed(
                    timeoutRunnable,
                    AndroidVoiceCaptureHelper.FINAL_RESULTS_WAIT_TIMEOUT_MS
                )
                return
            } catch (err: Exception) {
                Log.d(LOG_TAG, "SpeechRecognizer.stopListening() skipped: ${err.message}")
                mainHandler.removeCallbacks(timeoutRunnable)
                pendingFinalizeRunnable = null
                onFinalResultsOrError = null
            }
        }
        finalizeResponseOnMainThread(result)
    }

    private fun finalizeResponseOnMainThread(result: MethodChannel.Result) {
        if (!isFinalized.compareAndSet(false, true)) return
        cancelPendingRestart()
        pendingFinalizeRunnable?.let { mainHandler.removeCallbacks(it) }
        pendingFinalizeRunnable = null
        pendingStopResult = null
        onFinalResultsOrError = null
        destroySpeechRecognizerSafely()
        closePipeReadSafely()

        val pcmBytes = synchronized(pcmLock) { pcmBuffer.toByteArray() }
        val payload = mutableMapOf<String, Any>(
            AndroidVoiceCaptureHelper.KEY_TRANSCRIPT to latestTranscript,
            AndroidVoiceCaptureHelper.KEY_FILENAME to
                AndroidVoiceCaptureHelper.DEFAULT_RECORDING_FILENAME
        )
        val diagnostic = lastDiagnosticError
        if (latestTranscript.isEmpty() && !diagnostic.isNullOrBlank()) {
            payload[AndroidVoiceCaptureHelper.KEY_DIAGNOSTIC_ERROR] = diagnostic
        }
        if (pcmBytes.isNotEmpty()) {
            payload[AndroidVoiceCaptureHelper.KEY_WAV_BYTES] =
                AndroidVoiceCaptureHelper.encodePcm16MonoWav(
                    pcmBytes = pcmBytes,
                    sampleRateHz = AndroidVoiceCaptureHelper.SAMPLE_RATE_HZ
                )
        }
        result.success(payload)
    }

    /**
     * Non-blocking abort safe to call on the Android UI main thread: signals stop flags,
     * unblocks `AudioRecord.read()` and any full pipe `write()` via `closePipeReadSafely()`,
     * and lets background worker `finally` blocks release hardware resources without main-thread joins.
     */
    fun abortAndRelease(deliverPendingResult: Boolean = true) {
        stopRequested.set(true)
        isRunning.set(false)
        cancelPendingRestart()
        synchronized(uiPcmLock) { uiPcmBuffer.reset() }
        stopAudioRecordSafely()
        signalPipeWriterShutdown(forceCloseReadEnd = true)
        captureThread = null
        pipeWriterThread = null

        runOnMainThread {
            val waitingResult = pendingStopResult
            if (deliverPendingResult && waitingResult != null && !isFinalized.get()) {
                finalizeResponseOnMainThread(waitingResult)
                return@runOnMainThread
            }
            isFinalized.set(true)
            pendingFinalizeRunnable?.let { mainHandler.removeCallbacks(it) }
            pendingFinalizeRunnable = null
            pendingStopResult = null
            onFinalResultsOrError = null
            destroySpeechRecognizerSafely()
            closePipeReadSafely()
        }
    }

    private fun signalPipeWriterShutdown(forceCloseReadEnd: Boolean) {
        pipeGeneration.incrementAndGet()
        pipeWriterOpen.set(false)
        pipeQueue.clear()
        if (forceCloseReadEnd) {
            closePipeReadSafely()
        }
        pipeWriterThread?.interrupt()
    }

    private fun stopAudioRecordSafely() {
        val record = audioRecord ?: return
        try {
            if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                record.stop()
            }
        } catch (err: Exception) {
            Log.d(LOG_TAG, "AudioRecord.stop() cleanup skipped: ${err.message}")
        }
    }

    private fun releaseUnstartedAudioRecord(record: AudioRecord) {
        try {
            record.release()
        } catch (err: Exception) {
            Log.d(LOG_TAG, "Unstarted AudioRecord.release() cleanup skipped: ${err.message}")
        }
    }

    private fun closePipeReadSafely() {
        val fd = synchronized(pipeReadLock) {
            val current = pipeReadFd
            pipeReadFd = null
            current
        }
        if (fd != null) {
            try {
                fd.close()
            } catch (err: IOException) {
                Log.d(LOG_TAG, "Pipe read fd close skipped: ${err.message}")
            }
        }
    }

    private fun closeLocalPipeEnds(
        readEnd: ParcelFileDescriptor?,
        writeEnd: ParcelFileDescriptor?,
        writeStream: OutputStream?
    ) {
        if (readEnd != null) {
            try {
                readEnd.close()
            } catch (err: IOException) {
                Log.d(LOG_TAG, "Local pipe read fd close skipped: ${err.message}")
            }
        }
        if (writeStream != null) {
            try {
                writeStream.close()
            } catch (err: IOException) {
                Log.d(LOG_TAG, "Pipe write stream close skipped: ${err.message}")
            }
        } else if (writeEnd != null) {
            try {
                writeEnd.close()
            } catch (err: IOException) {
                Log.d(LOG_TAG, "Pipe write fd close skipped: ${err.message}")
            }
        }
    }

    private fun destroySpeechRecognizerSafely() {
        val recognizer = speechRecognizer
        speechRecognizer = null
        if (recognizer != null) {
            try {
                recognizer.destroy()
            } catch (err: Exception) {
                Log.d(LOG_TAG, "SpeechRecognizer.destroy() cleanup skipped: ${err.message}")
            }
        }
    }

    private fun formatEffectiveErrorMessage(error: Int, message: String): String {
        val initialOfflineCode = initialOfflinePackErrorCode
        return if (initialOfflineCode != null && !isOfflineLanguagePackError(error)) {
            "${mapSpeechRecognizerError(initialOfflineCode)}" +
                "${AndroidVoiceCaptureHelper.MSG_ERROR_ONLINE_FALLBACK_INFIX}$message"
        } else {
            message
        }
    }

    companion object {
        private const val LOG_TAG = "AndroidVoiceSession"

        private fun isOfflineLanguagePackError(error: Int): Boolean =
            error == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ||
                error == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE

        private fun extractBestRecognitionText(bundle: Bundle?): String =
            bundle
                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()
                ?.trim()
                ?: ""

        internal fun composeSessionTranscript(committed: String, current: String): String =
            AndroidVoiceCaptureSupport.composeSessionTranscript(committed, current)

        internal fun mapSpeechRecognizerError(error: Int): String =
            AndroidVoiceCaptureSupport.mapSpeechRecognizerError(error)
    }
}
