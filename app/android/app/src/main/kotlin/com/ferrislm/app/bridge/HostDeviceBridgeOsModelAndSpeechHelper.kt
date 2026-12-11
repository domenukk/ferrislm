package com.ferrislm.app.bridge

import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Future

internal object HostDeviceBridgeOsModelAndSpeechHelper {
    private const val LOG_TAG = "HostDeviceBridgeOsModel"
    private const val RUNTIME_KIND_ANDROID_AICORE = "android_ai_core_gemini_nano"
    private const val MODEL_ID_ANDROID_AICORE = "google.android-aicore.gemini-nano"

    fun handleOsLocalModelAvailability(ctx: Context, result: MethodChannel.Result) {
        if (Build.VERSION.SDK_INT < 34) {
            result.success(
                mapOf(
                    BridgeWireProtocol.OS_MODEL_KEY_STATUS to
                        OsLocalModelAvailabilityStatus.UNAVAILABLE.wireName,
                    BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                    BridgeWireProtocol.OS_MODEL_KEY_REASON to BridgeWireProtocol.OS_MODEL_ERR_UNSUPPORTED_OS,
                    BridgeWireProtocol.OS_MODEL_KEY_DETAIL to
                        "Android AICore requires Android 14 (API 34) or higher"
                )
            )
            return
        }
        try {
            ctx.packageManager.getPackageInfo(BridgeWireProtocol.MLKIT_GENAI_PACKAGE_AICORE, 0)
        } catch (err: Exception) {
            result.success(
                mapOf(
                    BridgeWireProtocol.OS_MODEL_KEY_STATUS to
                        OsLocalModelAvailabilityStatus.UNAVAILABLE.wireName,
                    BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                    BridgeWireProtocol.OS_MODEL_KEY_REASON to
                        BridgeWireProtocol.OS_MODEL_ERR_HARDWARE_NOT_ELIGIBLE,
                    BridgeWireProtocol.OS_MODEL_KEY_DETAIL to
                        "com.google.android.aicore package not installed (${err.message})"
                )
            )
            return
        }
        try {
            Class.forName(BridgeWireProtocol.MLKIT_GENAI_CLASS_GENERATION)
            result.success(
                mapOf(
                    BridgeWireProtocol.OS_MODEL_KEY_STATUS to
                        OsLocalModelAvailabilityStatus.AVAILABLE.wireName,
                    BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                    BridgeWireProtocol.OS_MODEL_KEY_MODEL_ID to MODEL_ID_ANDROID_AICORE,
                    BridgeWireProtocol.OS_MODEL_KEY_MAX_CONTEXT_TOKENS to
                        HostDeviceBridgePlugin.AICORE_DEFAULT_CONTEXT_TOKENS,
                    BridgeWireProtocol.OS_MODEL_KEY_SUPPORTS_GUIDED_JSON to false
                )
            )
        } catch (err: ClassNotFoundException) {
            result.success(
                mapOf(
                    BridgeWireProtocol.OS_MODEL_KEY_STATUS to
                        OsLocalModelAvailabilityStatus.UNAVAILABLE.wireName,
                    BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                    BridgeWireProtocol.OS_MODEL_KEY_REASON to
                        BridgeWireProtocol.OS_MODEL_ERR_BRIDGE_NOT_CONNECTED,
                    BridgeWireProtocol.OS_MODEL_KEY_DETAIL to
                        "ML Kit GenAI client SDK not bundled in APK (${err.message})"
                )
            )
        }
    }

    fun handleOsLocalModelGenerate(
        ctx: Context,
        call: MethodCall,
        channelCanonical: MethodChannel?,
        result: MethodChannel.Result
    ) {
        val promptId = call.argument<String>(BridgeWireProtocol.OS_MODEL_KEY_PROMPT_ID)
            ?: BridgeWireProtocol.OS_MODEL_DEFAULT_PROMPT_ID
        val requestId = call.argument<String>(BridgeWireProtocol.OS_MODEL_KEY_REQUEST_ID) ?: promptId
        val userPrompt = call.argument<String>(BridgeWireProtocol.OS_MODEL_KEY_USER_PROMPT)
        if (userPrompt.isNullOrEmpty()) {
            result.error(BridgeWireProtocol.OS_MODEL_ERR_INVALID_ARGS, "user_prompt is required", promptId)
            return
        }
        val systemInstructions = call.argument<String>(BridgeWireProtocol.OS_MODEL_KEY_SYSTEM_INSTRUCTIONS)
        val fullPrompt = if (!systemInstructions.isNullOrBlank()) {
            "$systemInstructions\n\n$userPrompt"
        } else {
            userPrompt
        }
        if (Build.VERSION.SDK_INT < 34) {
            result.error(
                BridgeWireProtocol.OS_MODEL_ERR_UNSUPPORTED_OS,
                "Android AICore requires Android 14 (API 34) or higher",
                promptId
            )
            return
        }
        Thread {
            try {
                ctx.packageManager.getPackageInfo(BridgeWireProtocol.MLKIT_GENAI_PACKAGE_AICORE, 0)
                val generationClass = Class.forName(BridgeWireProtocol.MLKIT_GENAI_CLASS_GENERATION)
                val client = generationClass
                    .getMethod(BridgeWireProtocol.MLKIT_GENAI_METHOD_GET_CLIENT)
                    .invoke(null)
                if (client == null) {
                    Handler(Looper.getMainLooper()).post {
                        result.error(
                            BridgeWireProtocol.OS_MODEL_ERR_RUNTIME_UNAVAILABLE,
                            "ML Kit GenAI Generation.getClient() returned null",
                            promptId
                        )
                    }
                    return@Thread
                }
                val generateMethod = client.javaClass.methods.firstOrNull { m ->
                    MlKitGenAiGenerateMethod.fromWire(m.name) != null &&
                        m.parameterTypes.size == 1 &&
                        m.parameterTypes[0].isAssignableFrom(String::class.java)
                }
                if (generateMethod == null) {
                    Handler(Looper.getMainLooper()).post {
                        result.error(
                            BridgeWireProtocol.OS_MODEL_ERR_RUNTIME_UNAVAILABLE,
                            "ML Kit GenAI client does not expose generateContent(String)",
                            promptId
                        )
                    }
                    return@Thread
                }
                val rawOutcome = generateMethod.invoke(client, fullPrompt)
                val resolvedObj = if (rawOutcome != null &&
                    rawOutcome.javaClass.name.contains(BridgeWireProtocol.GMS_TASK_CLASS_MARKER)
                ) {
                    val tasksClass = Class.forName(BridgeWireProtocol.GMS_CLASS_TASKS)
                    val taskInterface = Class.forName(BridgeWireProtocol.GMS_CLASS_TASK)
                    tasksClass.getMethod(BridgeWireProtocol.GMS_METHOD_AWAIT, taskInterface)
                        .invoke(null, rawOutcome)
                } else if (rawOutcome is Future<*>) {
                    rawOutcome.get()
                } else {
                    rawOutcome
                }
                val completionText = extractMlKitGenAiText(resolvedObj)
                if (completionText.isBlank()) {
                    Handler(Looper.getMainLooper()).post {
                        result.error(
                            BridgeWireProtocol.OS_MODEL_ERR_GENERATION_FAILED,
                            "Android AICore returned empty completion for prompt '$promptId'",
                            promptId
                        )
                    }
                    return@Thread
                }
                Handler(Looper.getMainLooper()).post {
                    channelCanonical?.invokeMethod(
                        OsLocalModelStreamEvent.DELTA.callbackMethod,
                        mapOf(
                            BridgeWireProtocol.OS_MODEL_KEY_EVENT to OsLocalModelStreamEvent.DELTA.wireName,
                            BridgeWireProtocol.OS_MODEL_KEY_REQUEST_ID to requestId,
                            BridgeWireProtocol.OS_MODEL_KEY_PROMPT_ID to promptId,
                            BridgeWireProtocol.OS_MODEL_KEY_DELTA to completionText,
                            BridgeWireProtocol.OS_MODEL_KEY_ACCUMULATED to completionText,
                            BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                            BridgeWireProtocol.OS_MODEL_KEY_MODEL_ID to MODEL_ID_ANDROID_AICORE
                        )
                    )
                    channelCanonical?.invokeMethod(
                        OsLocalModelStreamEvent.COMPLETE.callbackMethod,
                        mapOf(
                            BridgeWireProtocol.OS_MODEL_KEY_EVENT to OsLocalModelStreamEvent.COMPLETE.wireName,
                            BridgeWireProtocol.OS_MODEL_KEY_REQUEST_ID to requestId,
                            BridgeWireProtocol.OS_MODEL_KEY_PROMPT_ID to promptId,
                            BridgeWireProtocol.OS_MODEL_KEY_FINAL_TEXT to completionText,
                            BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                            BridgeWireProtocol.OS_MODEL_KEY_MODEL_ID to MODEL_ID_ANDROID_AICORE
                        )
                    )
                    result.success(
                        mapOf(
                            BridgeWireProtocol.OS_MODEL_KEY_REQUEST_ID to requestId,
                            BridgeWireProtocol.OS_MODEL_KEY_PROMPT_ID to promptId,
                            BridgeWireProtocol.OS_MODEL_KEY_COMPLETION_TEXT to completionText,
                            BridgeWireProtocol.OS_MODEL_KEY_RUNTIME_KIND to RUNTIME_KIND_ANDROID_AICORE,
                            BridgeWireProtocol.OS_MODEL_KEY_MODEL_ID to MODEL_ID_ANDROID_AICORE,
                            BridgeWireProtocol.OS_MODEL_KEY_STREAMED_CHUNKS to 1
                        )
                    )
                }
            } catch (err: Exception) {
                Handler(Looper.getMainLooper()).post {
                    channelCanonical?.invokeMethod(
                        OsLocalModelStreamEvent.ERROR.callbackMethod,
                        mapOf(
                            BridgeWireProtocol.OS_MODEL_KEY_EVENT to OsLocalModelStreamEvent.ERROR.wireName,
                            BridgeWireProtocol.OS_MODEL_KEY_REQUEST_ID to requestId,
                            BridgeWireProtocol.OS_MODEL_KEY_PROMPT_ID to promptId,
                            BridgeWireProtocol.OS_MODEL_KEY_MESSAGE to
                                (err.message ?: "Android AICore generation failed")
                        )
                    )
                    result.error(
                        BridgeWireProtocol.OS_MODEL_ERR_RUNTIME_UNAVAILABLE,
                        "Android AICore / ML Kit GenAI unavailable: ${err.message}",
                        promptId
                    )
                }
            }
        }.start()
    }

    private fun extractMlKitGenAiText(responseObj: Any?): String {
        if (responseObj == null) return ""
        if (responseObj is String) return responseObj
        try {
            val textMethod = responseObj.javaClass.methods.firstOrNull {
                it.name == BridgeWireProtocol.MLKIT_GENAI_METHOD_GET_TEXT && it.parameterTypes.isEmpty()
            }
            val direct = textMethod?.invoke(responseObj) as? String
            if (!direct.isNullOrBlank()) return direct
            val candidatesMethod = responseObj.javaClass.methods.firstOrNull {
                it.name == BridgeWireProtocol.MLKIT_GENAI_METHOD_GET_CANDIDATES &&
                    it.parameterTypes.isEmpty()
            }
            val firstCandidate = (candidatesMethod?.invoke(responseObj) as? List<*>)?.firstOrNull()
            if (firstCandidate != null) {
                val candText = firstCandidate.javaClass.methods
                    .firstOrNull {
                        it.name == BridgeWireProtocol.MLKIT_GENAI_METHOD_GET_TEXT &&
                            it.parameterTypes.isEmpty()
                    }
                    ?.invoke(firstCandidate) as? String
                if (!candText.isNullOrBlank()) return candText
            }
        } catch (err: Exception) {
            Log.w(LOG_TAG, "extractMlKitGenAiText reflection failed: ${err.message}")
            return ""
        }
        return responseObj.toString()
    }

    fun startSpeechRecognition(
        ctx: Context,
        previousSession: AndroidVoiceRecorderSession?,
        channelVoiceDictation: MethodChannel?,
        onSessionCreated: (AndroidVoiceRecorderSession) -> Unit,
        result: MethodChannel.Result
    ) {
        previousSession?.abortAndRelease()
        val session = AndroidVoiceRecorderSession(channelVoiceDictation)
        onSessionCreated(session)
        session.start(ctx, result)
    }

    fun stopSpeechRecognition(
        session: AndroidVoiceRecorderSession?,
        result: MethodChannel.Result
    ) {
        if (session == null) {
            Handler(Looper.getMainLooper()).post {
                result.success(
                    mapOf(
                        AndroidVoiceCaptureHelper.KEY_TRANSCRIPT to "",
                        AndroidVoiceCaptureHelper.KEY_FILENAME to
                            AndroidVoiceCaptureHelper.DEFAULT_RECORDING_FILENAME
                    )
                )
            }
            return
        }
        session.stopAndFinalize(result)
    }
}
