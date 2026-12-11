package com.ferrislm.app.bridge

import java.io.File
import java.util.Locale

/**
 * Strongly-typed wire enums, shared method/argument keys, and path helpers for
 * Android Flutter `MethodChannel` and JNI bridges across `com.ferrislm.app`.
 */
internal object BridgeWireProtocol {
    // HeadlessWebViewBridge JSON wire keys, prefixes, and media constants
    const val WEBVIEW_KEY_OK = "ok"
    const val WEBVIEW_KEY_ERROR = "error"
    const val WEBVIEW_KEY_ACTION = "action"
    const val WEBVIEW_KEY_SESSION_ID = "session_id"
    const val WEBVIEW_KEY_HTML = "html"
    const val WEBVIEW_KEY_URL = "url"
    const val WEBVIEW_KEY_FILE_PATH = "file_path"
    const val WEBVIEW_KEY_WORKSPACE_ROOT = "workspace_root"
    const val WEBVIEW_KEY_ALLOW_EXTERNAL_NAVIGATION = "allow_external_navigation"
    const val WEBVIEW_KEY_SELECTOR = "selector"
    const val WEBVIEW_KEY_X = "x"
    const val WEBVIEW_KEY_Y = "y"
    const val WEBVIEW_KEY_VALUE = "value"
    const val WEBVIEW_KEY_DELTA_X = "delta_x"
    const val WEBVIEW_KEY_DELTA_Y = "delta_y"
    const val WEBVIEW_KEY_KEY = "key"
    const val WEBVIEW_KEY_SCRIPT = "script"
    const val WEBVIEW_KEY_URL_HINT = "urlHint"
    const val WEBVIEW_KEY_JS_DELTA_X = "deltaX"
    const val WEBVIEW_KEY_JS_DELTA_Y = "deltaY"
    const val WEBVIEW_KEY_SCREENSHOT_DATA_URL = "screenshot_data_url"
    const val WEBVIEW_DATA_URI_PNG_PREFIX = "data:image/png;base64,"
    const val WEBVIEW_ABOUT_BLANK_URL = "about:blank"
    const val WEBVIEW_MIME_TEXT_HTML = "text/html"
    const val WEBVIEW_MIME_TEXT_PLAIN = "text/plain"
    const val WEBVIEW_CHARSET_UTF8 = "UTF-8"
    const val WEBVIEW_CHARSET_UTF8_LOWER = "utf-8"
    const val WEBVIEW_REASON_FORBIDDEN = "Forbidden"
    const val LOCALHOST_SUBDOMAIN_SUFFIX = ".localhost"
    const val LOCAL_TLD_SUFFIX = ".local"
    const val INTERNAL_TLD_SUFFIX = ".internal"
    const val INSTANCE_DATA_SUBDOMAIN_SUFFIX = ".instance-data"
    val RESTRICTED_HOST_SUFFIXES: List<String> = listOf(
        LOCALHOST_SUBDOMAIN_SUFFIX,
        LOCAL_TLD_SUFFIX,
        INTERNAL_TLD_SUFFIX,
        INSTANCE_DATA_SUBDOMAIN_SUFFIX
    )
    const val HEX_LITERAL_PREFIX = "0x"
    const val IPV6_BRACKET_OPEN = '['
    const val IPV6_BRACKET_CLOSE = ']'

    // MainActivity runtime permissions, TTS, and memory limiter markers
    const val PERM_ARG_ANDROID_PERMISSIONS = "androidPermissions"
    const val PERM_ARG_KIND = "kind"
    const val PERM_DEFAULT_KIND = "permission"
    const val PERM_KEY_STATUS = "status"
    const val PERM_KEY_KIND = "kind"
    const val PERM_KEY_MESSAGE = "message"
    const val TTS_ARG_RATE = "rate"
    const val TTS_ARG_TEXT = "text"
    const val MEMORY_LIMITER_ANON_SWAP_MARKER = "MemoryLimiter:AnonSwap"

    // AndroidKeystoreChannelHandler arguments, error codes, and log tag
    const val KEYSTORE_ARG_KEY = "key"
    const val KEYSTORE_ARG_VALUE = "value"
    const val KEYSTORE_ERR_OPERATION = "KEYSTORE_ERROR"
    const val KEYSTORE_ERR_INVALID_KEY = "INVALID_KEY"
    const val KEYSTORE_LOG_TAG = "FerrisLM"

    // HostDeviceBridgeOsModelAndSpeechHelper wire keys, error codes, and reflection symbols
    const val OS_MODEL_KEY_STATUS = "status"
    const val OS_MODEL_KEY_RUNTIME_KIND = "runtime_kind"
    const val OS_MODEL_KEY_REASON = "reason"
    const val OS_MODEL_KEY_DETAIL = "detail"
    const val OS_MODEL_KEY_MODEL_ID = "model_id"
    const val OS_MODEL_KEY_MAX_CONTEXT_TOKENS = "max_context_tokens"
    const val OS_MODEL_KEY_SUPPORTS_GUIDED_JSON = "supports_guided_json"
    const val OS_MODEL_KEY_PROMPT_ID = "prompt_id"
    const val OS_MODEL_KEY_REQUEST_ID = "request_id"
    const val OS_MODEL_KEY_USER_PROMPT = "user_prompt"
    const val OS_MODEL_KEY_SYSTEM_INSTRUCTIONS = "system_instructions"
    const val OS_MODEL_KEY_EVENT = "event"
    const val OS_MODEL_KEY_DELTA = "delta"
    const val OS_MODEL_KEY_ACCUMULATED = "accumulated"
    const val OS_MODEL_KEY_FINAL_TEXT = "final_text"
    const val OS_MODEL_KEY_COMPLETION_TEXT = "completion_text"
    const val OS_MODEL_KEY_STREAMED_CHUNKS = "streamed_chunks"
    const val OS_MODEL_KEY_MESSAGE = "message"
    const val OS_MODEL_DEFAULT_PROMPT_ID = "prompt_0"
    const val OS_MODEL_ERR_INVALID_ARGS = "invalid_args"
    const val OS_MODEL_ERR_UNSUPPORTED_OS = "unsupported_os_version"
    const val OS_MODEL_ERR_HARDWARE_NOT_ELIGIBLE = "hardware_not_eligible"
    const val OS_MODEL_ERR_BRIDGE_NOT_CONNECTED = "bridge_not_connected"
    const val OS_MODEL_ERR_RUNTIME_UNAVAILABLE = "runtime_unavailable"
    const val OS_MODEL_ERR_GENERATION_FAILED = "generation_failed"
    const val MLKIT_GENAI_PACKAGE_AICORE = "com.google.android.aicore"
    const val MLKIT_GENAI_CLASS_GENERATION = "com.google.mlkit.genai.prompt.Generation"
    const val MLKIT_GENAI_METHOD_GET_CLIENT = "getClient"
    const val MLKIT_GENAI_METHOD_GET_TEXT = "getText"
    const val MLKIT_GENAI_METHOD_GET_CANDIDATES = "getCandidates"
    const val GMS_CLASS_TASKS = "com.google.android.gms.tasks.Tasks"
    const val GMS_CLASS_TASK = "com.google.android.gms.tasks.Task"
    const val GMS_METHOD_AWAIT = "await"
    const val GMS_TASK_CLASS_MARKER = "Task"

    // HostDeviceBridgePlugin shared wire keys, intent arguments, and event envelope fields
    const val TERMUX_ARG_COMMAND = "command"
    const val TERMUX_ARG_WORKDIR = "workdir"
    const val TERMUX_ARG_BACKGROUND = "background"
    const val TERMUX_ARG_ENV = "env"
    const val INTENT_ARG_MODE = "mode"
    const val MEDIA_ARG_KIND = "media_kind"
    const val MEDIA_ARG_TYPE = "media_type"
    const val MEDIA_ARG_SHORT_KIND = "kind"
    const val MEDIA_ARG_OUTPUT_PATH = "output_path"
    const val MEDIA_ARG_PATH = "path"
    const val AUDIO_M4A_FILE_EXTENSION = ".m4a"
    const val KEY_BROADCAST_EVENTS = "broadcast_events"
    const val KEY_PENDING_AI_INTENTS = "pending_ai_intents"
    const val KEY_LIVE_ACTIVITIES = "live_activities"
    const val ARG_DRAIN = "drain"
    const val ARG_DRAIN_SHARE_ONLY = "drain_share_only"
    const val METHOD_ON_SHARE_INTENT_READY = "onShareIntentReady"
    const val METHOD_ON_ASSIST_INTENT_READY = "onAssistIntentReady"
    const val KEY_SOURCE_PACKAGE = "source_package"
    const val KEY_INSTRUCTION = "instruction"
    const val KEY_SELECTED_TEXT = "selected_text"
    const val KEY_SHARED_URIS = "shared_uris"
    const val KEY_EXTRAS = "extras"
    const val KEY_EXPECTS_REPLY = "expects_reply"
    const val KEY_ASSIST_ACTION = "action"
    const val KEY_ASSIST_VOICE = "voice"
    const val KEY_ASSIST_PACKAGE = "assist_package"
    const val DEFAULT_ASSIST_INSTRUCTION = "assist_invocation"
    const val DEFAULT_VOICE_ASSIST_INSTRUCTION = "voice_assist_invocation"
    const val UNKNOWN_SOURCE_PACKAGE = "unknown"
    const val FLM_CHAT_DEEPLINK_PREFIX = "flm://chat?prompt="
    const val INTERNAL_ACTION_PREFIX = "com.ferrislm."
    const val FILE_URI_PREFIX = "file://"
    const val EXTRA_SMS_BODY = "sms_body"
    const val ERR_INVALID_ARGS = "INVALID_ARGS"
    const val ERR_INTENT_BLOCKED = "INTENT_BLOCKED"
    const val ERR_INTENT_FAILED = "INTENT_FAILED"
    const val SANDBOX_WEBVIEW_VIEW_TYPE = "com.ferrislm.app/sandbox_webview"
    const val SANDBOX_WEBVIEW_CHANNEL_PREFIX = "com.ferrislm.app/sandbox_webview_"
    const val SANDBOX_WEBVIEW_OBSERVER_JS_NAME = "flmObserverChannel"
    const val SANDBOX_WEBVIEW_CALLBACK_EVENT = "onObserverEvent"
    const val SANDBOX_WEBVIEW_ARG_HTML = "html"
    const val SANDBOX_WEBVIEW_ARG_COMMAND_JSON = "commandJson"
    const val SANDBOX_WEBVIEW_MIME_HTML = "text/html"
    const val SANDBOX_WEBVIEW_ENCODING_UTF8 = "utf-8"
    const val SANDBOX_WEBVIEW_ABOUT_BLANK = "about:blank"
    const val SANDBOX_WEBVIEW_SCHEME_DATA = "data"
    const val SANDBOX_WEBVIEW_SCHEME_BLOB = "blob"
    const val SANDBOX_WEBVIEW_SCHEME_ABOUT = "about"
    const val SANDBOX_WEBVIEW_MAX_EVENT_CHARS = 262_144
    private const val PACKAGE_SEPARATOR = '.'

    /** Returns `true` when [candidatePath] is strictly inside [trimmedRoot] on a directory boundary. */
    fun isStrictChildOfNormalizedRoot(candidatePath: String, trimmedRoot: String): Boolean {
        return candidatePath.length > trimmedRoot.length &&
            candidatePath[trimmedRoot.length] == File.separatorChar &&
            candidatePath.startsWith(trimmedRoot)
    }

    /**
     * Returns `true` when [candidatePath] equals [trimmedRoot] (already stripped of trailing
     * [File.separatorChar]) or is strictly inside it on a directory boundary.
     */
    fun isPathAtOrInsideNormalizedRoot(candidatePath: String, trimmedRoot: String): Boolean {
        return candidatePath == trimmedRoot ||
            isStrictChildOfNormalizedRoot(candidatePath, trimmedRoot)
    }

    /** Returns `true` when [componentName] starts with `<packageName>.` (case-insensitive, zero-alloc). */
    fun hasPackagePrefix(componentName: String, packageName: String): Boolean {
        return componentName.length > packageName.length &&
            componentName[packageName.length] == PACKAGE_SEPARATOR &&
            componentName.startsWith(packageName, ignoreCase = true)
    }
}

internal enum class HeadlessWebViewAction(val wireName: String) {
    CLOSE_SESSION("close_session"),
    LOAD_HTML("load_html"),
    NAVIGATE("navigate"),
    SNAPSHOT("snapshot"),
    CLICK("click"),
    INPUT("input"),
    SELECT("select"),
    SCROLL("scroll"),
    PRESS_KEY("press_key"),
    HOVER("hover"),
    EVALUATE_JS("evaluate_js"),
    SCREENSHOT("screenshot");

    companion object {
        fun fromWire(raw: String?): HeadlessWebViewAction? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class WebViewUriScheme(val wireName: String) {
    ABOUT("about"),
    FILE("file"),
    HTTP("http"),
    HTTPS("https");

    val isHttpOrHttps: Boolean
        get() = this == HTTP || this == HTTPS

    companion object {
        fun fromWire(raw: String?): WebViewUriScheme? =
            raw?.lowercase(Locale.US)?.let { lowered ->
                entries.firstOrNull { it.wireName == lowered }
            }
    }
}

internal enum class LoopbackHostAlias(
    val wireName: String,
    val canonicalHost: String
) {
    IPV4_LOOPBACK("127.0.0.1", "127.0.0.1"),
    LOCALHOST("localhost", "127.0.0.1"),
    IPV6_LOOPBACK("::1", "::1"),
    IPV6_LOOPBACK_BRACKETED("[::1]", "::1");

    companion object {
        fun fromWire(raw: String?): LoopbackHostAlias? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class RestrictedLoopbackHostname(val wireName: String) {
    LOCALHOST("localhost"),
    IP6_LOCALHOST("ip6-localhost"),
    IP6_LOOPBACK("ip6-loopback");

    companion object {
        fun fromWire(raw: String?): RestrictedLoopbackHostname? =
            entries.firstOrNull { it.wireName == raw }
    }
}

/** Cloud metadata and local/internal hostnames mirroring `crates/flm-config/src/ssrf.rs`. */
internal enum class RestrictedSpecialHostname(val wireName: String) {
    METADATA_GOOGLE("metadata.google.internal"),
    METADATA("metadata"),
    INSTANCE_DATA("instance-data"),
    METADATA_TENCENT("metadata.tencentyun.com"),
    LOCAL("local"),
    INTERNAL("internal");

    companion object {
        fun fromWire(raw: String?): RestrictedSpecialHostname? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class RuntimePermissionMethod(val wireName: String) {
    CHECK_PERMISSION("checkPermission"),
    REQUEST_PERMISSION("requestPermission");

    companion object {
        fun fromWire(raw: String?): RuntimePermissionMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class RuntimePermissionStatus(val wireName: String) {
    GRANTED("granted"),
    DENIED("denied"),
    PERMANENTLY_DENIED("permanently_denied");

    companion object {
        fun fromWire(raw: String?): RuntimePermissionStatus? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class TtsChannelMethod(val wireName: String) {
    SET_SPEECH_RATE("setSpeechRate"),
    SPEAK("speak"),
    STOP("stop");

    companion object {
        fun fromWire(raw: String?): TtsChannelMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class CameraCaptureMethod(val wireName: String) {
    CAPTURE_PHOTO("capturePhoto"),
    CAPTURE_VIDEO("captureVideo");

    companion object {
        fun fromWire(raw: String?): CameraCaptureMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class MemoryLimiterMethod(val wireName: String) {
    GET_HISTORICAL_EXIT_REASONS("getHistoricalExitReasons");

    companion object {
        fun fromWire(raw: String?): MemoryLimiterMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class KeystoreMethod(val wireName: String) {
    WRITE("write"),
    READ("read"),
    DELETE("delete"),
    DELETE_ALL("deleteAll"),
    CONTAINS_KEY("containsKey"),
    READ_ALL("readAll");

    companion object {
        fun fromWire(raw: String?): KeystoreMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class HostDeviceBridgeMethod(
    val wireName: String,
    vararg val aliases: String
) {
    DEVICE_STATUS("device_status", "device_get_status"),
    DEVICE_INFO("device_info", "device_get_info"),
    CALENDAR_QUERY("calendar_query", "calendar_list_events"),
    CALENDAR_CREATE("calendar_create", "calendar_create_event"),
    CONTACTS_SEARCH("contacts_search"),
    CONTACTS_CREATE("contacts_create"),
    DEVICE_LOCATION("device_location", "device_get_location"),
    MEDIA_OCR("media_ocr"),
    HEALTH_SUMMARY("health_summary"),
    APP_OPEN_INTENT("app_open_intent"),
    ANDROID_INTENT("android_intent"),
    ANDROID_BROADCAST_SUBSCRIBE("android_broadcast_subscribe"),
    DRAIN_SHARE_SHEET_INTENTS("drain_share_sheet_intents"),
    MOBILE_EVENTS_POLL("mobile_events_poll"),
    AI_INTENT_REPLY("ai_intent_reply"),
    DEVICE_CAPTURE_MEDIA("device_capture_media"),
    DEVICE_SCHEDULE_NOTIFICATION("device_schedule_notification"),
    OS_LOCAL_MODEL_AVAILABILITY("os_local_model_availability"),
    OS_LOCAL_MODEL_GENERATE("os_local_model_generate", "os_local_model_stream"),
    SPEECH_TO_TEXT_START("startRecording", "speech_to_text_start"),
    SPEECH_TO_TEXT_STOP("stopRecording", "speech_to_text_stop"),
    SPEECH_TO_TEXT_TRANSCRIBE("transcribeWav", "speech_to_text_transcribe"),
    OPEN_VOICE_INPUT_SETTINGS(
        AndroidVoiceCaptureHelper.METHOD_OPEN_VOICE_INPUT_SETTINGS,
        AndroidVoiceCaptureHelper.METHOD_OPEN_VOICE_INPUT_SETTINGS_SNAKE
    ),
    TERMUX_BRIDGE_STATUS("termux_bridge_status"),
    TERMUX_RUN_COMMAND("termux_run_command");

    fun matches(raw: String?): Boolean =
        raw != null && (wireName == raw || aliases.any { it == raw })

    companion object {
        fun fromWire(raw: String?): HostDeviceBridgeMethod? =
            entries.firstOrNull { it.matches(raw) }
    }
}

internal enum class AndroidIntentDispatchMode(val wireName: String) {
    START_ACTIVITY("start_activity"),
    QUERY_HANDLERS("query_handlers"),
    SEND_BROADCAST("send_broadcast"),
    START_ACTIVITY_FOR_RESULT("start_activity_for_result");

    companion object {
        fun fromWire(raw: String?): AndroidIntentDispatchMode? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class CaptureMediaKind(
    val wireName: String,
    val defaultFilename: String
) {
    IMAGE("image", "capture.jpg"),
    AUDIO("audio", "capture.m4a");

    companion object {
        fun fromWire(raw: String?): CaptureMediaKind? =
            raw?.lowercase(Locale.US)?.let { lowered ->
                entries.firstOrNull { it.wireName == lowered }
            }
    }
}

internal enum class MlKitGenAiGenerateMethod(val wireName: String) {
    GENERATE_CONTENT("generateContent"),
    RUN_INFERENCE("runInference");

    companion object {
        fun fromWire(raw: String?): MlKitGenAiGenerateMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class OsLocalModelAvailabilityStatus(val wireName: String) {
    AVAILABLE("available"),
    UNAVAILABLE("unavailable");

    companion object {
        fun fromWire(raw: String?): OsLocalModelAvailabilityStatus? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class OsLocalModelStreamEvent(
    val wireName: String,
    val callbackMethod: String
) {
    DELTA("delta", "onOsModelStreamDelta"),
    COMPLETE("complete", "onOsModelStreamComplete"),
    ERROR("error", "onOsModelStreamError");

    companion object {
        fun fromWire(raw: String?): OsLocalModelStreamEvent? =
            entries.firstOrNull { it.wireName == raw }
    }
}

internal enum class AppOpenIntentKind(private vararg val wireNames: String) {
    SHARE_FILE("share_file", "sharefile");

    companion object {
        fun fromWire(raw: String?): AppOpenIntentKind? =
            raw?.let { candidate -> entries.firstOrNull { candidate in it.wireNames } }
    }
}

internal enum class AppOpenUriScheme(private vararg val schemes: String) {
    MAILTO("mailto"),
    SMS("sms", "smsto"),
    TEL("tel");

    companion object {
        fun fromWire(raw: String?): AppOpenUriScheme? =
            raw?.let { candidate -> entries.firstOrNull { candidate in it.schemes } }
    }
}

internal enum class SandboxWebViewMethod(val wireName: String) {
    UPDATE_SRC_DOC("updateSrcDoc"),
    POST_COMMAND("postCommand"),
    DISPOSE("dispose");

    companion object {
        fun fromWire(raw: String?): SandboxWebViewMethod? =
            entries.firstOrNull { it.wireName == raw }
    }
}
