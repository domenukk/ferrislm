import "../constants/string_constants.dart";
import "host_device_models.dart";

/// Callback signature for invoking platform methods and decoding responses.
typedef HostChannelInvoker = Future<HostBridgeResult<T>> Function<R, T>(
  String method,
  Map<String, Object?>? arguments,
  T Function(R raw) decode,
);

/// Coordinates external OS app intents, Android broadcast receivers, iOS shortcuts,
/// Live Activities, and inbound AI intent handling (`L139.A.5`, `L139.F.1`).
class HostDevicePlatformIntentsCoordinator {
  final HostChannelInvoker _invoker;

  /// Creates a [HostDevicePlatformIntentsCoordinator] with the given [invoker].
  const HostDevicePlatformIntentsCoordinator({
    required HostChannelInvoker invoker,
  }) : _invoker = invoker;

  /// Launches an external OS app intent (`mailto:`, `tel:`, `sms:`, `maps:`, `https://`, or `share_file`).
  Future<HostBridgeResult<bool>> openAppIntent({
    required String uri,
    String? kind,
    String? recipient,
    String? subject,
    String? body,
  }) {
    return _invoker<bool, bool>(
      StringConstants.methodAppOpenIntent,
      <String, Object?>{
        'uri': uri,
        if (kind != null) 'kind': kind,
        'recipient': recipient,
        'subject': subject,
        'body': body,
      },
      (bool launched) => launched,
    );
  }

  /// Canonical alias for [openAppIntent] matching Rust `ExternalIntentSpec` (`L139.A.5`).
  Future<HostBridgeResult<bool>> launchExternalIntent({
    required String targetUri,
    String? kind,
    String? title,
    String? body,
  }) =>
      openAppIntent(
        uri: targetUri,
        kind: kind,
        subject: title,
        body: body,
      );

  /// Dispatches an Android Intent or PackageManager query (`android_intent`).
  Future<HostBridgeResult<Map<Object?, Object?>>> dispatchAndroidIntent({
    required String action,
    String mode = 'start_activity',
    String? intentId,
    String? packageName,
    String? componentName,
    String? dataUri,
    String? mimeType,
    List<String> categories = const <String>[],
    Map<String, Object?> extras = const <String, Object?>{},
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        'android_intent',
        <String, Object?>{
          'mode': mode,
          'action': action,
          if (intentId != null) 'intent_id': intentId,
          'package_name': packageName,
          'component_name': componentName,
          'data_uri': dataUri,
          'mime_type': mimeType,
          'categories': categories,
          'extras': extras,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Dynamically subscribes to Android `BroadcastReceiver` actions (`android_broadcast_subscribe`).
  Future<HostBridgeResult<Map<Object?, Object?>>> subscribeAndroidBroadcasts({
    required List<String> actions,
    List<String> categories = const <String>[],
    int minIntervalMs = 250,
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        'android_broadcast_subscribe',
        <String, Object?>{
          'actions': actions,
          if (categories.isNotEmpty) 'categories': categories,
          'min_interval_ms': minIntervalMs,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Invokes an Apple Shortcut on iOS or macOS (`ios_shortcut`).
  Future<HostBridgeResult<Map<Object?, Object?>>> invokeIosShortcut({
    required String name,
    String? intentId,
    Map<String, Object?> input = const <String, Object?>{},
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        'ios_shortcut',
        <String, Object?>{
          'name': name,
          if (intentId != null) 'intent_id': intentId,
          'input': input,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Starts, updates, or ends an iOS Lock Screen / Dynamic Island Live Activity (`ios_live_activity`).
  Future<HostBridgeResult<Map<Object?, Object?>>> updateIosLiveActivity({
    required String activityId,
    required String operation,
    required String title,
    String? subtitle,
    double? progress,
    String? badgeText,
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        'ios_live_activity',
        <String, Object?>{
          'activity_id': activityId,
          'operation': operation,
          'title': title,
          'subtitle': subtitle,
          'progress': progress,
          'badge_text': badgeText,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Polls buffered Android broadcast events, iOS Live Activities, and inbound OS AI Intents (`mobile_events_poll`).
  Future<HostBridgeResult<Map<Object?, Object?>>> pollMobileEvents({
    bool drain = true,
    bool drainShareOnly = false,
    bool excludeShareSheet = false,
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        StringConstants.methodMobileEventsPoll,
        <String, Object?>{
          'drain': drain,
          if (drainShareOnly) 'drain_share_only': true,
          if (excludeShareSheet) 'exclude_share_sheet': true,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Selectively drains ONLY inbound `share_sheet_payload` intents (`drain_share_sheet_intents`),
  /// leaving `process_selected_text`, `assist_invocation`, `automation_trigger`, and broadcast buffers intact.
  Future<HostBridgeResult<Map<Object?, Object?>>> drainShareSheetIntents() =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        StringConstants.methodDrainShareSheetIntents,
        null,
        (Map<Object?, Object?> raw) => raw,
      );

  /// Replies to an inbound Android `ACTION_PROCESS_TEXT` or iOS Shortcut AI Intent (`ai_intent_reply`).
  Future<HostBridgeResult<Map<Object?, Object?>>> replyAiIntent({
    required String intentId,
    String? replacementText,
    bool expectsReply = false,
    Map<String, Object?> resultExtras = const <String, Object?>{},
  }) =>
      _invoker<Map<Object?, Object?>, Map<Object?, Object?>>(
        'ai_intent_reply',
        <String, Object?>{
          'intent_id': intentId,
          'replacement_text': replacementText,
          'expects_reply': expectsReply,
          if (resultExtras.isNotEmpty) 'result_extras': resultExtras,
        },
        (Map<Object?, Object?> raw) => raw,
      );

  /// Queries Android Termux bridge package, permissions, and directory status (`termux_bridge_status`).
  Future<HostBridgeResult<TermuxBridgeStatus>> queryTermuxBridgeStatus() =>
      _invoker<Map<Object?, Object?>, TermuxBridgeStatus>(
        StringConstants.methodTermuxBridgeStatus,
        null,
        (Map<Object?, Object?> raw) => TermuxBridgeStatus.fromWire(raw),
      );

  /// Dispatches a command to Android Termux RunCommandService IPC (`termux_run_command`).
  Future<HostBridgeResult<TermuxRunCommandResult>> executeTermuxRunCommand({
    required String command,
    String? workdir,
    bool background = true,
    Map<String, String> env = const <String, String>{},
  }) =>
      _invoker<Map<Object?, Object?>, TermuxRunCommandResult>(
        StringConstants.methodTermuxRunCommand,
        <String, Object?>{
          'command': command,
          'workdir': workdir,
          'background': background,
          if (env.isNotEmpty) 'env': env,
        },
        (Map<Object?, Object?> raw) => TermuxRunCommandResult.fromWire(raw),
      );
}
