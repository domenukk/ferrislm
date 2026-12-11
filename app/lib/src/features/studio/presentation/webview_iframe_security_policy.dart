import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;

import '../models/webview_observation_event.dart';

/// Hardened `<iframe sandbox>` flags for untrusted Studio HTML surfaces (`[S-03]`).
///
/// Deliberately omits `allow-same-origin` (isolates iframe to opaque `null` origin)
/// and `allow-modals` (prevents synchronous `alert()`/`confirm()`/`prompt()` UI lockups).
const String kWebSandboxIframeAllowFlags =
    'allow-scripts allow-forms allow-popups';

/// Explicit allowlist of `<iframe sandbox>` tokens permitted on Studio preview iframes.
const Set<String> kAllowedWebSandboxIframeTokens = <String>{
  'allow-scripts',
  'allow-forms',
  'allow-popups',
};

/// Sandbox tokens strictly forbidden on untrusted Studio preview iframes (`[S-03]`).
const Set<String> kForbiddenWebSandboxIframeTokens = <String>{
  'allow-same-origin',
  'allow-modals',
  'allow-top-navigation',
  'allow-top-navigation-by-user-activation',
  'allow-top-navigation-to-custom-protocols',
  'allow-popups-to-escape-sandbox',
  'allow-storage-access-by-user-activation',
};

/// HTML5 serialization of an opaque origin assigned to a sandboxed `<iframe srcdoc>` without `allow-same-origin`.
const String kOpaqueSandboxOrigin = 'null';

/// Required minimum sandbox capability token for interactive Studio script execution.
const String kRequiredSandboxScriptToken = 'allow-scripts';

/// Wire keys shared between `webview_iframe_web.dart` and sandbox postMessage payloads.
const String kIframeEventKey = 'flm_event';
const String kIframeHostRpcKey = 'flm_host_rpc';
const String kIframeHostRpcResultKey = 'flm_host_rpc_result';
const String kIframeInternalSetRpcHandlerKey = 'flm_internal_set_rpc_handler';
const String kIframeRpcIdKey = 'rpc_id';
const String kIframeApiKey = 'api';
const String kIframeJsonObjectPrefix = '{';

const String _kLoggerName = 'ferrislm.webview_iframe_security';

/// Platform-independent security policy, origin/source authenticator, and RPC dispatcher
/// for sandboxed `<iframe srcdoc>` surfaces (`[S-03]`).
abstract final class WebIframeSecurityPolicy {
  /// Validates a raw HTML `sandbox` attribute value against the hardened Studio policy.
  ///
  /// Rejects empty attributes, missing `allow-scripts`, any token in
  /// [kForbiddenWebSandboxIframeTokens], and any unknown token outside
  /// [kAllowedWebSandboxIframeTokens].
  static bool validateSandboxAllowFlags(String rawSandboxAttribute) {
    final String trimmed = rawSandboxAttribute.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    final List<String> tokens = trimmed
        .split(RegExp(r'\s+'))
        .map((String t) => t.toLowerCase())
        .where((String t) => t.isNotEmpty)
        .toList(growable: false);
    if (tokens.isEmpty || !tokens.contains(kRequiredSandboxScriptToken)) {
      return false;
    }
    for (final String token in tokens) {
      if (kForbiddenWebSandboxIframeTokens.contains(token)) {
        return false;
      }
      if (!kAllowedWebSandboxIframeTokens.contains(token)) {
        return false;
      }
    }
    return true;
  }

  /// Authenticates an inbound `window.postMessage` event before reading or parsing `event.data`.
  ///
  /// Requires:
  /// 1. An active attached `_iframe.contentWindow` ([hasExpectedWindow] == `true`).
  /// 2. Strict window reference identity `event.source === _iframe.contentWindow`
  ///    ([sourceMatchesExpectedWindow] == `true`).
  /// 3. An opaque sandbox origin (`"null"` or empty when omitted), rejecting any
  ///    non-opaque scheme/host origin that would indicate `allow-same-origin` or navigation escape.
  static bool isTrustedIframeMessage({
    required bool hasExpectedWindow,
    required bool sourceMatchesExpectedWindow,
    String? origin,
  }) {
    if (!hasExpectedWindow || !sourceMatchesExpectedWindow) {
      return false;
    }
    if (origin != null && origin.isNotEmpty && origin != kOpaqueSandboxOrigin) {
      return false;
    }
    return true;
  }

  /// Recursively normalizes dynamic JS-bridged maps into `Map<String, Object?>`.
  static Map<String, Object?> normalizePayloadMap(Map<dynamic, dynamic> raw) {
    final Map<String, Object?> result = <String, Object?>{};
    raw.forEach((dynamic key, dynamic value) {
      final String k = key.toString();
      if (value is Map) {
        result[k] = normalizePayloadMap(value);
      } else if (value is List) {
        result[k] = value
            .map((dynamic item) =>
                item is Map ? normalizePayloadMap(item) : item)
            .toList();
      } else {
        result[k] = value;
      }
    });
    return result;
  }

  /// Parses and routes an already source-authenticated iframe message payload.
  static void routeVerifiedIframeMessage({
    required Object? dartData,
    required void Function(WebViewObservationEvent event) onObservationEvent,
    required Future<void> Function(Map<String, Object?> rpcPayload) onHostRpc,
  }) {
    try {
      if (dartData is Map) {
        _routeMapMessage(dartData, onObservationEvent, onHostRpc);
      } else if (dartData is String &&
          dartData.startsWith(kIframeJsonObjectPrefix)) {
        _routeJsonStringMessage(dartData, onObservationEvent, onHostRpc);
      }
    } catch (e, st) {
      developer.log(
        'Failed to parse iframe postMessage telemetry',
        name: _kLoggerName,
        error: e,
        stackTrace: st,
      );
    }
  }

  static void _routeMapMessage(
    Map<dynamic, dynamic> dartData,
    void Function(WebViewObservationEvent event) onObservationEvent,
    Future<void> Function(Map<String, Object?> rpcPayload) onHostRpc,
  ) {
    final Object? flmEvent = dartData[kIframeEventKey];
    if (flmEvent is Map) {
      final Map<String, Object?> normalized = normalizePayloadMap(flmEvent);
      final WebViewObservationEvent? parsed =
          WebViewObservationEvent.fromPayload(normalized);
      if (parsed != null) {
        onObservationEvent(parsed);
      }
    }
    final Object? flmRpc = dartData[kIframeHostRpcKey];
    if (flmRpc is Map) {
      unawaited(onHostRpc(normalizePayloadMap(flmRpc)));
    }
  }

  static void _routeJsonStringMessage(
    String dartData,
    void Function(WebViewObservationEvent event) onObservationEvent,
    Future<void> Function(Map<String, Object?> rpcPayload) onHostRpc,
  ) {
    final Object? decoded = jsonDecode(dartData);
    if (decoded is! Map) {
      return;
    }
    final Object? flmRpc = decoded[kIframeHostRpcKey];
    if (flmRpc is Map) {
      unawaited(onHostRpc(normalizePayloadMap(flmRpc)));
      return;
    }
    if (decoded.containsKey(kIframeRpcIdKey) &&
        decoded.containsKey(kIframeApiKey)) {
      unawaited(onHostRpc(normalizePayloadMap(decoded)));
      return;
    }
    final Object? flmEvent = decoded[kIframeEventKey] ?? decoded;
    if (flmEvent is Map) {
      final WebViewObservationEvent? parsed =
          WebViewObservationEvent.fromPayload(normalizePayloadMap(flmEvent));
      if (parsed != null) {
        onObservationEvent(parsed);
      }
    }
  }

  /// Dispatches a host RPC payload and posts the reply back to the iframe without
  /// leaking unhandled Future rejections.
  static Future<void> dispatchHostRpcSafely({
    required Map<String, Object?> rpcPayload,
    required Future<Map<String, Object?>> Function(Map<String, Object?>)?
        handler,
    required void Function(Map<String, Object?> command) postCommand,
    void Function(Object error, StackTrace stackTrace)? onError,
  }) async {
    if (handler == null) {
      return;
    }
    try {
      final Map<String, Object?> resultPayload = await handler(rpcPayload);
      postCommand(<String, Object?>{
        kIframeHostRpcResultKey: resultPayload,
      });
    } catch (e, st) {
      developer.log(
        'Host RPC handler failed while servicing sandbox iframe request',
        name: _kLoggerName,
        error: e,
        stackTrace: st,
      );
      onError?.call(e, st);
    }
  }
}
