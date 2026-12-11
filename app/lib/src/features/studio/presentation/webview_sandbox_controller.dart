import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../models/web_sandbox_config.dart';
import '../models/webview_observation_event.dart';

/// Controller allowing host Dart code to dispatch interactions, configure backends, and register JS host API hooks.
class WebViewSandboxController {
  final StreamController<WebViewObservationEvent> _eventController =
      StreamController<WebViewObservationEvent>.broadcast();

  WebSandboxUserConfig _config;
  final Map<String, FutureOr<Object?> Function(Map<String, dynamic> args)>
      _jsHostHandlers =
      <String, FutureOr<Object?> Function(Map<String, dynamic> args)>{};
  final Map<String, String> _jsHookWrapperScripts = <String, String>{};
  Object? _lastHostRpcResult;

  void Function(String html)? _loadHtmlHandler;
  Future<void> Function()? _reloadHandler;
  Future<bool> Function(String selector)? _clickHandler;
  Future<bool> Function(String selector, String value)? _inputHandler;
  Future<DomSnapshotObservationEvent?> Function()? _inspectDomHandler;
  Future<Object?> Function(String script)? _evalHandler;
  void Function(WebSandboxUserConfig config)? _onConfigChanged;

  WebViewSandboxController({
    WebSandboxUserConfig initialConfig = const WebSandboxUserConfig(),
  }) : _config = initialConfig;

  WebSandboxUserConfig get config => _config;
  WebSandboxBackendMode get backendMode => _config.preferredBackend;
  Object? get lastHostRpcResult => _lastHostRpcResult;
  List<String> get registeredHostApis =>
      _jsHostHandlers.keys.toList(growable: false);

  Stream<WebViewObservationEvent> get onObservationEvent =>
      _eventController.stream;

  void updateConfig(WebSandboxUserConfig newConfig) {
    _config = newConfig;
    _onConfigChanged?.call(_config);
  }

  void setBackendMode(WebSandboxBackendMode mode) {
    updateConfig(_config.copyWith(preferredBackend: mode));
  }

  /// Sets an internal callback triggered when the sandbox configuration is updated.
  set onConfigChanged(void Function(WebSandboxUserConfig config)? callback) {
    _onConfigChanged = callback;
  }

  /// Sets internal execution handlers wired by the active sandbox presentation widget.
  void setExecutionHandlers({
    void Function(String html)? loadHtmlHandler,
    Future<void> Function()? reloadHandler,
    Future<bool> Function(String selector)? clickHandler,
    Future<bool> Function(String selector, String value)? inputHandler,
    Future<DomSnapshotObservationEvent?> Function()? inspectDomHandler,
    Future<Object?> Function(String script)? evalHandler,
  }) {
    _loadHtmlHandler = loadHtmlHandler;
    _reloadHandler = reloadHandler;
    _clickHandler = clickHandler;
    _inputHandler = inputHandler;
    _inspectDomHandler = inspectDomHandler;
    _evalHandler = evalHandler;
  }

  /// Registers a platform-independent custom JS host API hook (`L136.B.1`) callable via `window.flmHost.invoke(apiName, args)`.
  void registerJsHostApi(
    String apiName,
    FutureOr<Object?> Function(Map<String, dynamic> args) handler, {
    String? jsWrapperScript,
  }) {
    final trimmed = apiName.trim();
    if (trimmed.isEmpty) {
      throw ArgumentError.value(apiName, 'apiName', 'Must not be empty');
    }
    _jsHostHandlers[trimmed] = handler;
    if (jsWrapperScript != null && jsWrapperScript.trim().isNotEmpty) {
      _jsHookWrapperScripts[trimmed] = jsWrapperScript.trim();
    } else {
      _jsHookWrapperScripts.remove(trimmed);
    }
    _onConfigChanged?.call(_config);
  }

  void unregisterJsHostApi(String apiName) {
    _jsHostHandlers.remove(apiName.trim());
    _jsHookWrapperScripts.remove(apiName.trim());
    _onConfigChanged?.call(_config);
  }

  List<String> buildCustomJsBootstrapScripts() {
    if (_jsHostHandlers.isEmpty) return const <String>[];
    final scripts = <String>[
      'if (window.flmHost && typeof window.flmHost.registerHook === "function") {',
    ];
    for (final apiName in _jsHostHandlers.keys) {
      final encoded = jsonEncode(apiName);
      scripts.add('  window.flmHost.registerHook($encoded);');
      final wrapper = _jsHookWrapperScripts[apiName];
      if (wrapper != null && wrapper.isNotEmpty) {
        scripts.add('  $wrapper');
      }
    }
    scripts.add('}');
    return scripts;
  }

  /// Invokes a registered host API directly or on behalf of guest JavaScript.
  Future<Object?> invokeJsHostApi(
    String apiName,
    Map<String, dynamic> args,
  ) async {
    if (!_config.allowCustomHostApis) {
      throw StateError(
        'Custom JS host APIs are disabled by WebSandboxUserConfig (tried to invoke "$apiName").',
      );
    }
    final handler = _jsHostHandlers[apiName.trim()];
    if (handler == null) {
      throw ArgumentError(
        'Unregistered FLM JS host API "$apiName". Registered: ${_jsHostHandlers.keys.join(", ")}',
      );
    }
    final result = await handler(args);
    _lastHostRpcResult = result;
    postEvent(
      ConsoleLogObservationEvent(
        level: LogLevel.info,
        message: 'Host API "$apiName" resolved: ${jsonEncode(result)}',
        timestampMs: DateTime.now().millisecondsSinceEpoch,
      ),
    );
    return result;
  }

  /// Handles a structured `flm_host_rpc` message from an `<iframe>` or platform WebView channel.
  Future<Map<String, Object?>> handleHostRpcPayload(
    Map<String, Object?> payload,
  ) async {
    final rpcId = payload['rpc_id'] ?? 0;
    final apiName = (payload['api'] ?? payload['api_name'] ?? '').toString();
    final rawArgs = payload['args'];
    final normalizedArgs = <String, dynamic>{};
    if (rawArgs is Map) {
      rawArgs.forEach((k, v) {
        normalizedArgs[k.toString()] = v;
      });
    }
    try {
      final res = await invokeJsHostApi(apiName, normalizedArgs);
      return <String, Object?>{'rpc_id': rpcId, 'ok': true, 'result': res};
    } catch (e, st) {
      debugPrint(
        '[WebViewSandboxController] handleHostRpcPayload failed for "$apiName": $e\n$st',
      );
      return <String, Object?>{
        'rpc_id': rpcId,
        'ok': false,
        'error': e.toString(),
      };
    }
  }

  /// Evaluates a JavaScript expression in the active sandbox or resolves a `window.flmHost.invoke(...)` call.
  Future<Object?> evaluateJs(String script) async {
    final trimmed = script.trim();
    final invokeMatch = RegExp(
      r'''^(?:await\s+)?(?:window\.)?flmHost\.invoke\(\s*(['"])([^'"]+)\1(?:\s*,\s*([\s\S]*))?\)\s*;?$''',
    ).firstMatch(trimmed);
    if (invokeMatch != null) {
      final apiName = invokeMatch.group(2)!;
      final rawArgsStr = invokeMatch.group(3)?.trim() ?? '';
      var parsedArgs = <String, dynamic>{};
      if (rawArgsStr.isNotEmpty) {
        final decoded = jsonDecode(rawArgsStr);
        if (decoded is Map<String, dynamic>) {
          parsedArgs = decoded;
        }
      }
      return invokeJsHostApi(apiName, parsedArgs);
    }
    if (trimmed == 'window.flmHost.lastResult' ||
        trimmed == 'flmHost.lastResult') {
      return _lastHostRpcResult;
    }
    if (_evalHandler != null) {
      return _evalHandler!(trimmed);
    }
    return null;
  }

  void postEvent(WebViewObservationEvent event) {
    if (!_eventController.isClosed) {
      _eventController.add(event);
    }
  }

  void loadHtml(String html) => _loadHtmlHandler?.call(html);

  Future<void> reload() async => _reloadHandler?.call();

  Future<bool> triggerClick(String selector) async =>
      _clickHandler?.call(selector) ?? false;

  Future<bool> setInputValue(String selector, String value) async =>
      _inputHandler?.call(selector, value) ?? false;

  Future<DomSnapshotObservationEvent?> inspectDom() async =>
      _inspectDomHandler?.call();

  void dispose() {
    _eventController.close();
  }
}
