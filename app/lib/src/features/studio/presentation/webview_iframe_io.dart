import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io' show Platform;

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../models/webview_observation_event.dart';
import 'webview_iframe_security_policy.dart';

/// Canonical MethodChannel & PlatformView wire constants shared with
/// `SandboxWebViewPlatformView.kt` (`BridgeWireProtocol`).
abstract final class SandboxWebViewChannelConfig {
  static const String viewType = 'com.ferrislm.app/sandbox_webview';
  static const String channelPrefix = 'com.ferrislm.app/sandbox_webview_';
  static const String callbackObserverEvent = 'onObserverEvent';
  static const String argHtml = 'html';
  static const String argCommandJson = 'commandJson';
  static const String loggerName = 'ferrislm.webview_iframe_io';
}

enum _SandboxWebViewMethod {
  updateSrcDoc('updateSrcDoc'),
  postCommand('postCommand'),
  dispose('dispose');

  const _SandboxWebViewMethod(this.wireName);

  final String wireName;
}

/// Test override controlling whether [kSupportsRealIframeWebView] reports an
/// attached native Android [PlatformView] inside host VM widget tests.
@visibleForTesting
bool? debugEmbeddedAndroidWebViewOverride;

/// Whether the current native `dart:io` runtime actually hosts the live interactive
/// embedded Android WebView [PlatformView].
///
/// Uses `Platform.isAndroid` (not `defaultTargetPlatform`, which Flutter widget tests
/// default to `TargetPlatform.android` even on Linux/macOS VMs without an Android engine).
/// iOS/macOS `WKWebView` and Linux/Windows native views are tracked under `L211.C`;
/// those platforms use `LocalHtmlPreviewServer` for immediate browser playback.
bool get kSupportsRealIframeWebView =>
    debugEmbeddedAndroidWebViewOverride ?? Platform.isAndroid;

/// Handle for dispatching updates and commands to a live native `AndroidView` WebView.
class WebIframeBridgeHandle {
  MethodChannel? _channel;
  ValueChanged<WebViewObservationEvent>? _onObservationEvent;
  Future<Map<String, Object?>> Function(Map<String, Object?> rpcRequest)?
      _rpcHandler;
  String? _pendingHtml;
  final List<String> _pendingCommands = <String>[];
  bool _disposed = false;

  /// Registers an optional host RPC handler for sandbox bridge requests.
  void setRpcHandler(
    Future<Map<String, Object?>> Function(Map<String, Object?> rpcRequest)?
        handler,
  ) {
    _rpcHandler = handler;
  }

  /// Attaches this handle to the created native PlatformView channel (`viewId`).
  @visibleForTesting
  void attachPlatformView(
    int viewId, {
    required ValueChanged<WebViewObservationEvent> onObservationEvent,
  }) {
    if (_disposed) {
      return;
    }
    _channel?.setMethodCallHandler(null);
    _onObservationEvent = onObservationEvent;
    final MethodChannel next = MethodChannel(
      '${SandboxWebViewChannelConfig.channelPrefix}$viewId',
    );
    next.setMethodCallHandler(_handleIncomingCall);
    _channel = next;
    final String? queuedHtml = _pendingHtml;
    if (queuedHtml != null) {
      _pendingHtml = null;
      _invokeUpdateSrcDoc(next, queuedHtml);
    }
    if (_pendingCommands.isNotEmpty) {
      final List<String> batch = List<String>.of(_pendingCommands);
      _pendingCommands.clear();
      for (final String encoded in batch) {
        _invokePostCommand(next, encoded);
      }
    }
  }

  /// Updates the HTML document loaded inside the native opaque-origin WebView.
  void updateSrcDoc(String preparedHtml) {
    if (_disposed) {
      return;
    }
    final MethodChannel? channel = _channel;
    if (channel == null) {
      if (kSupportsRealIframeWebView) {
        _pendingHtml = preparedHtml;
      }
      return;
    }
    _invokeUpdateSrcDoc(channel, preparedHtml);
  }

  /// Sends a structured command (`click`, `input`, `inspect_dom`, `eval`, or RPC result) to the WebView.
  void postCommand(Map<String, Object?> command) {
    if (_disposed) {
      return;
    }
    final Object? internalHandler = command[kIframeInternalSetRpcHandlerKey];
    if (internalHandler is Future<Map<String, Object?>> Function(
        Map<String, Object?>)) {
      _rpcHandler = internalHandler;
      return;
    }
    if (!kSupportsRealIframeWebView && _channel == null) {
      return;
    }
    final String encoded = jsonEncode(command);
    final MethodChannel? channel = _channel;
    if (channel == null) {
      _pendingCommands.add(encoded);
      return;
    }
    _invokePostCommand(channel, encoded);
  }

  /// Releases channel bindings and disposes the native WebView instance.
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    final MethodChannel? channel = _channel;
    _channel = null;
    _onObservationEvent = null;
    _pendingHtml = null;
    _pendingCommands.clear();
    if (channel != null) {
      channel.setMethodCallHandler(null);
      unawaited(
        _invokeSafely(
          channel,
          _SandboxWebViewMethod.dispose,
          const <String, Object?>{},
        ),
      );
    }
  }

  Future<Object?> _handleIncomingCall(MethodCall call) async {
    if (call.method != SandboxWebViewChannelConfig.callbackObserverEvent) {
      return false;
    }
    final ValueChanged<WebViewObservationEvent>? listener = _onObservationEvent;
    if (listener == null || call.arguments == null) {
      return false;
    }
    WebIframeSecurityPolicy.routeVerifiedIframeMessage(
      dartData: call.arguments,
      onObservationEvent: listener,
      onHostRpc: _dispatchHostRpc,
    );
    return true;
  }

  Future<void> _dispatchHostRpc(Map<String, Object?> rpcPayload) async {
    await WebIframeSecurityPolicy.dispatchHostRpcSafely(
      rpcPayload: rpcPayload,
      handler: _rpcHandler,
      postCommand: postCommand,
      onError: (Object err, StackTrace st) {
        developer.log(
          'Native sandbox WebView host RPC failed',
          name: SandboxWebViewChannelConfig.loggerName,
          error: err,
          stackTrace: st,
        );
      },
    );
  }

  void _invokeUpdateSrcDoc(MethodChannel channel, String html) {
    unawaited(
      _invokeSafely(
        channel,
        _SandboxWebViewMethod.updateSrcDoc,
        <String, Object?>{SandboxWebViewChannelConfig.argHtml: html},
      ),
    );
  }

  void _invokePostCommand(MethodChannel channel, String commandJson) {
    unawaited(
      _invokeSafely(
        channel,
        _SandboxWebViewMethod.postCommand,
        <String, Object?>{
          SandboxWebViewChannelConfig.argCommandJson: commandJson,
        },
      ),
    );
  }

  Future<void> _invokeSafely(
    MethodChannel channel,
    _SandboxWebViewMethod method,
    Map<String, Object?> args,
  ) async {
    try {
      await channel.invokeMethod<Object?>(method.wireName, args);
    } on MissingPluginException catch (err, st) {
      developer.log(
        'Sandbox WebView plugin missing during ${method.wireName}',
        name: SandboxWebViewChannelConfig.loggerName,
        error: err,
        stackTrace: st,
      );
    } on PlatformException catch (err, st) {
      developer.log(
        'Sandbox WebView platform error during ${method.wireName}: ${err.message}',
        name: SandboxWebViewChannelConfig.loggerName,
        error: err,
        stackTrace: st,
      );
    }
  }
}

/// Builds a live native opaque-origin interactive WebView when supported on `dart:io`.
Widget buildPlatformWebIframe({
  required String viewKey,
  required String preparedHtml,
  required WebIframeBridgeHandle handle,
  required ValueChanged<WebViewObservationEvent> onObservationEvent,
}) {
  if (!kSupportsRealIframeWebView) {
    return const SizedBox.shrink();
  }
  return _NativeAndroidSandboxWebView(
    key: ValueKey<String>(viewKey),
    preparedHtml: preparedHtml,
    handle: handle,
    onObservationEvent: onObservationEvent,
  );
}

class _NativeAndroidSandboxWebView extends StatefulWidget {
  const _NativeAndroidSandboxWebView({
    super.key,
    required this.preparedHtml,
    required this.handle,
    required this.onObservationEvent,
  });

  final String preparedHtml;
  final WebIframeBridgeHandle handle;
  final ValueChanged<WebViewObservationEvent> onObservationEvent;

  @override
  State<_NativeAndroidSandboxWebView> createState() =>
      _NativeAndroidSandboxWebViewState();
}

class _NativeAndroidSandboxWebViewState
    extends State<_NativeAndroidSandboxWebView> {
  @override
  void didUpdateWidget(covariant _NativeAndroidSandboxWebView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.preparedHtml != widget.preparedHtml) {
      widget.handle.updateSrcDoc(widget.preparedHtml);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AndroidView(
      viewType: SandboxWebViewChannelConfig.viewType,
      layoutDirection: TextDirection.ltr,
      creationParams: <String, Object?>{
        SandboxWebViewChannelConfig.argHtml: widget.preparedHtml,
      },
      creationParamsCodec: const StandardMessageCodec(),
      onPlatformViewCreated: (int viewId) {
        widget.handle.attachPlatformView(
          viewId,
          onObservationEvent: widget.onObservationEvent,
        );
      },
    );
  }
}
