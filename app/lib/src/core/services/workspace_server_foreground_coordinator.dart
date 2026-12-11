import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform, kIsWeb, listEquals;
import 'package:flutter/services.dart';

import '../../rust/frb_generated.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';

/// Synchronizes active workspace HTTP servers (`http.server` / preview) with
/// Android's `FerrislmForegroundService` so backgrounding ferrisLM (for example,
/// opening Chrome on the same phone) never freezes local loopback servers.
class WorkspaceServerForegroundCoordinator {
  WorkspaceServerForegroundCoordinator._();

  /// Process-wide singleton coordinator.
  static final WorkspaceServerForegroundCoordinator instance =
      WorkspaceServerForegroundCoordinator._();

  static const String _serviceChannelName = 'com.ferrislm.app/service';
  static const String _methodStartWorkspaceServer =
      'startWorkspaceServerService';
  static const String _methodStopWorkspaceServer = 'stopWorkspaceServerService';
  static const String _methodStoppedFromNotification =
      'onWorkspaceServerStoppedFromNotification';
  static const String _rpcActiveWorkspaceServers =
      '{"op":"active_workspace_servers"}';
  static const String _rpcStopAllWorkspaceServers =
      '{"op":"stop_all_workspace_servers"}';
  static const String _argPort = 'port';
  static const String _argBindUrl = 'bindUrl';
  static const String _loopbackPrefix = 'http://127.0.0.1:';

  static const MethodChannel _channel = MethodChannel(_serviceChannelName);

  List<int> _lastSyncedPorts = const <int>[];
  bool _handlerRegistered = false;

  bool get _isAndroid =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  void _ensureNotificationStopHandler() {
    if (_handlerRegistered || !_isAndroid) {
      return;
    }
    _handlerRegistered = true;
    _channel.setMethodCallHandler((MethodCall call) async {
      if (call.method == _methodStoppedFromNotification) {
        _stopAllRustWorkspaceServers();
        _lastSyncedPorts = const <int>[];
      }
      return null;
    });
  }

  List<int> _queryActivePorts() {
    if (!RustLib.instance.initialized) {
      return const <int>[];
    }
    try {
      final String raw = DynamicLibraryChatRuntimeService.instance
          .dispatchDeviceBridgeRpc(_rpcActiveWorkspaceServers);
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map<String, Object?>) {
        return const <int>[];
      }
      final Object? portsRaw = decoded['ports'];
      if (portsRaw is! List<Object?>) {
        return const <int>[];
      }
      final List<int> ports = <int>[];
      for (final Object? item in portsRaw) {
        if (item is int && item > 0) {
          ports.add(item);
        } else if (item is num && item.toInt() > 0) {
          ports.add(item.toInt());
        }
      }
      ports.sort();
      return ports;
    } on Object catch (err) {
      debugPrint(
        '[WorkspaceServerForegroundCoordinator] query failed: $err',
      );
      return const <int>[];
    }
  }

  void _stopAllRustWorkspaceServers() {
    if (!RustLib.instance.initialized) {
      return;
    }
    try {
      DynamicLibraryChatRuntimeService.instance
          .dispatchDeviceBridgeRpc(_rpcStopAllWorkspaceServers);
    } on Object catch (err) {
      debugPrint(
        '[WorkspaceServerForegroundCoordinator] stopAll failed: $err',
      );
    }
  }

  /// Queries Rust `WebViewSessionRegistry` and promotes or releases Android's
  /// foreground service only when the active port list changes.
  Future<void> syncIfAndroid() async {
    if (!_isAndroid || !RustLib.instance.initialized) {
      return;
    }
    _ensureNotificationStopHandler();
    final List<int> ports = _queryActivePorts();
    if (listEquals(ports, _lastSyncedPorts)) {
      return;
    }
    _lastSyncedPorts = List<int>.unmodifiable(ports);
    try {
      if (ports.isNotEmpty) {
        final int primaryPort = ports.first;
        final String bindUrl = ports.length == 1
            ? '$_loopbackPrefix$primaryPort'
            : '$_loopbackPrefix$primaryPort (+${ports.length - 1} more)';
        await _channel.invokeMethod<bool>(
          _methodStartWorkspaceServer,
          <String, Object>{
            _argPort: primaryPort,
            _argBindUrl: bindUrl,
          },
        );
      } else {
        await _channel.invokeMethod<bool>(_methodStopWorkspaceServer);
      }
    } on Object catch (err) {
      debugPrint(
        '[WorkspaceServerForegroundCoordinator] channel sync unavailable: $err',
      );
    }
  }
}
