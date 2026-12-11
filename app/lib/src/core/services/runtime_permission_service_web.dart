import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'runtime_permission_service.dart';

const Duration _kWebStreamLeaseTtl = Duration(milliseconds: 1500);
const String _kPermissionGranted = 'granted';
const String _kPermissionDenied = 'denied';
const String _kPermissionsProperty = 'permissions';
const String _kMediaDevicesProperty = 'mediaDevices';
const String _kNotificationConstructor = 'Notification';
const String _kFacingEnvironment = 'environment';
const String _kConstraintAudio = 'audio';
const String _kConstraintVideo = 'video';
const String _kConstraintFacingMode = 'facingMode';
const String _kConstraintIdeal = 'ideal';
const String _kPermissionDescriptorName = 'name';

web.MediaStream? _leasedMediaStream;
RuntimePermissionKind? _leasedPermissionKind;
Timer? _leaseExpiryTimer;

void _storeLeasedMediaStream(
  RuntimePermissionKind kind,
  web.MediaStream stream,
) {
  _releaseLeasedMediaStream();
  _leasedPermissionKind = kind;
  _leasedMediaStream = stream;
  _leaseExpiryTimer = Timer(_kWebStreamLeaseTtl, _releaseLeasedMediaStream);
}

void _releaseLeasedMediaStream() {
  _leaseExpiryTimer?.cancel();
  _leaseExpiryTimer = null;
  final web.MediaStream? existing = _leasedMediaStream;
  _leasedMediaStream = null;
  _leasedPermissionKind = null;
  if (existing != null) {
    for (final web.MediaStreamTrack track in existing.getTracks().toDart) {
      track.stop();
    }
  }
}

/// Claims the live [web.MediaStream] opened during the immediately preceding
/// [WebRuntimePermissionService.ensurePermission] call for [kind], avoiding a
/// redundant second `navigator.mediaDevices.getUserMedia` hardware open cycle.
web.MediaStream? takeLeasedWebMediaStream(RuntimePermissionKind kind) {
  if (_leasedMediaStream != null && _leasedPermissionKind == kind) {
    _leaseExpiryTimer?.cancel();
    _leaseExpiryTimer = null;
    final web.MediaStream stream = _leasedMediaStream!;
    _leasedMediaStream = null;
    _leasedPermissionKind = null;
    return stream;
  }
  return null;
}

/// Returns `window.navigator.mediaDevices` when supported in the current context
/// (HTTPS or `localhost`), or `null` when unavailable.
web.MediaDevices? resolveBrowserMediaDevices() {
  final JSObject navObj = web.window.navigator as JSObject;
  if (!navObj.has(_kMediaDevicesProperty)) {
    return null;
  }
  final JSAny? raw = navObj.getProperty<JSAny?>(_kMediaDevicesProperty.toJS);
  if (raw == null || raw.isUndefinedOrNull) {
    return null;
  }
  return web.window.navigator.mediaDevices;
}

/// Unified Web Browser implementation of [RuntimePermissionService].
///
/// Uses standard W3C APIs (`navigator.permissions.query`, `navigator.mediaDevices.getUserMedia`,
/// and `Notification.requestPermission()`) with `{facingMode: {ideal: 'environment'}}` soft
/// constraints and feature detection so a single codepath works identically on all browsers
/// (desktop and mobile) with zero User-Agent sniffing.
class WebRuntimePermissionService implements RuntimePermissionService {
  const WebRuntimePermissionService();

  static const RuntimePermissionSurface _surface =
      RuntimePermissionSurface.browser;

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async {
    try {
      final JSObject navObj = web.window.navigator as JSObject;
      final JSAny? rawPermissions = navObj.has(_kPermissionsProperty)
          ? navObj.getProperty<JSAny?>(_kPermissionsProperty.toJS)
          : null;
      if (rawPermissions != null &&
          !rawPermissions.isUndefinedOrNull &&
          (kind == RuntimePermissionKind.microphone ||
              kind == RuntimePermissionKind.camera ||
              kind == RuntimePermissionKind.notifications ||
              kind == RuntimePermissionKind.location)) {
        final JSAny? rawDescriptor = <String, Object?>{
          _kPermissionDescriptorName: kind.webPermissionName,
        }.jsify();
        if (rawDescriptor != null && rawDescriptor.isA<JSObject>()) {
          final web.PermissionStatus status = await web
              .window.navigator.permissions
              .query(rawDescriptor as JSObject)
              .toDart;
          if (status.state == _kPermissionGranted) {
            return RuntimePermissionOutcome(
              kind: kind,
              status: RuntimePermissionGrantStatus.granted,
              surface: _surface,
            );
          }
          if (status.state == _kPermissionDenied) {
            return RuntimePermissionOutcome(
              kind: kind,
              status: RuntimePermissionGrantStatus.denied,
              surface: _surface,
              message:
                  '${kind.displayName} permission is blocked in browser site settings.',
            );
          }
        }
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[WebRuntimePermissionService] navigator.permissions.query(${kind.webPermissionName}) fallback: $err\n$stackTrace',
      );
    }
    return RuntimePermissionOutcome(
      kind: kind,
      status: RuntimePermissionGrantStatus.granted,
      surface: _surface,
    );
  }

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async {
    switch (kind) {
      case RuntimePermissionKind.microphone:
        return _requestUserMedia(
          kind: kind,
          constraints: const <String, Object?>{_kConstraintAudio: true},
        );
      case RuntimePermissionKind.camera:
        return _requestUserMedia(
          kind: kind,
          constraints: const <String, Object?>{
            _kConstraintVideo: <String, Object?>{
              _kConstraintFacingMode: <String, Object?>{
                _kConstraintIdeal: _kFacingEnvironment,
              },
            },
          },
          fallbackConstraints: const <String, Object?>{_kConstraintVideo: true},
        );
      case RuntimePermissionKind.cameraWithMicrophone:
        return _requestUserMedia(
          kind: kind,
          constraints: const <String, Object?>{
            _kConstraintVideo: <String, Object?>{
              _kConstraintFacingMode: <String, Object?>{
                _kConstraintIdeal: _kFacingEnvironment,
              },
            },
            _kConstraintAudio: true,
          },
          fallbackConstraints: const <String, Object?>{
            _kConstraintVideo: true,
            _kConstraintAudio: true,
          },
        );
      case RuntimePermissionKind.notifications:
        try {
          if (globalContext.has(_kNotificationConstructor)) {
            final JSString permJs =
                await web.Notification.requestPermission().toDart;
            final String perm = permJs.toDart;
            final bool granted = perm == _kPermissionGranted;
            return RuntimePermissionOutcome(
              kind: kind,
              status: granted
                  ? RuntimePermissionGrantStatus.granted
                  : RuntimePermissionGrantStatus.denied,
              surface: _surface,
              message: granted
                  ? null
                  : 'Browser notification permission was denied ($perm).',
            );
          }
        } catch (err, stackTrace) {
          debugPrint(
            '[WebRuntimePermissionService] Notification.requestPermission failed: $err\n$stackTrace',
          );
        }
        return RuntimePermissionOutcome(
          kind: kind,
          status: RuntimePermissionGrantStatus.granted,
          surface: _surface,
        );
      case RuntimePermissionKind.photoLibrary:
      case RuntimePermissionKind.videoLibrary:
      case RuntimePermissionKind.audioLibrary:
      case RuntimePermissionKind.calendar:
      case RuntimePermissionKind.contacts:
      case RuntimePermissionKind.location:
      case RuntimePermissionKind.sensors:
        return RuntimePermissionOutcome(
          kind: kind,
          status: RuntimePermissionGrantStatus.granted,
          surface: _surface,
        );
    }
  }

  Future<RuntimePermissionOutcome> _requestUserMedia({
    required RuntimePermissionKind kind,
    required Map<String, Object?> constraints,
    Map<String, Object?>? fallbackConstraints,
  }) async {
    final web.MediaDevices? mediaDevices = resolveBrowserMediaDevices();
    if (mediaDevices == null) {
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.unsupported,
        surface: _surface,
        message:
            'navigator.mediaDevices is unavailable in this browser context (HTTPS or localhost required).',
      );
    }

    try {
      final web.MediaStream stream = await mediaDevices
          .getUserMedia(_toMediaStreamConstraints(constraints))
          .toDart;
      _storeLeasedMediaStream(kind, stream);
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: _surface,
      );
    } catch (firstErr, firstStack) {
      if (fallbackConstraints != null) {
        try {
          final web.MediaStream fallbackStream = await mediaDevices
              .getUserMedia(_toMediaStreamConstraints(fallbackConstraints))
              .toDart;
          _storeLeasedMediaStream(kind, fallbackStream);
          return RuntimePermissionOutcome(
            kind: kind,
            status: RuntimePermissionGrantStatus.granted,
            surface: _surface,
          );
        } catch (fallbackErr, fallbackStack) {
          debugPrint(
            '[WebRuntimePermissionService] Fallback getUserMedia(${kind.wireName}) denied: $fallbackErr\n$fallbackStack',
          );
        }
      }
      debugPrint(
        '[WebRuntimePermissionService] getUserMedia(${kind.wireName}) denied: $firstErr\n$firstStack',
      );
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.denied,
        surface: _surface,
        message:
            '${kind.displayName} access denied in browser. Please allow ${kind.displayName.toLowerCase()} in site settings.',
      );
    }
  }
}

web.MediaStreamConstraints _toMediaStreamConstraints(
  Map<String, Object?> rawConstraints,
) {
  final JSAny? jsified = rawConstraints.jsify();
  if (jsified != null && jsified.isA<JSObject>()) {
    return jsified as web.MediaStreamConstraints;
  }
  return web.MediaStreamConstraints();
}

RuntimePermissionService createRuntimePermissionService() =>
    const WebRuntimePermissionService();
