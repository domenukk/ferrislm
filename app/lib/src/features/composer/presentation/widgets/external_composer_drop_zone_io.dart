import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../models/composer_drop_payload.dart';
import '../../models/trajectory_ref.dart';

/// Callback signature for external drop listener disposal.
typedef ExternalDropListenerUnregister = void Function();

/// Native desktop & mobile external drag-and-drop bridge over `ferrislm/external_drop`.
abstract final class ExternalComposerDropChannel {
  static const String channelName = 'ferrislm/external_drop';
  static const MethodChannel _channel = MethodChannel(channelName);

  static bool _channelInitialized = false;
  static final List<ValueChanged<ComposerDropPayload>> _dropListeners =
      <ValueChanged<ComposerDropPayload>>[];
  static final List<ValueChanged<bool>> _hoverListeners =
      <ValueChanged<bool>>[];

  static void _ensureChannelInitialized() {
    if (_channelInitialized) {
      return;
    }
    _channelInitialized = true;
    try {
      _channel.setMethodCallHandler(_handleMethodCall);
    } catch (err, stackTrace) {
      debugPrint(
        '[ExternalComposerDropChannel] MethodChannel registration skipped: $err\n$stackTrace',
      );
    }
  }

  static Future<dynamic> _handleMethodCall(MethodCall call) async {
    switch (call.method) {
      case 'dragEnter':
      case 'dragOver':
        simulateExternalHoverForTest(true);
        return true;
      case 'dragLeave':
        simulateExternalHoverForTest(false);
        return true;
      case 'drop':
        simulateExternalHoverForTest(false);
        final Object? args = call.arguments;
        if (args is Map<Object?, Object?>) {
          await _dispatchNativeDropMap(args);
        } else if (args is List<Object?>) {
          for (final Object? entry in args) {
            if (entry is Map<Object?, Object?>) {
              await _dispatchNativeDropMap(entry);
            }
          }
        }
        return true;
      default:
        return null;
    }
  }

  static Future<void> _dispatchNativeDropMap(Map<Object?, Object?> map) async {
    final String? rawFilename = map['filename']?.toString();
    final String? rawPath = map['path']?.toString();
    final String? rawMime = map['mimeType']?.toString();
    final String? rawText = map['text']?.toString();
    final Object? rawBytesObj = map['bytes'];

    Uint8List? bytes;
    if (rawBytesObj is Uint8List) {
      bytes = rawBytesObj;
    } else if (rawBytesObj is List<int>) {
      bytes = Uint8List.fromList(rawBytesObj);
    } else if (rawPath != null && rawPath.trim().isNotEmpty) {
      try {
        final File f = File(rawPath.trim());
        if (f.existsSync()) {
          bytes = await f.readAsBytes();
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[ExternalComposerDropChannel] Failed reading dropped file path "$rawPath": $err\n$stackTrace',
        );
      }
    }

    if (bytes != null) {
      final String filename =
          (rawFilename != null && rawFilename.trim().isNotEmpty)
              ? rawFilename.trim()
              : (rawPath != null && rawPath.trim().isNotEmpty
                  ? TrajectoryRef.extractFileBasename(rawPath)
                  : 'dropped_file');
      simulateExternalDropForTest(
        ExternalMediaOrFileDropPayload(
          filename: filename,
          bytes: bytes,
          mimeType: rawMime,
          filePath: rawPath,
        ),
      );
      return;
    }

    if (rawPath != null && rawPath.trim().isNotEmpty) {
      simulateExternalDropForTest(
        WorkspaceFileDropPayload(
          filePath: rawPath.trim(),
          displayName: rawFilename,
        ),
      );
      return;
    }

    if (rawText != null && rawText.trim().isNotEmpty) {
      simulateExternalDropForTest(
        SelectedTextDropPayload(selectedText: rawText),
      );
    }
  }

  /// Registers a listener pair for external drop payloads and drag-hover transitions.
  static ExternalDropListenerUnregister registerListener({
    required ValueChanged<ComposerDropPayload> onPayloadDropped,
    ValueChanged<bool>? onHoverChanged,
  }) {
    _ensureChannelInitialized();
    _dropListeners.add(onPayloadDropped);
    if (onHoverChanged != null) {
      _hoverListeners.add(onHoverChanged);
    }
    return () {
      _dropListeners.remove(onPayloadDropped);
      if (onHoverChanged != null) {
        _hoverListeners.remove(onHoverChanged);
      }
    };
  }

  /// Simulates an external payload drop for widget and integration tests.
  static void simulateExternalDropForTest(ComposerDropPayload payload) {
    for (final ValueChanged<ComposerDropPayload> listener
        in List<ValueChanged<ComposerDropPayload>>.from(_dropListeners)) {
      listener(payload);
    }
  }

  /// Simulates dropping one or more external files (photos, audio clips, documents) for tests.
  static void simulateExternalFilesDrop(
    List<({String filename, Uint8List bytes, String? mimeType})> files,
  ) {
    for (final ({String filename, Uint8List bytes, String? mimeType}) file
        in files) {
      simulateExternalDropForTest(
        ExternalMediaOrFileDropPayload(
          filename: file.filename,
          bytes: file.bytes,
          mimeType: file.mimeType,
        ),
      );
    }
  }

  /// Simulates an external drag-hover state change for widget tests.
  static void simulateExternalHoverForTest(bool isHovering) {
    for (final ValueChanged<bool> listener
        in List<ValueChanged<bool>>.from(_hoverListeners)) {
      listener(isHovering);
    }
  }
}
