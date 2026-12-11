import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import '../../models/composer_drop_payload.dart';

/// Callback signature for external drop listener disposal.
typedef ExternalDropListenerUnregister = void Function();

/// Web HTML5 `dragover`, `dragleave`, and `drop` bridge for [ChatComposer].
abstract final class ExternalComposerDropChannel {
  static bool _webListenersInstalled = false;
  static final List<ValueChanged<ComposerDropPayload>> _dropListeners =
      <ValueChanged<ComposerDropPayload>>[];
  static final List<ValueChanged<bool>> _hoverListeners =
      <ValueChanged<bool>>[];

  static void _ensureWebDropListenersInstalled() {
    if (_webListenersInstalled) {
      return;
    }
    _webListenersInstalled = true;

    web.window.addEventListener(
      'dragover',
      (web.Event rawEvent) {
        try {
          rawEvent.preventDefault();
          simulateExternalHoverForTest(true);
        } catch (err, stackTrace) {
          debugPrint(
            '[ExternalComposerDropChannelWeb] dragover handler error: $err\n$stackTrace',
          );
        }
      }.toJS,
    );

    web.window.addEventListener(
      'dragleave',
      (web.Event rawEvent) {
        try {
          simulateExternalHoverForTest(false);
        } catch (err, stackTrace) {
          debugPrint(
            '[ExternalComposerDropChannelWeb] dragleave handler error: $err\n$stackTrace',
          );
        }
      }.toJS,
    );

    web.window.addEventListener(
      'drop',
      (web.Event rawEvent) {
        try {
          rawEvent.preventDefault();
          simulateExternalHoverForTest(false);
          final web.DragEvent? dragEvent =
              rawEvent.isA<web.DragEvent>() ? rawEvent as web.DragEvent : null;
          final web.DataTransfer? dataTransfer = dragEvent?.dataTransfer;
          if (dataTransfer == null) {
            return;
          }
          unawaited(_processWebDataTransfer(dataTransfer));
        } catch (err, stackTrace) {
          debugPrint(
            '[ExternalComposerDropChannelWeb] drop handler error: $err\n$stackTrace',
          );
        }
      }.toJS,
    );
  }

  static Future<void> _processWebDataTransfer(
    web.DataTransfer dataTransfer,
  ) async {
    final web.FileList files = dataTransfer.files;
    if (files.length > 0) {
      for (int i = 0; i < files.length; i++) {
        final web.File? file = files.item(i);
        if (file == null) {
          continue;
        }
        final Uint8List bytes = await _readWebFileBytes(file);
        final String mime = file.type.trim();
        simulateExternalDropForTest(
          ExternalMediaOrFileDropPayload(
            filename: file.name.trim().isNotEmpty ? file.name : 'dropped_file',
            bytes: bytes,
            mimeType: mime.isNotEmpty ? mime : null,
          ),
        );
      }
      return;
    }

    final String plainText = dataTransfer.getData('text/plain').trim();
    if (plainText.isNotEmpty) {
      simulateExternalDropForTest(
        SelectedTextDropPayload(selectedText: plainText),
      );
    }
  }

  static Future<Uint8List> _readWebFileBytes(web.File file) async {
    try {
      final JSArrayBuffer buffer = await file.arrayBuffer().toDart;
      return buffer.toDart.asUint8List();
    } catch (err, stackTrace) {
      debugPrint(
        '[ExternalComposerDropChannelWeb] File.arrayBuffer() failed, falling back to FileReader: $err\n$stackTrace',
      );
      return _readViaFileReader(file);
    }
  }

  static Future<Uint8List> _readViaFileReader(web.File file) {
    final Completer<Uint8List> completer = Completer<Uint8List>();
    try {
      final web.FileReader reader = web.FileReader();
      reader.onload = (web.Event _) {
        final JSAny? result = reader.result;
        if (result != null && result.isA<JSArrayBuffer>()) {
          completer.complete((result as JSArrayBuffer).toDart.asUint8List());
        } else {
          completer.complete(Uint8List(0));
        }
      }.toJS;
      reader.onerror = (web.Event _) {
        completer.complete(Uint8List(0));
      }.toJS;
      reader.readAsArrayBuffer(file);
    } catch (err, stackTrace) {
      debugPrint(
        '[ExternalComposerDropChannelWeb] FileReader fallback failed: $err\n$stackTrace',
      );
      completer.complete(Uint8List(0));
    }
    return completer.future;
  }

  /// Registers a listener pair for external drop payloads and drag-hover transitions.
  static ExternalDropListenerUnregister registerListener({
    required ValueChanged<ComposerDropPayload> onPayloadDropped,
    ValueChanged<bool>? onHoverChanged,
  }) {
    _ensureWebDropListenersInstalled();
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
