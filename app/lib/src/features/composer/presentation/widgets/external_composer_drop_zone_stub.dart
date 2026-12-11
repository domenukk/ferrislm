import 'package:flutter/foundation.dart';

import '../../models/composer_drop_payload.dart';

/// Callback signature for external drop listener disposal.
typedef ExternalDropListenerUnregister = void Function();

/// Stub channel for platforms where neither `dart:io` nor `dart:js_interop` is active.
abstract final class ExternalComposerDropChannel {
  static final List<ValueChanged<ComposerDropPayload>> _dropListeners =
      <ValueChanged<ComposerDropPayload>>[];
  static final List<ValueChanged<bool>> _hoverListeners =
      <ValueChanged<bool>>[];

  /// Registers a listener pair for external drop payloads and drag-hover transitions.
  static ExternalDropListenerUnregister registerListener({
    required ValueChanged<ComposerDropPayload> onPayloadDropped,
    ValueChanged<bool>? onHoverChanged,
  }) {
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
