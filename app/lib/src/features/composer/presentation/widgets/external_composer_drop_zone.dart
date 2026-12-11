import 'package:flutter/material.dart';

import '../../models/composer_drop_payload.dart';
import 'external_composer_drop_zone_stub.dart'
    if (dart.library.io) 'external_composer_drop_zone_io.dart'
    if (dart.library.js_interop) 'external_composer_drop_zone_web.dart';

export 'external_composer_drop_zone_stub.dart'
    if (dart.library.io) 'external_composer_drop_zone_io.dart'
    if (dart.library.js_interop) 'external_composer_drop_zone_web.dart'
    show ExternalComposerDropChannel, ExternalDropListenerUnregister;

/// Wrapper widget that bridges OS / HTML5 external file, photo, voice clip, and
/// selected-text drag-and-drop events into [ChatComposer].
class ExternalComposerDropZone extends StatefulWidget {
  final Widget child;
  final ValueChanged<ComposerDropPayload> onPayloadDropped;
  final ValueChanged<bool>? onHoverChanged;

  const ExternalComposerDropZone({
    super.key,
    required this.child,
    required this.onPayloadDropped,
    this.onHoverChanged,
  });

  @override
  State<ExternalComposerDropZone> createState() =>
      _ExternalComposerDropZoneState();
}

class _ExternalComposerDropZoneState extends State<ExternalComposerDropZone> {
  ExternalDropListenerUnregister? _unregister;

  @override
  void initState() {
    super.initState();
    _unregister = ExternalComposerDropChannel.registerListener(
      onPayloadDropped: (ComposerDropPayload payload) {
        if (!mounted) return;
        widget.onPayloadDropped(payload);
      },
      onHoverChanged: (bool isHovering) {
        if (!mounted) return;
        widget.onHoverChanged?.call(isHovering);
      },
    );
  }

  @override
  void dispose() {
    _unregister?.call();
    _unregister = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}
