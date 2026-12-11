import 'dart:typed_data';

/// No-op on stub platforms where no DOM paste listener exists.
void ensurePlatformClipboardPasteListenerInstalled() {}

/// Web/stub fallback when native clipboard image APIs are unavailable.
Future<Uint8List?> readPlatformClipboardImageBytes() async => null;

/// Optional direct platform text clipboard reader (returns `null` to use Flutter `Clipboard.getData`).
Future<String?> readPlatformClipboardTextDirect() async => null;
