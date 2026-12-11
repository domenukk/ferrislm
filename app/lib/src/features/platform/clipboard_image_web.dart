import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

const Duration _kCachedPasteTtl = Duration(seconds: 5);

bool _pasteListenerInstalled = false;
Uint8List? _cachedPastedImageBytes;
DateTime? _cachedImagePasteTimestamp;
String? _cachedPastedPlainText;
DateTime? _cachedTextPasteTimestamp;

/// Installs the DOM `paste` listener early so the very first paste gesture on Web
/// captures clipboard images and plain text without waiting for a prior read call.
void ensurePlatformClipboardPasteListenerInstalled() =>
    _ensureWebPasteListenerInstalled();

void _ensureWebPasteListenerInstalled() {
  if (_pasteListenerInstalled) {
    return;
  }
  _pasteListenerInstalled = true;
  web.window.addEventListener(
    'paste',
    (web.Event rawEvent) {
      try {
        final web.ClipboardEvent? pasteEvent =
            rawEvent.isA<web.ClipboardEvent>()
                ? rawEvent as web.ClipboardEvent
                : null;
        final web.DataTransfer? clipboardData = pasteEvent?.clipboardData;
        if (clipboardData == null) {
          return;
        }
        final web.FileList files = clipboardData.files;
        bool hasImageFile = false;
        for (int i = 0; i < files.length; i++) {
          final web.File? file = files.item(i);
          if (file != null && file.type.startsWith('image/')) {
            hasImageFile = true;
            _cachedPastedPlainText = null;
            _cachedTextPasteTimestamp = null;
            unawaited(
              _readBlobToBytes(file).then((bytes) {
                if (bytes.isNotEmpty) {
                  _cachedPastedImageBytes = bytes;
                  _cachedImagePasteTimestamp = DateTime.now();
                }
              }),
            );
            break;
          }
        }
        if (!hasImageFile) {
          final String pastedPlain = clipboardData.getData('text/plain');
          if (pastedPlain.isNotEmpty) {
            _cachedPastedImageBytes = null;
            _cachedImagePasteTimestamp = null;
            _cachedPastedPlainText = pastedPlain;
            _cachedTextPasteTimestamp = DateTime.now();
          }
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[ClipboardImageWeb] DOM paste event listener fallback: $err\n$stackTrace',
        );
      }
    }.toJS,
  );
}

/// Reads PNG/JPEG/WebP/GIF image bytes from the browser clipboard via W3C
/// `navigator.clipboard.read()` or the most recent DOM `paste` event.
Future<Uint8List?> readPlatformClipboardImageBytes() async {
  _ensureWebPasteListenerInstalled();

  try {
    final JSAny? injected =
        globalContext.getProperty<JSAny?>('__flmClipboardImageBytes'.toJS);
    if (injected != null) {
      if (injected.isA<JSUint8Array>()) {
        final Uint8List bytes = (injected as JSUint8Array).toDart;
        if (bytes.isNotEmpty) {
          return bytes;
        }
      }
    }
  } catch (err, stackTrace) {
    debugPrint(
      '[ClipboardImageWeb] Injected clipboard read fallback: $err\n$stackTrace',
    );
  }

  final Uint8List? cached = _cachedPastedImageBytes;
  final DateTime? ts = _cachedImagePasteTimestamp;
  if (cached != null &&
      cached.isNotEmpty &&
      ts != null &&
      DateTime.now().difference(ts) <= _kCachedPasteTtl) {
    _cachedPastedImageBytes = null;
    _cachedImagePasteTimestamp = null;
    return cached;
  }

  try {
    final web.Clipboard clipboard = web.window.navigator.clipboard;
    final JSPromise<JSArray<web.ClipboardItem>> promise = clipboard.read();
    final List<web.ClipboardItem> items = (await promise.toDart).toDart;
    for (final web.ClipboardItem item in items) {
      final List<String> types =
          item.types.toDart.map((JSString t) => t.toDart).toList();
      for (final String mime in types) {
        if (mime.startsWith('image/')) {
          final web.Blob blob = await item.getType(mime).toDart;
          final Uint8List bytes = await _readBlobToBytes(blob);
          if (bytes.isNotEmpty) {
            return bytes;
          }
        }
      }
    }
  } catch (err, stackTrace) {
    debugPrint(
      '[ClipboardImageWeb] navigator.clipboard.read() image extraction failed: $err\n$stackTrace',
    );
  }
  return null;
}

/// Reads plain text directly from cached DOM `paste` or `navigator.clipboard.readText()` on Web.
Future<String?> readPlatformClipboardTextDirect() async {
  final String? cachedText = _cachedPastedPlainText;
  final DateTime? ts = _cachedTextPasteTimestamp;
  if (cachedText != null &&
      cachedText.isNotEmpty &&
      ts != null &&
      DateTime.now().difference(ts) <= _kCachedPasteTtl) {
    _cachedPastedPlainText = null;
    _cachedTextPasteTimestamp = null;
    return cachedText;
  }
  try {
    final JSString jsText =
        await web.window.navigator.clipboard.readText().toDart;
    return jsText.toDart;
  } catch (err, stackTrace) {
    debugPrint(
      '[ClipboardImageWeb] navigator.clipboard.readText() failed: $err\n$stackTrace',
    );
    return null;
  }
}

Future<Uint8List> _readBlobToBytes(web.Blob blob) async {
  try {
    final JSArrayBuffer buffer = await blob.arrayBuffer().toDart;
    return buffer.toDart.asUint8List();
  } catch (err, stackTrace) {
    debugPrint(
      '[ClipboardImageWeb] Blob reading failed: $err\n$stackTrace',
    );
    return Uint8List(0);
  }
}
