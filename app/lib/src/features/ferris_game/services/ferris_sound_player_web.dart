import 'dart:convert';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

/// Zero-dependency Web audio player caching pre-encoded `HTMLAudioElement` voices per cue.
abstract final class FerrisPlatformSoundPlayer {
  static const int _voicesPerCue = 2;
  static final Map<String, List<web.HTMLAudioElement>> _voicePools =
      <String, List<web.HTMLAudioElement>>{};
  static final Map<String, int> _nextVoiceIdx = <String, int>{};

  static void playWav({
    required String wireName,
    required Uint8List wavBytes,
    required bool isInteractive,
  }) {
    try {
      List<web.HTMLAudioElement>? pool = _voicePools[wireName];
      if (pool == null) {
        final String dataUri =
            'data:audio/wav;base64,${base64Encode(wavBytes)}';
        pool = List<web.HTMLAudioElement>.generate(
          _voicesPerCue,
          (_) => web.HTMLAudioElement()
            ..preload = 'auto'
            ..src = dataUri,
          growable: false,
        );
        _voicePools[wireName] = pool;
      }
      final int idx = (_nextVoiceIdx[wireName] ?? 0) % pool.length;
      _nextVoiceIdx[wireName] = idx + 1;
      final web.HTMLAudioElement el = pool[idx];
      el.currentTime = 0.0;
      el.play().toDart.then<void>(
        (_) {},
        onError: (Object err, StackTrace st) {
          debugPrint('[FerrisSoundEffectsWeb] audio play deferred: $err');
        },
      );
    } on Object catch (err) {
      debugPrint('[FerrisSoundEffectsWeb] audio unavailable: $err');
    }
  }
}
