import 'dart:typed_data';

/// Stub platform audio player when neither `dart:io` nor `dart:js_interop` is active.
abstract final class FerrisPlatformSoundPlayer {
  static void playWav({
    required String wireName,
    required Uint8List wavBytes,
    required bool isInteractive,
  }) {}
}
