import 'package:flutter/foundation.dart';

import '../../features/composer/models/attachment_item.dart';
import 'voice_dictation_stub.dart'
    if (dart.library.io) 'voice_dictation_io.dart'
    if (dart.library.js_interop) 'voice_dictation_web.dart';

/// Cross-platform voice dictation and audio recording service.
abstract interface class VoiceDictationService {
  /// Optional test hook for simulating speech-to-text transcription in widget tests.
  static String? debugSimulatedTranscript;

  /// Optional test hook for simulating recorded audio clips in widget tests.
  static AttachmentItem? debugSimulatedAudioAttachment;

  /// Creates the platform-specific implementation.
  factory VoiceDictationService() => createVoiceDictationService();

  /// Most recent non-fatal speech-recognition diagnostic from the current or last
  /// session (e.g. browser `SpeechRecognition` `network` or `no-speech` error),
  /// surfaced if recording stops in STT-only mode with zero transcript.
  String? get lastDiagnosticError;

  /// Starts live microphone recording and speech recognition.
  ///
  /// [onTranscriptDelta] always receives the complete, deduplicated transcript
  /// accumulated so far for the active recording session (replacing any prior
  /// hypothesis from the same session rather than appending).
  Future<void> startRecording({
    required ValueChanged<String> onTranscriptDelta,
    required ValueChanged<AttachmentItem> onAudioClipRecorded,
    ValueChanged<String>? onError,
    ValueChanged<List<double>>? onWaveformUpdated,
    VoidCallback? onBargeInDetected,
    VoidCallback? onSilenceEndpoint,
    bool preferRawAudio = false,
  });

  /// Stops active recording session and flushes final transcript / audio clip.
  Future<void> stopRecording();
}
