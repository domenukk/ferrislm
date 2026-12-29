import 'package:flutter/foundation.dart';

import '../../features/composer/models/attachment_item.dart';
import 'voice_dictation_service.dart';

/// Error surfaced when the platform has no voice dictation implementation.
const String kStubVoiceDictationUnavailableMessage =
    'Voice dictation is not supported on this platform.';

class _StubVoiceDictationService implements VoiceDictationService {
  ValueChanged<String>? _onTranscript;
  ValueChanged<AttachmentItem>? _onAudioClip;

  @override
  String? get lastDiagnosticError => null;

  bool get _hasDebugSession =>
      kDebugMode &&
      (VoiceDictationService.debugSimulatedTranscript != null ||
          VoiceDictationService.debugSimulatedAudioAttachment != null);

  @override
  Future<void> startRecording({
    required ValueChanged<String> onTranscriptDelta,
    required ValueChanged<AttachmentItem> onAudioClipRecorded,
    ValueChanged<String>? onError,
    ValueChanged<List<double>>? onWaveformUpdated,
    VoidCallback? onBargeInDetected,
    VoidCallback? onSilenceEndpoint,
    bool preferRawAudio = false,
  }) async {
    if (!_hasDebugSession) {
      onError?.call(kStubVoiceDictationUnavailableMessage);
      return;
    }
    _onTranscript = onTranscriptDelta;
    _onAudioClip = onAudioClipRecorded;
    onWaveformUpdated?.call(const <double>[0.35, 0.65, 0.9, 0.55, 0.8, 0.45]);
  }

  @override
  Future<void> stopRecording() async {
    final ValueChanged<String>? onTranscript = _onTranscript;
    final ValueChanged<AttachmentItem>? onAudioClip = _onAudioClip;
    _onTranscript = null;
    _onAudioClip = null;
    if (!kDebugMode || onTranscript == null || onAudioClip == null) {
      return;
    }
    final String? transcript = VoiceDictationService.debugSimulatedTranscript;
    if (transcript != null) {
      onTranscript(transcript);
    }
    final AttachmentItem? clip =
        VoiceDictationService.debugSimulatedAudioAttachment;
    if (clip != null) {
      onAudioClip(clip);
    }
  }
}

VoiceDictationService createVoiceDictationService() =>
    _StubVoiceDictationService();
