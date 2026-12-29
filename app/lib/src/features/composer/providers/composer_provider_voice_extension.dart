part of 'composer_provider.dart';

const String _kNoAudioClipCapturedError =
    'No audio clip captured during voice recording. Check microphone input and try again.';
const int _kVoiceWaveformBarCount = 6;
const double _kVoiceWaveformMinDelta = 0.02;

bool _waveformBarsDiffer(List<double> previous, List<double> next) {
  if (previous.length != next.length) {
    return true;
  }
  for (int i = 0; i < next.length; i++) {
    if ((previous[i] - next[i]).abs() >= _kVoiceWaveformMinDelta) {
      return true;
    }
  }
  return false;
}

/// Voice dictation recording lifecycle, audio clip persistence, and speech-to-text
/// transcription ingestion extension for [ComposerNotifier].
extension ComposerProviderVoiceExtension on ComposerNotifier {
  void _startVoiceElapsedTimer() {
    _voiceElapsedTimer?.cancel();
    _voiceElapsedTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      if (!mounted || !_currentState.isRecordingVoice) {
        _voiceElapsedTimer?.cancel();
        return;
      }
      _currentState = _currentState.copyWith(
        voiceRecordingElapsed:
            _currentState.voiceRecordingElapsed + const Duration(seconds: 1),
      );
    });
  }

  void _stopVoiceElapsedTimer() {
    _voiceElapsedTimer?.cancel();
    _voiceElapsedTimer = null;
  }

  /// Updates [_activeVoiceSessionTranscript] with the latest authoritative cumulative
  /// transcript emitted by [VoiceDictationService] for the active session.
  ///
  /// Replacing the session snapshot (rather than appending with a brittle prefix
  /// heuristic) guarantees punctuation, casing, contraction, or word-count revisions
  /// during live dictation can never copy-paste earlier hypotheses repeatedly.
  String _applyVoiceSessionTranscriptSnapshot(String trimmedTranscript) {
    _activeVoiceSessionTranscript = trimmedTranscript;
    return _activeVoiceSessionTranscript;
  }

  String _composeWithVoiceSessionBase(String sessionTranscript) =>
      VoiceTranscriptAccumulator.composeWithBaseDraft(
        baseDraft: _voiceSessionBaseText,
        sessionTranscript: sessionTranscript,
      );

  void _finalizeStoppedVoiceRecording({required bool supportsNativeAudio}) {
    final bool hasSessionAudioClip = _receivedAudioClipDuringRecording ||
        _currentState.attachments.any(
          (AttachmentItem a) =>
              a.isAudio && _voiceSessionAddedAttachmentIds.contains(a.id),
        );
    final bool hasNativeAudioClip = supportsNativeAudio && hasSessionAudioClip;
    if (hasNativeAudioClip) {
      if (_lastRecordedAudioClip != null &&
          !_currentState.attachments
              .any((a) => a.id == _lastRecordedAudioClip!.id)) {
        addAttachment(_lastRecordedAudioClip!);
      }
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        isFromMicrophone: true,
        isFromSpeechToText: false,
        clearError: true,
      );
    } else if (_receivedTranscriptDuringRecording) {
      if (_activeVoiceSessionTranscript.isNotEmpty) {
        final String merged =
            _composeWithVoiceSessionBase(_activeVoiceSessionTranscript);
        if (_currentState.text.trim() != merged.trim()) {
          updateText(merged);
        }
      }
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        isFromSpeechToText: true,
        isFromMicrophone: true,
        clearError: true,
      );
    } else {
      final String? diagnostic = _voiceService.lastDiagnosticError?.trim();
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        errorMessage: (diagnostic != null && diagnostic.isNotEmpty)
            ? diagnostic
            : ComposerNotifier.noTranscriptError,
      );
    }
  }

  Future<void> _startVoiceRecordingSession({
    required bool supportsNativeAudio,
  }) async {
    _isCancellingVoiceRecording = false;
    final RuntimePermissionOutcome permOutcome =
        await _runtimePermissionService.ensurePermission(
      RuntimePermissionKind.microphone,
    );
    if (!mounted || _isCancellingVoiceRecording) {
      return;
    }
    if (!permOutcome.isGranted) {
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        errorMessage: permOutcome.userFacingErrorMessage,
      );
      return;
    }
    unawaited(_onMicrophonePermissionGranted?.call());

    _receivedTranscriptDuringRecording = false;
    _receivedAudioClipDuringRecording = false;
    _activeRecordingSupportsNativeAudio = supportsNativeAudio;
    _voiceSessionBaseText = _currentState.text;
    _voiceSessionBaseHadStt = _currentState.isFromSpeechToText;
    _voiceSessionBaseHadMic = _currentState.isFromMicrophone;
    _activeVoiceSessionTranscript = '';
    _lastRecordedAudioClip = null;
    _voiceSessionAddedAttachmentIds.clear();
    _currentState = _currentState.copyWith(
      isRecordingVoice: true,
      voiceRecordingElapsed: Duration.zero,
      voiceWaveformBars: ComposerState.defaultVoiceWaveformBars,
      clearError: true,
    );
    _startVoiceElapsedTimer();
    try {
      await _voiceService.startRecording(
        preferRawAudio: supportsNativeAudio,
        onTranscriptDelta: (String delta) {
          if (_isCancellingVoiceRecording || !mounted) {
            return;
          }
          final String trimmedDelta = delta.trim();
          if (trimmedDelta.isEmpty) {
            return;
          }
          if (_receivedTranscriptDuringRecording &&
              trimmedDelta == _activeVoiceSessionTranscript) {
            return;
          }
          _receivedTranscriptDuringRecording = true;
          final String sessionTranscript =
              _applyVoiceSessionTranscriptSnapshot(trimmedDelta);
          if (!_activeRecordingSupportsNativeAudio) {
            updateText(_composeWithVoiceSessionBase(sessionTranscript));
            if (!_currentState.isFromSpeechToText ||
                !_currentState.isFromMicrophone) {
              _currentState = _currentState.copyWith(
                isFromSpeechToText: true,
                isFromMicrophone: true,
              );
            }
          }
        },
        onAudioClipRecorded: (AttachmentItem audioAtt) {
          if (_isCancellingVoiceRecording || !mounted) {
            return;
          }
          _receivedAudioClipDuringRecording = true;
          _lastRecordedAudioClip = audioAtt;
          if (_activeRecordingSupportsNativeAudio &&
              !_currentState.attachments.any((a) => a.id == audioAtt.id)) {
            _voiceSessionAddedAttachmentIds.add(audioAtt.id);
            addAttachment(audioAtt);
          }
          _currentState = _currentState.copyWith(isFromMicrophone: true);
        },
        onWaveformUpdated: (List<double> bars) {
          if (mounted &&
              !_isCancellingVoiceRecording &&
              _currentState.isRecordingVoice &&
              bars.length == _kVoiceWaveformBarCount &&
              _waveformBarsDiffer(_currentState.voiceWaveformBars, bars)) {
            _currentState = _currentState.copyWith(voiceWaveformBars: bars);
          }
        },
        onBargeInDetected: () {
          if (!_isCancellingVoiceRecording) {
            _onVoiceBargeInDetected?.call();
          }
        },
        onSilenceEndpoint: () {
          if (_isCancellingVoiceRecording || !mounted) {
            return;
          }
          _stopVoiceElapsedTimer();
          _finalizeStoppedVoiceRecording(
            supportsNativeAudio: _activeRecordingSupportsNativeAudio,
          );
        },
        onError: (String err) {
          if (_isCancellingVoiceRecording || !mounted) {
            return;
          }
          debugPrint('[ComposerNotifier] Voice dictation error callback: $err');
          _stopVoiceElapsedTimer();
          _currentState = _currentState.copyWith(
            isRecordingVoice: false,
            voiceRecordingElapsed: Duration.zero,
            errorMessage: err,
          );
        },
      );
      if (!mounted || _isCancellingVoiceRecording) {
        _stopVoiceElapsedTimer();
        await _voiceService.stopRecording();
      }
    } catch (err, stackTrace) {
      debugPrint('Error starting voice recording: $err\n$stackTrace');
      _stopVoiceElapsedTimer();
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        errorMessage: 'Failed to start voice dictation: $err',
      );
    }
  }

  /// Toggles voice recording on or off via [VoiceDictationService].
  Future<void> toggleVoiceRecording({bool supportsNativeAudio = false}) async {
    if (_isTransitioningVoiceRecording) {
      return;
    }
    _isTransitioningVoiceRecording = true;
    try {
      if (_currentState.isRecordingVoice) {
        _stopVoiceElapsedTimer();
        try {
          await _voiceService.stopRecording();
        } catch (err, stackTrace) {
          debugPrint('Error stopping voice recording: $err\n$stackTrace');
          _currentState = _currentState.copyWith(
            isRecordingVoice: false,
            voiceRecordingElapsed: Duration.zero,
            errorMessage: 'Failed to stop voice dictation: $err',
          );
          return;
        }
        if (!mounted || _isCancellingVoiceRecording) {
          return;
        }
        _finalizeStoppedVoiceRecording(
          supportsNativeAudio:
              supportsNativeAudio || _activeRecordingSupportsNativeAudio,
        );
      } else {
        await _startVoiceRecordingSession(
          supportsNativeAudio: supportsNativeAudio,
        );
      }
    } finally {
      _isTransitioningVoiceRecording = false;
    }
  }

  /// Stops voice recording, attaches the recorded audio as a WAV attachment, and updates the token budget (`L93.C.1`).
  Future<void> stopVoiceRecordingAndAttachWav({
    bool supportsNativeAudio = false,
  }) async {
    if (!_currentState.isRecordingVoice || _isTransitioningVoiceRecording) {
      return;
    }
    _isTransitioningVoiceRecording = true;
    _stopVoiceElapsedTimer();
    try {
      try {
        await _voiceService.stopRecording();
      } catch (err, stackTrace) {
        debugPrint('Error stopping voice recording: $err\n$stackTrace');
      }
      if (!mounted || _isCancellingVoiceRecording) {
        return;
      }
      if (!_currentState.attachments
          .any((a) => a.isAudio || a.name.endsWith('.wav'))) {
        final AttachmentItem? recorded = _lastRecordedAudioClip ??
            VoiceDictationService.debugSimulatedAudioAttachment;
        final String? simulatedTranscript =
            VoiceDictationService.debugSimulatedTranscript;
        if (recorded != null) {
          addAttachment(recorded);
        } else if (simulatedTranscript != null &&
            simulatedTranscript.trim().isNotEmpty) {
          final Uint8List wavBytes =
              WavAudioEncoder.synthesizeFromTranscript(simulatedTranscript);
          final AttachmentItem audioItem =
              await FileIngestionHelper.createAudioAttachmentAsync(
            filename: 'voice_recording.wav',
            audioBytes: wavBytes,
          );
          addAttachment(audioItem);
        } else {
          final String? diagnostic = _voiceService.lastDiagnosticError?.trim();
          _currentState = _currentState.copyWith(
            isRecordingVoice: false,
            voiceRecordingElapsed: Duration.zero,
            errorMessage: (diagnostic != null && diagnostic.isNotEmpty)
                ? diagnostic
                : _kNoAudioClipCapturedError,
          );
          return;
        }
      }
      if (_activeVoiceSessionTranscript.isNotEmpty &&
          _currentState.text.trim().isEmpty &&
          !supportsNativeAudio) {
        updateText(_composeWithVoiceSessionBase(_activeVoiceSessionTranscript));
      }
      _currentState = _currentState.copyWith(
        isRecordingVoice: false,
        voiceRecordingElapsed: Duration.zero,
        isFromMicrophone: true,
        isFromSpeechToText:
            !supportsNativeAudio && _currentState.text.trim().isNotEmpty,
        clearError: true,
      );
    } finally {
      _isTransitioningVoiceRecording = false;
    }
  }

  /// Cancels voice recording without attaching audio or leaving dictated text (`L93.C.1`).
  Future<void> cancelVoiceRecording() async {
    if (!_currentState.isRecordingVoice && !_isTransitioningVoiceRecording) {
      return;
    }
    _isCancellingVoiceRecording = true;
    _stopVoiceElapsedTimer();
    try {
      await _voiceService.stopRecording();
    } catch (err, stackTrace) {
      debugPrint('Error cancelling voice recording: $err\n$stackTrace');
    } finally {
      _isCancellingVoiceRecording = false;
    }
    if (!mounted) return;
    final List<AttachmentItem> remainingAttachments = _currentState.attachments
        .where((AttachmentItem a) =>
            !_voiceSessionAddedAttachmentIds.contains(a.id))
        .toList(growable: false);
    _voiceSessionAddedAttachmentIds.clear();
    _lastRecordedAudioClip = null;
    _activeVoiceSessionTranscript = '';
    _receivedTranscriptDuringRecording = false;
    _receivedAudioClipDuringRecording = false;
    updateText(_voiceSessionBaseText);
    _currentState = _currentState.copyWith(
      attachments: remainingAttachments,
      isRecordingVoice: false,
      voiceRecordingElapsed: Duration.zero,
      isFromSpeechToText: _voiceSessionBaseHadStt,
      isFromMicrophone: _voiceSessionBaseHadMic,
      clearError: true,
    );
  }

  /// Attaches a real audio file to the trajectory DB (`AttachmentStoreService`) off the UI isolate and appends its
  /// Speech-to-Text [transcribedText] when the active model does not accept raw audio input.
  Future<void> attachAudioFileWithSpeechToText({
    required String filename,
    required Uint8List audioBytes,
    String? transcribedText,
    bool supportsNativeAudio = false,
  }) async {
    final AttachmentItem audioAttachment =
        await FileIngestionHelper.createAudioAttachmentAsync(
      filename: filename,
      audioBytes: audioBytes,
    );
    addAttachment(audioAttachment);
    final String? transcript = transcribedText?.trim();
    if (transcript == null || transcript.isEmpty) {
      if (supportsNativeAudio) {
        _currentState = _currentState.copyWith(clearError: true);
      } else {
        _currentState = _currentState.copyWith(
            errorMessage: ComposerNotifier.missingAudioTranscriptError);
      }
      return;
    }
    final current = _currentState.text.trim();
    final combined = current.isEmpty ? transcript : '$current $transcript';
    updateText(combined);
    _currentState =
        _currentState.copyWith(isFromSpeechToText: true, clearError: true);
  }
}
