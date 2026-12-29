import 'dart:async';

import 'package:flutter/foundation.dart';

/// Preferred browser `MediaRecorder` MIME candidates ordered by interoperability.
const List<String> kPreferredWebRecorderMimeTypes = <String>[
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/mp4',
  'audio/ogg;codecs=opus',
];

/// Resolves the first supported MIME type from [kPreferredWebRecorderMimeTypes],
/// returning `null` when the browser rejects all candidates (e.g. Safari builds
/// requiring default `MediaRecorder(stream)` without `MediaRecorderOptions`).
String? resolveSupportedWebRecorderMimeType(
  bool Function(String candidate) isTypeSupported,
) {
  try {
    for (final String candidate in kPreferredWebRecorderMimeTypes) {
      if (isTypeSupported(candidate)) {
        return candidate;
      }
    }
  } catch (err) {
    debugPrint(
      '[WebVoiceSessionController] MediaRecorder.isTypeSupported failed: $err',
    );
  }
  return null;
}

/// Picks the authoritative MIME type for a started `MediaRecorder` instance.
String resolveEffectiveWebRecorderMimeType({
  required String? recorderReportedMime,
  required String? requestedMime,
  required String fallbackMime,
}) {
  final String reported = (recorderReportedMime ?? '').trim();
  if (reported.isNotEmpty) {
    return reported;
  }
  final String requested = (requestedMime ?? '').trim();
  if (requested.isNotEmpty) {
    return requested;
  }
  return fallbackMime;
}

/// Result of evaluating one 100 ms Web Audio `AnalyserNode` RMS frame in dBFS.
final class WebAnalyserFrameDecision {
  final bool bargeInTriggered;
  final bool silenceEndpointTriggered;

  const WebAnalyserFrameDecision({
    required this.bargeInTriggered,
    required this.silenceEndpointTriggered,
  });
}

/// Result of deciding whether and how to restart browser `SpeechRecognition` after `end`.
@immutable
final class WebSpeechRestartDecision {
  final bool shouldRestart;
  final Duration delay;
  final bool releaseMediaRecorderFirst;

  const WebSpeechRestartDecision({
    required this.shouldRestart,
    this.delay = Duration.zero,
    this.releaseMediaRecorderFirst = false,
  });

  static const WebSpeechRestartDecision doNotRestart =
      WebSpeechRestartDecision(shouldRestart: false);
}

/// Pure-Dart Single Source of Truth coordinating Web voice dictation session generations,
/// TTS barge-in, silence endpoint detection, recognition restart throttling, and re-entrant stop/cancel coalescing (`L209.C`).
final class WebVoiceSessionLifecycleController {
  static const double defaultBargeInThresholdDb = -32.0;
  static const int defaultBargeInMinFrames = 2;
  static const double defaultSpeechOnsetThresholdDb = -34.0;
  static const int defaultSpeechOnsetMinFrames = 2;
  static const double defaultSilenceThresholdDb = -45.0;
  static const int defaultSilenceEndpointMinFrames = 15;
  static const int defaultMaxAutoRestarts = 20;
  static const int defaultMaxConsecutiveEmptyRestarts = 2;
  static const Duration defaultNormalRestartDelay = Duration(milliseconds: 150);
  static const List<Duration> defaultEmptyRestartBackoffDelays = <Duration>[
    Duration(milliseconds: 250),
    Duration(milliseconds: 700),
  ];
  static const String errCodeNoSpeech = 'no-speech';
  static const String errCodeAudioCapture = 'audio-capture';

  final double bargeInThresholdDb;
  final int bargeInMinFrames;
  final double speechOnsetThresholdDb;
  final int speechOnsetMinFrames;
  final double silenceThresholdDb;
  final int silenceEndpointMinFrames;
  final int maxAutoRestarts;
  final int maxConsecutiveEmptyRestarts;

  int _sessionGeneration = 0;
  bool _isStopping = false;
  bool _isTtsSpeaking = false;
  bool _bargeInTriggered = false;
  int _consecutiveLoudFrames = 0;
  bool _heardSpeechInSession = false;
  int _consecutiveSpeechFrames = 0;
  int _consecutiveSilentFrames = 0;
  bool _suppressSilenceEndpointCallback = false;
  int _autoRestartCount = 0;
  int _consecutiveEmptyRestarts = 0;
  bool _receivedResultSinceSpeechStart = false;
  String? _lastSpeechErrorSinceStart;
  Future<void>? _activeStopFuture;

  WebVoiceSessionLifecycleController({
    this.bargeInThresholdDb = defaultBargeInThresholdDb,
    this.bargeInMinFrames = defaultBargeInMinFrames,
    this.speechOnsetThresholdDb = defaultSpeechOnsetThresholdDb,
    this.speechOnsetMinFrames = defaultSpeechOnsetMinFrames,
    this.silenceThresholdDb = defaultSilenceThresholdDb,
    this.silenceEndpointMinFrames = defaultSilenceEndpointMinFrames,
    this.maxAutoRestarts = defaultMaxAutoRestarts,
    this.maxConsecutiveEmptyRestarts = defaultMaxConsecutiveEmptyRestarts,
  });

  int get sessionGeneration => _sessionGeneration;
  bool get isStopping => _isStopping;
  bool get isTtsSpeaking => _isTtsSpeaking;
  bool get heardSpeechInSession => _heardSpeechInSession;

  void setTtsSpeaking(bool speaking) {
    _isTtsSpeaking = speaking;
    if (!speaking) {
      _bargeInTriggered = false;
      _consecutiveLoudFrames = 0;
    }
  }

  /// Invalidates any prior session and advances [sessionGeneration] for a fresh recording.
  int beginNewSession() {
    _sessionGeneration++;
    _isStopping = false;
    _activeStopFuture = null;
    _suppressSilenceEndpointCallback = false;
    _bargeInTriggered = false;
    _consecutiveLoudFrames = 0;
    _heardSpeechInSession = false;
    _consecutiveSpeechFrames = 0;
    _consecutiveSilentFrames = 0;
    _autoRestartCount = 0;
    _consecutiveEmptyRestarts = 0;
    _receivedResultSinceSpeechStart = false;
    _lastSpeechErrorSinceStart = null;
    return _sessionGeneration;
  }

  /// Invalidates any in-flight recording or stop/transcode callbacks.
  void abortActiveSession() {
    _sessionGeneration++;
    _isStopping = false;
    _activeStopFuture = null;
    _suppressSilenceEndpointCallback = true;
    _bargeInTriggered = false;
    _consecutiveLoudFrames = 0;
    _heardSpeechInSession = false;
    _consecutiveSpeechFrames = 0;
    _consecutiveSilentFrames = 0;
    _autoRestartCount = 0;
    _consecutiveEmptyRestarts = 0;
    _receivedResultSinceSpeechStart = false;
    _lastSpeechErrorSinceStart = null;
  }

  /// Marks that `SpeechRecognition.start()` has just been invoked for the active session.
  void recordSpeechRecognitionStarted() {
    _receivedResultSinceSpeechStart = false;
    _lastSpeechErrorSinceStart = null;
  }

  /// Marks that a non-empty `SpeechRecognition` result arrived during the current attempt.
  void recordSpeechRecognitionResult() {
    _receivedResultSinceSpeechStart = true;
    _lastSpeechErrorSinceStart = null;
    _consecutiveEmptyRestarts = 0;
  }

  /// Records the most recent `SpeechRecognition` error code within the current attempt.
  void recordSpeechRecognitionError(String errorCode) {
    _lastSpeechErrorSinceStart = errorCode;
  }

  /// Decides whether to auto-restart `SpeechRecognition` after an `end` event.
  ///
  /// Restarts promptly when the attempt produced real speech (so multi-sentence
  /// dictation continues across pauses on Chrome Android), but backs off and caps
  /// consecutive empty/`no-speech` restarts to prevent repeated chime/reload loops,
  /// and requests releasing an active `MediaRecorder` once when microphone contention
  /// occurs while transcribing to text.
  WebSpeechRestartDecision decideSpeechRecognitionRestart({
    required bool isActivelyRecording,
    required bool hasFatalError,
    required bool hasActiveMediaRecorder,
    required bool preferRawAudio,
    required bool hasAnySessionTranscript,
  }) {
    if (_isStopping ||
        !isActivelyRecording ||
        hasFatalError ||
        _autoRestartCount >= maxAutoRestarts) {
      return WebSpeechRestartDecision.doNotRestart;
    }
    if (!_receivedResultSinceSpeechStart) {
      if (_consecutiveEmptyRestarts >= maxConsecutiveEmptyRestarts) {
        return WebSpeechRestartDecision.doNotRestart;
      }
      final bool isMicContentionCandidate = !preferRawAudio &&
          hasActiveMediaRecorder &&
          !hasAnySessionTranscript &&
          (_lastSpeechErrorSinceStart == errCodeAudioCapture ||
              _lastSpeechErrorSinceStart == errCodeNoSpeech ||
              _consecutiveEmptyRestarts >= 1);
      final int delayIndex = _consecutiveEmptyRestarts.clamp(
        0,
        defaultEmptyRestartBackoffDelays.length - 1,
      );
      _consecutiveEmptyRestarts++;
      _autoRestartCount++;
      return WebSpeechRestartDecision(
        shouldRestart: true,
        delay: defaultEmptyRestartBackoffDelays[delayIndex],
        releaseMediaRecorderFirst: isMicContentionCandidate,
      );
    }
    _autoRestartCount++;
    return const WebSpeechRestartDecision(
      shouldRestart: true,
      delay: defaultNormalRestartDelay,
    );
  }

  /// Evaluates one frame RMS energy in dBFS for TTS barge-in or automatic silence endpointing.
  WebAnalyserFrameDecision evaluateFrameDb(double frameDb) {
    if (_isTtsSpeaking) {
      _consecutiveSpeechFrames = 0;
      _consecutiveSilentFrames = 0;
      if (frameDb >= bargeInThresholdDb) {
        _consecutiveLoudFrames++;
        if (_consecutiveLoudFrames >= bargeInMinFrames && !_bargeInTriggered) {
          _bargeInTriggered = true;
          return const WebAnalyserFrameDecision(
            bargeInTriggered: true,
            silenceEndpointTriggered: false,
          );
        }
      } else {
        _consecutiveLoudFrames = 0;
      }
      return const WebAnalyserFrameDecision(
        bargeInTriggered: false,
        silenceEndpointTriggered: false,
      );
    }

    _consecutiveLoudFrames = 0;
    if (frameDb >= speechOnsetThresholdDb) {
      _consecutiveSilentFrames = 0;
      if (!_heardSpeechInSession) {
        _consecutiveSpeechFrames++;
        if (_consecutiveSpeechFrames >= speechOnsetMinFrames) {
          _heardSpeechInSession = true;
        }
      }
      return const WebAnalyserFrameDecision(
        bargeInTriggered: false,
        silenceEndpointTriggered: false,
      );
    }

    _consecutiveSpeechFrames = 0;
    if (_heardSpeechInSession && frameDb < silenceThresholdDb && !_isStopping) {
      _consecutiveSilentFrames++;
      if (_consecutiveSilentFrames >= silenceEndpointMinFrames) {
        _heardSpeechInSession = false;
        _consecutiveSilentFrames = 0;
        return const WebAnalyserFrameDecision(
          bargeInTriggered: false,
          silenceEndpointTriggered: true,
        );
      }
    } else {
      _consecutiveSilentFrames = 0;
    }

    return const WebAnalyserFrameDecision(
      bargeInTriggered: false,
      silenceEndpointTriggered: false,
    );
  }

  /// Coordinates an async stop/transcode operation so concurrent callers (such as
  /// `cancelVoiceRecording()` arriving while silence-endpoint transcoding is still in flight)
  /// await the active stop future and suppress stale silence-endpoint finalization callbacks.
  Future<void> coordinateStop({
    required bool triggeredBySilenceEndpoint,
    required Future<void> Function(
      int stopSessionId,
      bool Function() isSessionStillCurrent,
    ) performStop,
    VoidCallback? onSilenceEndpoint,
  }) {
    final Future<void>? existing = _activeStopFuture;
    if (existing != null) {
      if (!triggeredBySilenceEndpoint) {
        _suppressSilenceEndpointCallback = true;
      }
      return existing;
    }

    final int stopSessionId = _sessionGeneration;
    _isStopping = true;
    _suppressSilenceEndpointCallback = !triggeredBySilenceEndpoint;
    _heardSpeechInSession = false;
    _consecutiveSpeechFrames = 0;
    _consecutiveSilentFrames = 0;

    late final Future<void> stopFuture;
    stopFuture = () async {
      try {
        await performStop(
          stopSessionId,
          () => stopSessionId == _sessionGeneration,
        );
        if (triggeredBySilenceEndpoint &&
            !_suppressSilenceEndpointCallback &&
            stopSessionId == _sessionGeneration) {
          onSilenceEndpoint?.call();
        }
      } finally {
        if (stopSessionId == _sessionGeneration) {
          _sessionGeneration++;
        }
        if (identical(_activeStopFuture, stopFuture)) {
          _activeStopFuture = null;
          _isStopping = false;
        }
      }
    }();
    _activeStopFuture = stopFuture;
    return stopFuture;
  }
}
