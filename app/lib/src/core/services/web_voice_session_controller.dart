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

/// Pure-Dart Single Source of Truth coordinating Web voice dictation session generations,
/// TTS barge-in, silence endpoint detection, and re-entrant stop/cancel coalescing (`L209.C`).
final class WebVoiceSessionLifecycleController {
  static const double defaultBargeInThresholdDb = -32.0;
  static const int defaultBargeInMinFrames = 2;
  static const double defaultSpeechOnsetThresholdDb = -34.0;
  static const int defaultSpeechOnsetMinFrames = 2;
  static const double defaultSilenceThresholdDb = -45.0;
  static const int defaultSilenceEndpointMinFrames = 15;

  final double bargeInThresholdDb;
  final int bargeInMinFrames;
  final double speechOnsetThresholdDb;
  final int speechOnsetMinFrames;
  final double silenceThresholdDb;
  final int silenceEndpointMinFrames;

  int _sessionGeneration = 0;
  bool _isStopping = false;
  bool _isTtsSpeaking = false;
  bool _bargeInTriggered = false;
  int _consecutiveLoudFrames = 0;
  bool _heardSpeechInSession = false;
  int _consecutiveSpeechFrames = 0;
  int _consecutiveSilentFrames = 0;
  bool _suppressSilenceEndpointCallback = false;
  Future<void>? _activeStopFuture;

  WebVoiceSessionLifecycleController({
    this.bargeInThresholdDb = defaultBargeInThresholdDb,
    this.bargeInMinFrames = defaultBargeInMinFrames,
    this.speechOnsetThresholdDb = defaultSpeechOnsetThresholdDb,
    this.speechOnsetMinFrames = defaultSpeechOnsetMinFrames,
    this.silenceThresholdDb = defaultSilenceThresholdDb,
    this.silenceEndpointMinFrames = defaultSilenceEndpointMinFrames,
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
