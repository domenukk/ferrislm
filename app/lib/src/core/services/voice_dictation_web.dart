import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import '../../features/composer/models/attachment_item.dart';
import '../../features/composer/utils/wav_audio_encoder.dart';
import '../utils/file_ingestion_helper.dart';
import 'runtime_permission_service.dart';
import 'runtime_permission_service_web.dart';
import 'tts_service.dart';
import 'voice_dictation_service.dart';
import 'voice_transcript_accumulator.dart';
import 'web_voice_session_controller.dart';

/// Error surfaced when neither SpeechRecognition nor MediaRecorder could start.
const String kWebVoiceDictationUnavailableMessage =
    'Microphone access denied or unavailable. Please grant microphone permission.';

/// Diagnostic surfaced when the browser lacks `SpeechRecognition` (`webkitSpeechRecognition`).
const String kWebSpeechApiUnsupportedDiagnostic =
    'This browser does not support live Web SpeechRecognition. Use Chrome, Edge, or Safari for live dictation, or click "Stop & Attach Audio" with an audio-capable model.';

/// Diagnostic surfaced when browser cloud speech recognition reports a `network` error.
const String kWebSpeechNetworkErrorDiagnostic =
    'Browser speech recognition could not reach the speech service (network error). Use "Stop & Attach Audio" with an audio-capable model instead.';

/// Diagnostic surfaced when browser speech recognition ends without hearing speech.
const String kWebSpeechNoSpeechDiagnostic =
    'No speech was detected. Check that the right microphone is selected and speak clearly.';

/// Diagnostic surfaced when the active browser locale is unsupported by SpeechRecognition.
const String kWebSpeechLanguageUnsupportedDiagnostic =
    'Browser speech recognition does not support the current browser language.';

/// MIME type of the raw clip captured by the browser MediaRecorder.
const String _kWebAudioClipMimeType = 'audio/webm';
const String _kWebTranscodedWavMimeType = 'audio/wav';
const String _kWebTranscodedWavExtension = 'wav';
const int _kWebTargetWavSampleRateHz = WavAudioEncoder.defaultSampleRateHz;

/// Timeslice in milliseconds for MediaRecorder `dataavailable` chunk emission.
const int _kMediaRecorderTimesliceMs = 150;

/// Interval for Web Audio AnalyserNode waveform, barge-in, and silence endpointing sampling.
const Duration _kWebWaveformPollInterval = Duration(milliseconds: 100);
const int _kWebAnalyserFftSize = 256;

/// Delay in milliseconds for emitting test-injected simulated speech transcript.
const int _kSimulatedSpeechDelayMs = 120;

/// Upper bound waited for the MediaRecorder `stop` event and WAV transcoding before giving up.
const Duration _kMediaRecorderStopTimeout = Duration(seconds: 5);

/// Window waited for `SpeechRecognition.stop()` to flush its final `result`
/// event before closing the session.
const Duration _kSpeechRecognitionStopFlushTimeout =
    Duration(milliseconds: 800);

const List<double> _kDebugSimulatedWaveform = <double>[
  0.35,
  0.65,
  0.9,
  0.55,
  0.8,
  0.45,
];

const String _kSimulatedTranscriptGlobalProp = '__flmSimulatedSpeechTranscript';
const String _kSpeechRecognitionCtor = 'SpeechRecognition';
const String _kWebkitSpeechRecognitionCtor = 'webkitSpeechRecognition';
const String _kEventResult = 'result';
const String _kEventError = 'error';
const String _kEventEnd = 'end';
const String _kEventDataAvailable = 'dataavailable';
const String _kEventStop = 'stop';
const String _kPropIsFinal = 'isFinal';
const String _kMethodAbort = 'abort';
const String _kConstraintAudio = 'audio';
const String _kErrCodeNotAllowed = 'not-allowed';
const String _kErrCodeServiceNotAllowed = 'service-not-allowed';
const String _kErrCodeAudioCapture = 'audio-capture';
const String _kErrCodeNetwork = 'network';
const String _kErrCodeNoSpeech = 'no-speech';
const String _kErrCodeLanguageNotSupported = 'language-not-supported';
const String _kErrCodeAborted = 'aborted';

extension type _JsSpeechRecognitionAlternative._(JSObject _)
    implements JSObject {
  external String? get transcript;
}

extension type _JsSpeechRecognitionResult._(JSObject _) implements JSObject {
  external int get length;
  external _JsSpeechRecognitionAlternative item(int index);
}

extension type _JsSpeechRecognitionResultList._(JSObject _)
    implements JSObject {
  external int get length;
  external _JsSpeechRecognitionResult item(int index);
}

extension type _JsSpeechRecognitionEvent._(JSObject _) implements web.Event {
  external _JsSpeechRecognitionResultList? get results;
}

extension type _JsSpeechRecognitionErrorEvent._(JSObject _)
    implements web.Event {
  external String? get error;
}

extension type _JsSpeechRecognition._(JSObject _) implements web.EventTarget {
  external set continuous(bool value);
  external set interimResults(bool value);
  external set lang(String value);
  external void start();
  external void stop();
  external void abort();
}

bool _readSpeechResultIsFinal(_JsSpeechRecognitionResult item) {
  final JSObject obj = item as JSObject;
  if (!obj.has(_kPropIsFinal)) {
    return false;
  }
  final JSAny? raw = obj.getProperty<JSAny?>(_kPropIsFinal.toJS);
  return raw != null && raw.isA<JSBoolean>() && (raw as JSBoolean).toDart;
}

void _abortOrStopSpeechRecognition(_JsSpeechRecognition recognition) {
  final JSObject obj = recognition as JSObject;
  if (obj.has(_kMethodAbort)) {
    recognition.abort();
  } else {
    recognition.stop();
  }
}

String? _resolveSupportedRecorderMimeType() =>
    resolveSupportedWebRecorderMimeType(
      (String mimeType) => web.MediaRecorder.isTypeSupported(mimeType),
    );

String _extensionForAudioMime(String mimeType) {
  final String lower = mimeType.toLowerCase();
  if (lower.contains('wav')) return 'wav';
  if (lower.contains('mp4')) return 'm4a';
  if (lower.contains('ogg')) return 'ogg';
  return 'webm';
}

_JsSpeechRecognition? _constructSpeechRecognitionIfSupported() {
  for (final String ctorName in const <String>[
    _kSpeechRecognitionCtor,
    _kWebkitSpeechRecognitionCtor,
  ]) {
    if (!globalContext.has(ctorName)) {
      continue;
    }
    final JSAny? rawCtor = globalContext.getProperty<JSAny?>(ctorName.toJS);
    if (rawCtor != null && rawCtor.isA<JSFunction>()) {
      final JSObject created =
          (rawCtor as JSFunction).callAsConstructor<JSObject>();
      return _JsSpeechRecognition._(created);
    }
  }
  return null;
}

class _WebVoiceDictationService implements VoiceDictationService {
  static WeakReference<_WebVoiceDictationService>? _activeWebRef;

  static void _handleTtsSpeakingStateChanged(bool speaking) {
    _activeWebRef?.target?._lifecycle.setTtsSpeaking(speaking);
  }

  _WebVoiceDictationService() {
    _activeWebRef = WeakReference<_WebVoiceDictationService>(this);
    TtsNotifier.onSpeakingStateChanged = _handleTtsSpeakingStateChanged;
  }

  final WebVoiceSessionLifecycleController _lifecycle =
      WebVoiceSessionLifecycleController();
  _JsSpeechRecognition? _speechRecognition;
  web.MediaRecorder? _mediaRecorder;
  web.MediaStream? _mediaStream;
  web.AudioContext? _audioContext;
  Timer? _waveformTimer;
  Timer? _recognitionRestartTimer;
  Completer<void>? _recognitionEndCompleter;
  bool _isActivelyRecording = false;
  bool _isSpeechRecognitionActive = false;
  bool _hasFatalSpeechError = false;
  bool _hasSimulatedTranscript = false;
  bool _preferRawAudio = false;
  bool _hasRetriedWithoutMediaRecorder = false;
  String _activeRecorderMimeType = _kWebAudioClipMimeType;
  String _committedSessionTranscript = '';
  String _activeRecognitionTranscript = '';
  String _lastEmittedSessionTranscript = '';
  String? _lastDiagnosticError;
  final List<web.Blob> _audioChunks = <web.Blob>[];
  ValueChanged<String>? _onTranscriptDelta;
  ValueChanged<AttachmentItem>? _onAudioClipRecorded;
  ValueChanged<String>? _onError;
  ValueChanged<List<double>>? _onWaveformUpdated;
  VoidCallback? _onBargeInDetected;
  VoidCallback? _onSilenceEndpoint;

  int get _sessionGeneration => _lifecycle.sessionGeneration;
  bool get _isStopping => _lifecycle.isStopping;

  @override
  String? get lastDiagnosticError => _lastDiagnosticError;

  bool get _hasDebugSession =>
      kDebugMode &&
      (VoiceDictationService.debugSimulatedTranscript != null ||
          VoiceDictationService.debugSimulatedAudioAttachment != null);

  void _abortActiveSessionResources() {
    _lifecycle.abortActiveSession();
    _isActivelyRecording = false;
    _isSpeechRecognitionActive = false;
    _onSilenceEndpoint = null;
    _recognitionRestartTimer?.cancel();
    _recognitionRestartTimer = null;
    _stopWebAudioWaveformAnalyser();

    final Completer<void>? endCompleter = _recognitionEndCompleter;
    _recognitionEndCompleter = null;
    if (endCompleter != null && !endCompleter.isCompleted) {
      endCompleter.complete();
    }

    final _JsSpeechRecognition? prevRecognition = _speechRecognition;
    _speechRecognition = null;
    if (prevRecognition != null) {
      try {
        _abortOrStopSpeechRecognition(prevRecognition);
      } catch (err) {
        debugPrint(
          '[VoiceDictationWeb] Aborting prior SpeechRecognition failed: $err',
        );
      }
    }

    _releaseMediaRecorderOnly();
  }

  void _releaseMediaRecorderOnly() {
    _stopWebAudioWaveformAnalyser();

    final web.MediaRecorder? prevRecorder = _mediaRecorder;
    _mediaRecorder = null;
    if (prevRecorder != null) {
      try {
        prevRecorder.stop();
      } catch (err) {
        debugPrint(
          '[VoiceDictationWeb] Stopping MediaRecorder failed: $err',
        );
      }
    }

    final web.MediaStream? prevStream = _mediaStream;
    _mediaStream = null;
    if (prevStream != null) {
      try {
        for (final web.MediaStreamTrack track
            in prevStream.getTracks().toDart) {
          track.stop();
        }
      } catch (err) {
        debugPrint(
          '[VoiceDictationWeb] Stopping MediaStream tracks failed: $err',
        );
      }
    }
    _audioChunks.clear();
  }

  bool get _hasActiveMediaFallback =>
      _mediaRecorder != null || _mediaStream != null;

  bool get _hasAnySessionTranscript =>
      _committedSessionTranscript.trim().isNotEmpty ||
      _activeRecognitionTranscript.trim().isNotEmpty;

  void _commitActiveRecognitionTranscript({bool emitIfChanged = false}) {
    if (_activeRecognitionTranscript.isEmpty) {
      return;
    }
    _committedSessionTranscript =
        VoiceTranscriptAccumulator.appendCommittedSegment(
      _committedSessionTranscript,
      _activeRecognitionTranscript,
      nextIsFinal: true,
    );
    _activeRecognitionTranscript = '';
    if (emitIfChanged) {
      final String committed = _committedSessionTranscript.trim();
      if (committed.isNotEmpty && committed != _lastEmittedSessionTranscript) {
        _lastEmittedSessionTranscript = committed;
        _onTranscriptDelta?.call(committed);
      }
    }
  }

  /// Applies a terminal outcome when `SpeechRecognition` has ended or failed to restart.
  ///
  /// Always clears `_speechRecognition` (preventing a later manual Stop from stalling
  /// for [_kSpeechRecognitionStopFlushTimeout] on an already-ended recognizer). When no
  /// `MediaRecorder` fallback remains, closes the session and either finalizes the
  /// committed transcript or reports a diagnostic error.
  void _applyTerminalSpeechEndAction(
    WebSpeechEndAction action, {
    String? fallbackDiagnostic,
  }) {
    _recognitionRestartTimer?.cancel();
    _recognitionRestartTimer = null;
    _isSpeechRecognitionActive = false;
    _speechRecognition = null;
    final Completer<void>? endCompleter = _recognitionEndCompleter;
    _recognitionEndCompleter = null;
    if (endCompleter != null && !endCompleter.isCompleted) {
      endCompleter.complete();
    }
    switch (action) {
      case WebSpeechEndAction.none:
      case WebSpeechEndAction.restart:
      case WebSpeechEndAction.keepMediaRecorderOnly:
        return;
      case WebSpeechEndAction.finalizeSessionWithTranscript:
        _commitActiveRecognitionTranscript(emitIfChanged: true);
        final VoidCallback? endpointCb = _onSilenceEndpoint;
        _isActivelyRecording = false;
        _lifecycle.abortActiveSession();
        _clearSessionCallbacks();
        endpointCb?.call();
      case WebSpeechEndAction.terminateSessionWithError:
        final String existing = (_lastDiagnosticError ?? '').trim();
        final String diagnostic = existing.isNotEmpty
            ? existing
            : (fallbackDiagnostic ?? kWebSpeechNoSpeechDiagnostic);
        _lastDiagnosticError = diagnostic;
        final ValueChanged<String>? errCb = _onError;
        _isActivelyRecording = false;
        _lifecycle.abortActiveSession();
        _clearSessionCallbacks();
        errCb?.call(diagnostic);
    }
  }

  void _clearSessionCallbacks() {
    _onTranscriptDelta = null;
    _onAudioClipRecorded = null;
    _onError = null;
    _onWaveformUpdated = null;
    _onBargeInDetected = null;
    _onSilenceEndpoint = null;
  }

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
    _abortActiveSessionResources();
    final int sessionId = _lifecycle.beginNewSession();
    _isActivelyRecording = true;
    _hasFatalSpeechError = false;
    _preferRawAudio = preferRawAudio;
    _hasRetriedWithoutMediaRecorder = false;
    _committedSessionTranscript = '';
    _activeRecognitionTranscript = '';
    _lastEmittedSessionTranscript = '';
    _lastDiagnosticError = null;
    _onTranscriptDelta = onTranscriptDelta;
    _onAudioClipRecorded = onAudioClipRecorded;
    _onError = onError;
    _onWaveformUpdated = onWaveformUpdated;
    _onBargeInDetected = onBargeInDetected;
    _onSilenceEndpoint = onSilenceEndpoint;
    _hasSimulatedTranscript = false;
    _audioChunks.clear();

    if (_hasDebugSession) {
      onWaveformUpdated?.call(_kDebugSimulatedWaveform);
      return;
    }

    String? lastError = _tryStartSpeechRecognition(sessionId);
    final String? recorderError = await _tryStartMediaRecorder(sessionId);
    if (sessionId != _sessionGeneration) {
      return;
    }
    lastError = recorderError ?? lastError;

    if (_speechRecognition == null &&
        _mediaRecorder == null &&
        !_hasSimulatedTranscript) {
      _isActivelyRecording = false;
      _onTranscriptDelta = null;
      _onAudioClipRecorded = null;
      _onError = null;
      _onWaveformUpdated = null;
      _onBargeInDetected = null;
      _onSilenceEndpoint = null;
      onError?.call(
        lastError == null
            ? kWebVoiceDictationUnavailableMessage
            : '$kWebVoiceDictationUnavailableMessage ($lastError)',
      );
    }
  }

  String? _tryStartSpeechRecognition(int sessionId) {
    try {
      final JSAny? injectedRaw = globalContext
          .getProperty<JSAny?>(_kSimulatedTranscriptGlobalProp.toJS);
      final String? injectedTranscript =
          (injectedRaw != null && injectedRaw.isA<JSString>())
              ? (injectedRaw as JSString).toDart
              : null;
      if (injectedTranscript != null && injectedTranscript.trim().isNotEmpty) {
        _hasSimulatedTranscript = true;
        Future<void>.delayed(
          const Duration(milliseconds: _kSimulatedSpeechDelayMs),
          () {
            if (sessionId != _sessionGeneration) {
              return;
            }
            final String trimmed = injectedTranscript.trim();
            _activeRecognitionTranscript = trimmed;
            _lastEmittedSessionTranscript = trimmed;
            _onTranscriptDelta?.call(trimmed);
          },
        );
      } else {
        final _JsSpeechRecognition? recognition =
            _constructSpeechRecognitionIfSupported();
        if (recognition == null) {
          _lastDiagnosticError = kWebSpeechApiUnsupportedDiagnostic;
          return null;
        }
        recognition.continuous = true;
        recognition.interimResults = true;
        final String browserLang = web.window.navigator.language.trim();
        if (browserLang.isNotEmpty) {
          recognition.lang = browserLang;
        }
        recognition.addEventListener(
          _kEventResult,
          (web.Event rawEvent) {
            if (sessionId != _sessionGeneration) {
              return;
            }
            final _JsSpeechRecognitionEvent event =
                _JsSpeechRecognitionEvent._(rawEvent as JSObject);
            final _JsSpeechRecognitionResultList? results = event.results;
            if (results == null) {
              return;
            }
            final List<SpeechRecognitionSegment> segments =
                <SpeechRecognitionSegment>[];
            for (int i = 0; i < results.length; i++) {
              final _JsSpeechRecognitionResult item = results.item(i);
              if (item.length > 0) {
                final String? transcript = item.item(0).transcript;
                if (transcript != null && transcript.trim().isNotEmpty) {
                  segments.add(
                    SpeechRecognitionSegment(
                      transcript: transcript,
                      isFinal: _readSpeechResultIsFinal(item),
                    ),
                  );
                }
              }
            }
            final String assembled =
                VoiceTranscriptAccumulator.assembleWebSpeechResults(segments);
            if (assembled.isEmpty) {
              return;
            }
            _lifecycle.recordSpeechRecognitionResult();
            final bool allFinal =
                segments.isNotEmpty && segments.every((s) => s.isFinal);
            _activeRecognitionTranscript = assembled;
            final String fullSession =
                VoiceTranscriptAccumulator.appendCommittedSegment(
              _committedSessionTranscript,
              assembled,
              nextIsFinal: allFinal,
            );
            if (fullSession.isNotEmpty &&
                fullSession != _lastEmittedSessionTranscript) {
              _lastEmittedSessionTranscript = fullSession;
              _onTranscriptDelta?.call(fullSession);
            }
          }.toJS,
        );
        recognition.addEventListener(
          _kEventError,
          (web.Event rawEvent) {
            if (sessionId != _sessionGeneration) {
              return;
            }
            final String errCode =
                _JsSpeechRecognitionErrorEvent._(rawEvent as JSObject).error ??
                    'unknown';
            debugPrint(
              '[VoiceDictationWeb] SpeechRecognition error event: $errCode',
            );
            _lifecycle.recordSpeechRecognitionError(errCode);
            switch (errCode) {
              case _kErrCodeNotAllowed:
              case _kErrCodeServiceNotAllowed:
                _hasFatalSpeechError = true;
                final String msg =
                    '$kWebVoiceDictationUnavailableMessage ($errCode)';
                _lastDiagnosticError = msg;
                final ValueChanged<String>? errCb = _onError;
                _abortActiveSessionResources();
                _clearSessionCallbacks();
                errCb?.call(msg);
              case _kErrCodeAudioCapture:
                final String msg =
                    '$kWebVoiceDictationUnavailableMessage ($errCode)';
                final bool hasMedia =
                    _mediaRecorder != null || _mediaStream != null;
                if (hasMedia && _preferRawAudio) {
                  // Keep MediaRecorder alive for native-audio models when browser STT hits mic contention.
                  _hasFatalSpeechError = true;
                  _lastDiagnosticError = msg;
                } else if (hasMedia &&
                    !_hasRetriedWithoutMediaRecorder &&
                    !_isStopping &&
                    _committedSessionTranscript.isEmpty &&
                    _activeRecognitionTranscript.isEmpty) {
                  // Release MediaRecorder once so Android Chrome SpeechRecognition can acquire the mic.
                  _hasRetriedWithoutMediaRecorder = true;
                  _lastDiagnosticError = msg;
                  _releaseMediaRecorderOnly();
                } else {
                  _hasFatalSpeechError = true;
                  _lastDiagnosticError = msg;
                  final ValueChanged<String>? errCb = _onError;
                  _abortActiveSessionResources();
                  _clearSessionCallbacks();
                  errCb?.call(msg);
                }
              case _kErrCodeNetwork:
                _hasFatalSpeechError = true;
                _lastDiagnosticError = kWebSpeechNetworkErrorDiagnostic;
                if (!_hasActiveMediaFallback && !_isStopping) {
                  _applyTerminalSpeechEndAction(
                    WebVoiceSessionLifecycleController.resolveTerminalEndAction(
                      hasActiveMediaRecorder: false,
                      hasAnySessionTranscript: _hasAnySessionTranscript,
                    ),
                    fallbackDiagnostic: kWebSpeechNetworkErrorDiagnostic,
                  );
                }
              case _kErrCodeLanguageNotSupported:
                _hasFatalSpeechError = true;
                _lastDiagnosticError = kWebSpeechLanguageUnsupportedDiagnostic;
                if (!_hasActiveMediaFallback && !_isStopping) {
                  _applyTerminalSpeechEndAction(
                    WebVoiceSessionLifecycleController.resolveTerminalEndAction(
                      hasActiveMediaRecorder: false,
                      hasAnySessionTranscript: _hasAnySessionTranscript,
                    ),
                    fallbackDiagnostic: kWebSpeechLanguageUnsupportedDiagnostic,
                  );
                }
              case _kErrCodeNoSpeech:
                _lastDiagnosticError ??= kWebSpeechNoSpeechDiagnostic;
              case _kErrCodeAborted:
                _hasFatalSpeechError = true;
                if (!_hasActiveMediaFallback && !_isStopping) {
                  _applyTerminalSpeechEndAction(
                    WebVoiceSessionLifecycleController.resolveTerminalEndAction(
                      hasActiveMediaRecorder: false,
                      hasAnySessionTranscript: _hasAnySessionTranscript,
                    ),
                    fallbackDiagnostic:
                        'Browser speech recognition error ($errCode).',
                  );
                }
              default:
                _lastDiagnosticError ??=
                    'Browser speech recognition error ($errCode).';
            }
          }.toJS,
        );
        recognition.addEventListener(
          _kEventEnd,
          (web.Event _) {
            if (sessionId != _sessionGeneration) {
              return;
            }
            _isSpeechRecognitionActive = false;
            _commitActiveRecognitionTranscript();
            final Completer<void>? endCompleter = _recognitionEndCompleter;
            if (_isStopping) {
              _speechRecognition = null;
              if (endCompleter != null && !endCompleter.isCompleted) {
                endCompleter.complete();
              }
              return;
            }
            final WebSpeechRestartDecision restartDecision =
                _lifecycle.decideSpeechRecognitionRestart(
              isActivelyRecording: _isActivelyRecording,
              hasFatalError: _hasFatalSpeechError,
              hasActiveMediaRecorder: _hasActiveMediaFallback,
              preferRawAudio: _preferRawAudio,
              hasAnySessionTranscript: _hasAnySessionTranscript,
            );
            if (!restartDecision.shouldRestart) {
              _applyTerminalSpeechEndAction(restartDecision.action);
              return;
            }
            if (restartDecision.releaseMediaRecorderFirst &&
                !_hasRetriedWithoutMediaRecorder) {
              _hasRetriedWithoutMediaRecorder = true;
              _releaseMediaRecorderOnly();
            }
            _recognitionRestartTimer?.cancel();
            _recognitionRestartTimer = Timer(
              restartDecision.delay,
              () {
                if (sessionId != _sessionGeneration ||
                    !_isActivelyRecording ||
                    _isStopping ||
                    _hasFatalSpeechError) {
                  return;
                }
                final _JsSpeechRecognition? activeRec = _speechRecognition;
                if (activeRec == null) {
                  return;
                }
                try {
                  _lifecycle.recordSpeechRecognitionStarted();
                  _isSpeechRecognitionActive = true;
                  activeRec.start();
                } catch (err) {
                  _isSpeechRecognitionActive = false;
                  debugPrint(
                    '[VoiceDictationWeb] SpeechRecognition auto-restart failed: $err',
                  );
                  _hasFatalSpeechError = true;
                  final String fallbackMsg =
                      'Browser speech recognition restart failed ($err).';
                  _lastDiagnosticError ??= fallbackMsg;
                  _applyTerminalSpeechEndAction(
                    WebVoiceSessionLifecycleController.resolveTerminalEndAction(
                      hasActiveMediaRecorder: _hasActiveMediaFallback,
                      hasAnySessionTranscript: _hasAnySessionTranscript,
                    ),
                    fallbackDiagnostic: fallbackMsg,
                  );
                }
              },
            );
          }.toJS,
        );
        _lifecycle.recordSpeechRecognitionStarted();
        _isSpeechRecognitionActive = true;
        recognition.start();
        _speechRecognition = recognition;
      }
      return null;
    } catch (err, stackTrace) {
      debugPrint(
        'Web SpeechRecognition initialization failed: $err\n$stackTrace',
      );
      _isSpeechRecognitionActive = false;
      _speechRecognition = null;
      _lastDiagnosticError = err.toString();
      return err.toString();
    }
  }

  void _startWebAudioWaveformAnalyser(web.MediaStream stream) {
    _stopWebAudioWaveformAnalyser();
    if (stream.getAudioTracks().toDart.isEmpty) {
      return;
    }
    try {
      final web.AudioContext ctx = web.AudioContext();
      final web.MediaStreamAudioSourceNode source =
          ctx.createMediaStreamSource(stream);
      final web.AnalyserNode analyser = ctx.createAnalyser()
        ..fftSize = _kWebAnalyserFftSize;
      source.connect(analyser);
      _audioContext = ctx;
      final JSUint8Array sampleBuf = Uint8List(analyser.fftSize).toJS;
      _waveformTimer = Timer.periodic(_kWebWaveformPollInterval, (_) {
        try {
          analyser.getByteTimeDomainData(sampleBuf);
          final Uint8List bytes = sampleBuf.toDart;
          if (bytes.isEmpty) return;
          double sumSq = 0.0;
          final List<double> bars = List<double>.filled(6, 0.15);
          final int chunkLen = math.max(1, bytes.length ~/ 6);
          for (int b = 0; b < 6; b++) {
            final int start = b * chunkLen;
            final int end = b == 5
                ? bytes.length
                : math.min((b + 1) * chunkLen, bytes.length);
            double bandSq = 0.0;
            for (int i = start; i < end; i++) {
              final double norm = (bytes[i] - 128) / 128.0;
              bandSq += norm * norm;
              sumSq += norm * norm;
            }
            final double bandRms = math.sqrt(bandSq / math.max(1, end - start));
            final double bandDb = bandRms <= 1e-5
                ? -100.0
                : (20.0 * (math.log(bandRms) / math.ln10));
            final double height = ((bandDb + 55.0) / 49.0).clamp(0.0, 1.0);
            bars[b] = (0.15 + height * 0.85).clamp(0.15, 1.0);
          }
          _onWaveformUpdated?.call(List<double>.unmodifiable(bars));

          final double frameRms = math.sqrt(sumSq / bytes.length);
          final double frameDb = frameRms <= 1e-5
              ? -100.0
              : (20.0 * (math.log(frameRms) / math.ln10));
          final WebAnalyserFrameDecision decision =
              _lifecycle.evaluateFrameDb(frameDb);
          if (decision.bargeInTriggered) {
            _onBargeInDetected?.call();
          }
          if (decision.silenceEndpointTriggered) {
            unawaited(_stopRecordingInternal(triggeredBySilenceEndpoint: true));
          }
        } catch (err) {
          debugPrint('[VoiceDictationWeb] AnalyserNode poll error: $err');
        }
      });
    } catch (err) {
      debugPrint(
          '[VoiceDictationWeb] Web Audio AnalyserNode unavailable: $err');
    }
  }

  void _stopWebAudioWaveformAnalyser() {
    _waveformTimer?.cancel();
    _waveformTimer = null;
    final web.AudioContext? ctx = _audioContext;
    _audioContext = null;
    if (ctx != null) {
      try {
        unawaited(ctx.close().toDart);
      } catch (err) {
        debugPrint('[VoiceDictationWeb] AudioContext.close failed: $err');
      }
    }
  }

  Future<String?> _tryStartMediaRecorder(int sessionId) async {
    try {
      web.MediaStream? stream =
          takeLeasedWebMediaStream(RuntimePermissionKind.microphone);
      if (stream == null) {
        final web.MediaDevices? mediaDevices = resolveBrowserMediaDevices();
        if (mediaDevices != null) {
          final JSAny? rawConstraints =
              const <String, Object?>{_kConstraintAudio: true}.jsify();
          stream = await mediaDevices
              .getUserMedia(rawConstraints! as web.MediaStreamConstraints)
              .toDart;
        }
      }
      if (sessionId != _sessionGeneration) {
        if (stream != null) {
          for (final web.MediaStreamTrack track in stream.getTracks().toDart) {
            track.stop();
          }
        }
        return null;
      }
      if (stream != null) {
        _mediaStream = stream;
        _startWebAudioWaveformAnalyser(stream);
        final bool hasAudioTrack = stream.getAudioTracks().toDart.isNotEmpty;
        final String? supportedMime = _resolveSupportedRecorderMimeType();
        final web.MediaRecorder recorder =
            (hasAudioTrack && supportedMime != null)
                ? web.MediaRecorder(
                    stream,
                    web.MediaRecorderOptions(mimeType: supportedMime),
                  )
                : web.MediaRecorder(stream);
        _activeRecorderMimeType = resolveEffectiveWebRecorderMimeType(
          recorderReportedMime: recorder.mimeType,
          requestedMime: supportedMime,
          fallbackMime: _kWebAudioClipMimeType,
        );
        recorder.addEventListener(
          _kEventDataAvailable,
          (web.Event event) {
            if (sessionId != _sessionGeneration) {
              return;
            }
            if (event.isA<web.BlobEvent>()) {
              final web.Blob blob = (event as web.BlobEvent).data;
              if (blob.size > 0) {
                _audioChunks.add(blob);
              }
            }
          }.toJS,
        );
        recorder.start(_kMediaRecorderTimesliceMs);
        _mediaRecorder = recorder;
      }
      return null;
    } catch (err, stackTrace) {
      debugPrint('Web MediaRecorder initialization failed: $err\n$stackTrace');
      _mediaRecorder = null;
      _stopWebAudioWaveformAnalyser();
      final web.MediaStream? leakedStream = _mediaStream;
      _mediaStream = null;
      if (leakedStream != null) {
        try {
          for (final web.MediaStreamTrack track
              in leakedStream.getTracks().toDart) {
            track.stop();
          }
        } catch (trackErr) {
          debugPrint(
            '[VoiceDictationWeb] Stopping MediaStream tracks after MediaRecorder init failure failed: $trackErr',
          );
        }
      }
      return err.toString();
    }
  }

  @override
  Future<void> stopRecording() =>
      _stopRecordingInternal(triggeredBySilenceEndpoint: false);

  Future<void> _stopRecordingInternal({
    required bool triggeredBySilenceEndpoint,
  }) {
    final VoidCallback? endpointCb = _onSilenceEndpoint;
    if (!triggeredBySilenceEndpoint) {
      _onSilenceEndpoint = null;
    }
    return _lifecycle.coordinateStop(
      triggeredBySilenceEndpoint: triggeredBySilenceEndpoint,
      onSilenceEndpoint: endpointCb,
      performStop: (
        int stopSessionId,
        bool Function() isSessionStillCurrent,
      ) async {
        _isActivelyRecording = false;
        _recognitionRestartTimer?.cancel();
        _recognitionRestartTimer = null;
        _stopWebAudioWaveformAnalyser();

        final ValueChanged<String>? onTranscript = _onTranscriptDelta;
        final ValueChanged<AttachmentItem>? onAudioClip = _onAudioClipRecorded;
        _onError = null;
        _onWaveformUpdated = null;
        _onBargeInDetected = null;
        _onSilenceEndpoint = null;

        if (_hasDebugSession) {
          _onTranscriptDelta = null;
          _onAudioClipRecorded = null;
          if (onTranscript == null || onAudioClip == null) {
            return;
          }
          final String? transcript =
              VoiceDictationService.debugSimulatedTranscript;
          if (transcript != null) {
            onTranscript(transcript);
          }
          final AttachmentItem? clip =
              VoiceDictationService.debugSimulatedAudioAttachment;
          if (clip != null) {
            onAudioClip(clip);
          }
          return;
        }

        final List<Future<void>> pendingStops = <Future<void>>[];

        final _JsSpeechRecognition? recognition = _speechRecognition;
        final bool shouldFlushRecognition =
            recognition != null && _isSpeechRecognitionActive;
        _isSpeechRecognitionActive = false;
        _speechRecognition = null;
        if (shouldFlushRecognition) {
          final Completer<void> endCompleter = Completer<void>();
          _recognitionEndCompleter = endCompleter;
          try {
            recognition.stop();
            pendingStops.add(
              endCompleter.future.timeout(
                _kSpeechRecognitionStopFlushTimeout,
                onTimeout: () {},
              ),
            );
          } catch (err, stackTrace) {
            debugPrint('Error stopping SpeechRecognition: $err\n$stackTrace');
          }
        }

        final web.MediaRecorder? recorder = _mediaRecorder;
        if (recorder != null) {
          final Completer<void> completer = Completer<void>();
          recorder.addEventListener(
            _kEventStop,
            (web.Event _) {
              unawaited(() async {
                try {
                  if (_audioChunks.isNotEmpty &&
                      onAudioClip != null &&
                      isSessionStillCurrent()) {
                    final Uint8List rawBytes = await _readCombinedClipBytes();
                    if (!isSessionStillCurrent()) {
                      return;
                    }
                    final int timestamp = DateTime.now().millisecondsSinceEpoch;
                    final Uint8List? wavBytes =
                        await _tryTranscodeBlobBytesTo16kMonoWav(rawBytes);
                    if (!isSessionStillCurrent()) {
                      return;
                    }
                    if (wavBytes != null && wavBytes.isNotEmpty) {
                      onAudioClip(
                        FileIngestionHelper.createFromBytes(
                          filename:
                              'voice_recording_$timestamp.$_kWebTranscodedWavExtension',
                          bytes: wavBytes,
                          mimeTypeOverride: _kWebTranscodedWavMimeType,
                        ),
                      );
                    } else {
                      final String rawBaseMime =
                          _activeRecorderMimeType.split(';').first.trim();
                      final String baseMime = rawBaseMime.isEmpty
                          ? _kWebAudioClipMimeType
                          : rawBaseMime;
                      final String ext = _extensionForAudioMime(baseMime);
                      onAudioClip(
                        FileIngestionHelper.createFromBytes(
                          filename: 'voice_recording_$timestamp.$ext',
                          bytes: rawBytes,
                          mimeTypeOverride: baseMime,
                        ),
                      );
                    }
                  }
                } catch (err, stackTrace) {
                  debugPrint(
                    'Error assembling recorded audio clip: $err\n$stackTrace',
                  );
                } finally {
                  if (!completer.isCompleted) {
                    completer.complete();
                  }
                }
              }());
            }.toJS,
          );

          try {
            recorder.stop();
            pendingStops.add(
              completer.future.timeout(
                _kMediaRecorderStopTimeout,
                onTimeout: () {
                  debugPrint(
                    '[VoiceDictationWeb] MediaRecorder did not emit `stop` within $_kMediaRecorderStopTimeout; discarding clip.',
                  );
                },
              ),
            );
          } catch (err, stackTrace) {
            debugPrint('Error stopping MediaRecorder: $err\n$stackTrace');
          }
          _mediaRecorder = null;
        }

        if (pendingStops.isNotEmpty) {
          await Future.wait(pendingStops);
        }

        if (stopSessionId == _sessionGeneration) {
          _recognitionEndCompleter = null;
          _onTranscriptDelta = null;
          _onAudioClipRecorded = null;
          final web.MediaStream? stream = _mediaStream;
          if (stream != null) {
            try {
              for (final web.MediaStreamTrack track
                  in stream.getTracks().toDart) {
                track.stop();
              }
            } catch (err, stackTrace) {
              debugPrint(
                'Error stopping MediaStream tracks: $err\n$stackTrace',
              );
            }
            _mediaStream = null;
          }
        }
      },
    );
  }

  /// Decodes a recorded browser audio clip with Web Audio and encodes a 16 kHz mono PCM16 WAV.
  ///
  /// Returns `null` when the browser cannot decode [rawBytes] (for example, synthetic mock blobs
  /// in headless tests), allowing the caller to fall back cleanly to the original container bytes.
  Future<Uint8List?> _tryTranscodeBlobBytesTo16kMonoWav(
    Uint8List rawBytes,
  ) async {
    if (rawBytes.isEmpty) {
      return null;
    }
    web.AudioContext? decodeCtx;
    try {
      decodeCtx = web.AudioContext();
      // Copy into a dedicated buffer because Web Audio decodeAudioData detaches its ArrayBuffer.
      final Uint8List ownedCopy = Uint8List.fromList(rawBytes);
      final web.AudioBuffer decoded =
          await decodeCtx.decodeAudioData(ownedCopy.buffer.toJS).toDart;
      final int channelCount = decoded.numberOfChannels;
      final int sourceSampleRate = decoded.sampleRate.round();
      if (channelCount <= 0 || decoded.length <= 0 || sourceSampleRate <= 0) {
        return null;
      }
      final List<Float32List> channels = <Float32List>[
        for (int ch = 0; ch < channelCount; ch++)
          decoded.getChannelData(ch).toDart,
      ];
      final Float32List mono = WavAudioEncoder.mixChannelsToMono(channels);
      return WavAudioEncoder.encodeFloat32MonoResampledToWav(
        mono,
        sourceSampleRate: sourceSampleRate,
        targetSampleRate: _kWebTargetWavSampleRateHz,
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[VoiceDictationWeb] AudioContext.decodeAudioData failed; falling back to raw recorded clip: $err\n$stackTrace',
      );
      return null;
    } finally {
      if (decodeCtx != null) {
        try {
          unawaited(decodeCtx.close().toDart);
        } catch (err) {
          debugPrint(
            '[VoiceDictationWeb] Closing decode AudioContext failed: $err',
          );
        }
      }
    }
  }

  /// Concatenates the buffered MediaRecorder chunks and reads them as bytes.
  Future<Uint8List> _readCombinedClipBytes() async {
    final String clipMimeType = _activeRecorderMimeType.trim().isEmpty
        ? _kWebAudioClipMimeType
        : _activeRecorderMimeType;
    final web.Blob combinedBlob = web.Blob(
      _audioChunks.toJS,
      web.BlobPropertyBag(type: clipMimeType),
    );
    try {
      final JSArrayBuffer arrayBuffer = await combinedBlob.arrayBuffer().toDart;
      return arrayBuffer.toDart.asUint8List();
    } catch (err, stackTrace) {
      debugPrint(
        '[VoiceDictationWeb] Blob.arrayBuffer() failed, falling back to FileReader: $err\n$stackTrace',
      );
      return _readViaFileReader(combinedBlob);
    }
  }

  Future<Uint8List> _readViaFileReader(web.Blob combinedBlob) {
    final web.FileReader reader = web.FileReader();
    final Completer<Uint8List> readCompleter = Completer<Uint8List>();
    reader.onloadend = (web.ProgressEvent _) {
      if (readCompleter.isCompleted) {
        return;
      }
      final JSAny? raw = reader.result;
      if (raw != null && raw.isA<JSArrayBuffer>()) {
        readCompleter.complete((raw as JSArrayBuffer).toDart.asUint8List());
      } else if (raw != null && raw.isA<JSUint8Array>()) {
        readCompleter.complete((raw as JSUint8Array).toDart);
      } else {
        readCompleter.completeError(
          StateError(
            'FileReader returned ${raw.runtimeType} instead of audio bytes',
          ),
        );
      }
    }.toJS;
    reader.onerror = (web.Event event) {
      if (!readCompleter.isCompleted) {
        readCompleter.completeError(StateError('FileReader error: $event'));
      }
    }.toJS;
    reader.readAsArrayBuffer(combinedBlob);
    return readCompleter.future;
  }
}

VoiceDictationService createVoiceDictationService() =>
    _WebVoiceDictationService();
