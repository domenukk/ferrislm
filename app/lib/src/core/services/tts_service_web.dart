import 'dart:async';
import 'dart:developer' as developer;
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

const String _kSpeechSynthesisProperty = 'speechSynthesis';
const String _kSpeechUtteranceConstructor = 'SpeechSynthesisUtterance';
const String _kEventStart = 'start';
const String _kEventEnd = 'end';
const String _kEventError = 'error';
const double _kMinSpeechRate = 0.5;
const double _kMaxSpeechRate = 2.5;
const double _kDefaultSpeechPitch = 1.0;
const Duration _kNoStartGraceTimeout = Duration(seconds: 4);
const int _kMinPlaybackTimeoutSeconds = 10;
const int _kMaxPlaybackTimeoutSeconds = 120;

Duration _computeUtteranceSafetyTimeout(String text, double rate) {
  final int wordCount =
      text.trim().isEmpty ? 1 : text.trim().split(RegExp(r'\s+')).length;
  final double effectiveRate = rate.clamp(_kMinSpeechRate, _kMaxSpeechRate);
  final int estimatedSeconds =
      ((wordCount / (2.0 * effectiveRate)) + 8.0).ceil();
  return Duration(
    seconds: estimatedSeconds.clamp(
      _kMinPlaybackTimeoutSeconds,
      _kMaxPlaybackTimeoutSeconds,
    ),
  );
}

Completer<void>? _activeUtteranceCompleter;

void _completeUtterance(Completer<void>? target) {
  if (target != null && !target.isCompleted) {
    target.complete();
  }
  if (identical(_activeUtteranceCompleter, target)) {
    _activeUtteranceCompleter = null;
  }
}

web.SpeechSynthesis? _resolveSpeechSynthesis() {
  final JSObject winObj = web.window as JSObject;
  if (!winObj.has(_kSpeechSynthesisProperty) ||
      !globalContext.has(_kSpeechUtteranceConstructor)) {
    return null;
  }
  final JSAny? raw = winObj.getProperty<JSAny?>(_kSpeechSynthesisProperty.toJS);
  if (raw == null || raw.isUndefinedOrNull) {
    return null;
  }
  return web.window.speechSynthesis;
}

Future<void> platformSpeakText(String text, {double rate = 1.0}) async {
  _completeUtterance(_activeUtteranceCompleter);
  final Completer<void> utteranceCompleter = Completer<void>();
  _activeUtteranceCompleter = utteranceCompleter;
  try {
    final web.SpeechSynthesis? synth = _resolveSpeechSynthesis();
    if (synth != null) {
      synth.cancel();
      final double clampedRate = rate.clamp(_kMinSpeechRate, _kMaxSpeechRate);
      final web.SpeechSynthesisUtterance utterance =
          web.SpeechSynthesisUtterance(text)
            ..rate = clampedRate
            ..pitch = _kDefaultSpeechPitch;
      bool didStart = false;
      Timer? noStartGuard;
      Timer? playbackGuard;
      void cancelGuards() {
        noStartGuard?.cancel();
        noStartGuard = null;
        playbackGuard?.cancel();
        playbackGuard = null;
      }

      utterance.addEventListener(
        _kEventStart,
        (web.Event _) {
          didStart = true;
          noStartGuard?.cancel();
          noStartGuard = null;
        }.toJS,
      );
      utterance.addEventListener(
        _kEventEnd,
        (web.Event _) {
          cancelGuards();
          _completeUtterance(utteranceCompleter);
        }.toJS,
      );
      utterance.addEventListener(
        _kEventError,
        (web.Event event) {
          cancelGuards();
          debugPrint(
            '[TtsServiceWeb] SpeechSynthesisUtterance error event: $event',
          );
          _completeUtterance(utteranceCompleter);
        }.toJS,
      );
      noStartGuard = Timer(_kNoStartGraceTimeout, () {
        if (!didStart && !utteranceCompleter.isCompleted && !synth.speaking) {
          debugPrint(
            '[TtsServiceWeb] SpeechSynthesis did not start within $_kNoStartGraceTimeout; releasing speaking state.',
          );
          cancelGuards();
          _completeUtterance(utteranceCompleter);
        }
      });
      playbackGuard =
          Timer(_computeUtteranceSafetyTimeout(text, clampedRate), () {
        if (!utteranceCompleter.isCompleted) {
          debugPrint(
            '[TtsServiceWeb] SpeechSynthesis playback safety timeout reached; releasing speaking state.',
          );
          cancelGuards();
          _completeUtterance(utteranceCompleter);
        }
      });
      synth.speak(utterance);
      try {
        await utteranceCompleter.future;
      } finally {
        cancelGuards();
      }
    } else {
      _completeUtterance(utteranceCompleter);
    }
  } catch (e, st) {
    debugPrint('[TtsServiceWeb] platformSpeakText failed: $e\n$st');
    _completeUtterance(utteranceCompleter);
    developer.log('Web speechSynthesis speak failed', error: e, stackTrace: st);
  }
}

Future<void> platformStopSpeaking() async {
  _completeUtterance(_activeUtteranceCompleter);
  try {
    _resolveSpeechSynthesis()?.cancel();
  } catch (e, st) {
    debugPrint('[TtsServiceWeb] platformStopSpeaking failed: $e\n$st');
    developer.log(
      'Web speechSynthesis cancel failed',
      error: e,
      stackTrace: st,
    );
  }
}
