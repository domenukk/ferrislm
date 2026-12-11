import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'tts_models.dart';
import 'tts_service_stub.dart'
    if (dart.library.io) 'tts_service_io.dart'
    if (dart.library.js_interop) 'tts_service_web.dart'
    show platformSpeakText, platformStopSpeaking;
import 'tts_speech_sanitizer.dart';

export 'tts_models.dart';
export 'tts_speech_sanitizer.dart';

/// Controller for unified `flutter_tts` / Web SpeechSynthesis spoken assistant responses,
/// sentence-level streaming TTS, speed control, pause/resume, and VAD barge-in coordination.
class TtsNotifier extends StateNotifier<TtsState> {
  /// Optional listener notified whenever `isSpeaking` changes so the microphone VAD detector
  /// can enable/disable hands-free acoustic barge-in.
  static ValueChanged<bool>? onSpeakingStateChanged;

  /// Optional override for the Rust FFI speech sanitizer (`flm_ffi_clean_text_for_speech`),
  /// allowing unit tests to verify FFI delegation deterministically (`L150.E.3`).
  @visibleForTesting
  static String Function(String raw)? get ffiSpeechCleanerOverride =>
      TtsSpeechSanitizer.ffiSpeechCleanerOverride;

  @visibleForTesting
  static set ffiSpeechCleanerOverride(String Function(String raw)? override) {
    TtsSpeechSanitizer.ffiSpeechCleanerOverride = override;
  }

  /// Cleans markdown, `<think>` blocks, `<SYSTEM>` tags, and `<flm-artifact>` envelopes for natural speech.
  ///
  /// Delegates directly to [TtsSpeechSanitizer.cleanTextForSpeech].
  static String cleanTextForSpeech(String raw) =>
      TtsSpeechSanitizer.cleanTextForSpeech(raw);

  /// Splits raw or cleaned text into individual speakable sentences.
  ///
  /// Delegates directly to [TtsSpeechSanitizer.splitSpeechSentences].
  static List<String> splitSpeechSentences(String raw) =>
      TtsSpeechSanitizer.splitSpeechSentences(raw);

  int _playbackGeneration = 0;
  String? _streamingMessageId;
  String _streamingRawBuffer = '';
  int _streamingEmittedSentences = 0;
  Future<void>? _streamingDrainFuture;

  TtsNotifier() : super(const TtsState());

  void _notifySpeakingChanged(bool speaking) {
    onSpeakingStateChanged?.call(speaking);
  }

  /// Sets the active [TtsResponseMode] (synced from Rust `FlmConfig.voice.tts_response_mode`).
  void setResponseMode(TtsResponseMode mode) {
    if (mode == TtsResponseMode.alwaysDisabled &&
        (state.isSpeaking || state.isPaused)) {
      unawaited(stop());
    }
    state = state.copyWith(responseMode: mode);
  }

  /// Cycles through `Only When Input Was STT -> Enabled at All Times -> Disabled at All Times`.
  void cycleResponseMode() {
    setResponseMode(state.responseMode.next);
  }

  /// Toggles whether responses to voice prompts are automatically spoken aloud.
  void toggleAutoSpeak() {
    final nextMode = state.responseMode == TtsResponseMode.alwaysDisabled
        ? TtsResponseMode.whenInputWasStt
        : TtsResponseMode.alwaysDisabled;
    setResponseMode(nextMode);
  }

  /// Explicitly sets auto-speak mode.
  void setAutoSpeak(bool enabled) {
    setResponseMode(
      enabled
          ? TtsResponseMode.whenInputWasStt
          : TtsResponseMode.alwaysDisabled,
    );
  }

  /// Updates the active [TtsPlaybackSpeed] (`0.75x` to `2.0x`), restarting the current
  /// sentence at the new speed when playback is actively running.
  void setSpeed(TtsPlaybackSpeed speed) {
    final bool changed = state.speed != speed;
    final bool wasActivelySpeaking = state.isSpeaking && !state.isPaused;
    state = state.copyWith(speed: speed);
    if (changed && wasActivelySpeaking) {
      final String msgId = state.activeMessageId ?? 'tts_speed_update';
      final int resumeIndex = state.activeSentences.isEmpty
          ? 0
          : state.activeSentenceIndex.clamp(
              0,
              state.activeSentences.length - 1,
            );
      final String? textToReplay = state.activeSentences.isNotEmpty
          ? state.activeSentences.join(' ')
          : state.lastSpokenText;
      if (textToReplay != null && textToReplay.trim().isNotEmpty) {
        unawaited(
          speakMessage(
            msgId,
            textToReplay,
            startSentenceIndex: resumeIndex,
            speakBySentence: state.activeSentences.length > 1,
          ),
        );
      }
    }
  }

  /// Speaks [rawContent] aloud after sanitizing via [cleanTextForSpeech] (`L150.E.3`).
  Future<void> speak(
    String rawContent, {
    String messageId = 'tts_direct',
    int startSentenceIndex = 0,
    bool speakBySentence = false,
  }) async {
    await speakMessage(
      messageId,
      rawContent,
      startSentenceIndex: startSentenceIndex,
      speakBySentence: speakBySentence,
    );
  }

  /// Speaks an assistant message aloud (or stops if the same message is already speaking).
  Future<void> toggleSpeakMessage(String messageId, String rawContent) async {
    if ((state.isSpeaking || state.isPaused) &&
        state.activeMessageId == messageId) {
      await stop();
      return;
    }
    await speakMessage(messageId, rawContent);
  }

  /// Speaks the given message content using `flutter_tts` / platform speech synthesis.
  ///
  /// When [speakBySentence] is `true` or [startSentenceIndex] `> 0`, speaks each segmented
  /// sentence sequentially and updates [TtsState.activeSentenceIndex] on each boundary.
  Future<void> speakMessage(
    String messageId,
    String rawContent, {
    int startSentenceIndex = 0,
    bool speakBySentence = false,
  }) async {
    final String cleaned = cleanTextForSpeech(rawContent);
    if (cleaned.isEmpty) return;

    final List<String> sentences = splitSpeechSentences(rawContent);
    final List<String> effectiveSentences =
        sentences.isNotEmpty ? sentences : <String>[cleaned];
    final int clampedStart = effectiveSentences.isEmpty
        ? 0
        : startSentenceIndex.clamp(0, effectiveSentences.length - 1);
    final double safeRate =
        (state.speed.value.isFinite && state.speed.value > 0.0)
            ? state.speed.value.clamp(0.25, 4.0)
            : 1.0;

    final int gen = ++_playbackGeneration;
    _streamingMessageId = null;
    _streamingRawBuffer = '';
    _streamingEmittedSentences = 0;

    final List<String> updatedHistory = List<String>.from(state.spokenHistory);
    if (updatedHistory.isEmpty || updatedHistory.last != cleaned) {
      updatedHistory.add(cleaned);
    }

    state = state.copyWith(
      isSpeaking: true,
      isPaused: false,
      activeMessageId: messageId,
      activeSentenceIndex: clampedStart,
      activeSentences: effectiveSentences,
      lastSpokenText: cleaned,
      spokenHistory: updatedHistory,
    );
    _notifySpeakingChanged(true);

    try {
      if (!speakBySentence && clampedStart == 0) {
        await platformSpeakText(
          cleaned,
          rate: safeRate,
        );
      } else {
        for (int i = clampedStart; i < effectiveSentences.length; i++) {
          if (!mounted || _playbackGeneration != gen) {
            return;
          }
          state = state.copyWith(
            isSpeaking: true,
            isPaused: false,
            activeSentenceIndex: i,
          );
          await platformSpeakText(
            effectiveSentences[i],
            rate: safeRate,
          );
        }
      }
    } finally {
      if (mounted &&
          _playbackGeneration == gen &&
          state.activeMessageId == messageId &&
          !state.isPaused) {
        state = state.copyWith(isSpeaking: false, clearActiveMessage: true);
        _notifySpeakingChanged(false);
      }
    }
  }

  /// Incrementally buffers streaming token deltas during a turn and immediately speaks
  /// completed sentences outside `<think>` and fenced code blocks.
  void enqueueStreamingDelta(
    String messageId,
    String delta, {
    required bool inputWasStt,
  }) {
    if (delta.isEmpty || !state.shouldSpeakTurn(inputWasStt: inputWasStt)) {
      return;
    }
    if (_streamingMessageId != messageId) {
      _streamingMessageId = messageId;
      _streamingRawBuffer = '';
      _streamingEmittedSentences = 0;
    }
    _streamingRawBuffer += delta;
    final List<String> allSentences = splitSpeechSentences(_streamingRawBuffer);
    final int completeCount =
        allSentences.length > 1 ? allSentences.length - 1 : 0;
    if (completeCount <= _streamingEmittedSentences) {
      return;
    }
    final List<String> newlyCompleted = allSentences.sublist(
      _streamingEmittedSentences,
      completeCount,
    );
    _streamingEmittedSentences = completeCount;
    _enqueueSentenceBatch(
      messageId,
      newlyCompleted,
      cleanedSnapshot: cleanTextForSpeech(_streamingRawBuffer),
    );
  }

  /// Flushes any remaining tail sentences when token streaming completes for [messageId].
  Future<void> finalizeStreamingMessage(
    String messageId,
    String fullRawContent, {
    required bool inputWasStt,
  }) async {
    if (!state.shouldSpeakTurn(inputWasStt: inputWasStt)) {
      return;
    }
    final String cleaned = cleanTextForSpeech(fullRawContent);
    if (cleaned.isEmpty) {
      return;
    }
    if (_streamingMessageId != messageId || _streamingEmittedSentences == 0) {
      await speakMessage(messageId, fullRawContent);
      return;
    }
    final List<String> allSentences = splitSpeechSentences(fullRawContent);
    final List<String> remaining =
        allSentences.length > _streamingEmittedSentences
            ? allSentences.sublist(_streamingEmittedSentences)
            : const <String>[];
    _streamingMessageId = null;
    _streamingRawBuffer = '';
    _streamingEmittedSentences = 0;

    final List<String> updatedHistory = List<String>.from(state.spokenHistory);
    if (updatedHistory.isEmpty || updatedHistory.last != cleaned) {
      updatedHistory.add(cleaned);
    }
    state = state.copyWith(
      lastSpokenText: cleaned,
      spokenHistory: updatedHistory,
    );

    if (remaining.isNotEmpty) {
      _enqueueSentenceBatch(
        messageId,
        remaining,
        cleanedSnapshot: cleaned,
        markFinalOnComplete: true,
      );
    }
    final int gen = _playbackGeneration;
    final Future<void>? drain = _streamingDrainFuture;
    if (drain != null) {
      await drain;
    }
    if (mounted &&
        _playbackGeneration == gen &&
        state.activeMessageId == messageId &&
        !state.isPaused) {
      state = state.copyWith(isSpeaking: false, clearActiveMessage: true);
      _notifySpeakingChanged(false);
    }
  }

  void _enqueueSentenceBatch(
    String messageId,
    List<String> newSentences, {
    required String cleanedSnapshot,
    bool markFinalOnComplete = false,
  }) {
    if (newSentences.isEmpty) return;
    final List<String> combined = <String>[
      ...(state.activeMessageId == messageId
          ? state.activeSentences
          : const <String>[]),
      ...newSentences,
    ];
    final int startIdx = combined.length - newSentences.length;
    final int gen = state.activeMessageId == messageId && state.isSpeaking
        ? _playbackGeneration
        : ++_playbackGeneration;

    state = state.copyWith(
      isSpeaking: true,
      isPaused: false,
      activeMessageId: messageId,
      activeSentences: combined,
      activeSentenceIndex:
          state.activeSentenceIndex >= 0 ? state.activeSentenceIndex : 0,
      lastSpokenText: cleanedSnapshot,
    );
    _notifySpeakingChanged(true);

    final Future<void> prev = _streamingDrainFuture ?? Future<void>.value();
    _streamingDrainFuture = prev.then((_) async {
      for (int i = startIdx; i < combined.length; i++) {
        if (!mounted || _playbackGeneration != gen || state.isPaused) {
          return;
        }
        state = state.copyWith(
          isSpeaking: true,
          activeSentenceIndex: i,
        );
        await platformSpeakText(
          combined[i],
          rate: state.speed.value,
        );
      }
      if (markFinalOnComplete &&
          mounted &&
          _playbackGeneration == gen &&
          state.activeMessageId == messageId &&
          !state.isPaused) {
        state = state.copyWith(isSpeaking: false, clearActiveMessage: true);
        _notifySpeakingChanged(false);
      }
    });
  }

  /// Pauses active speech output at the current sentence index so [resume] can continue.
  Future<void> pause() async {
    if (!state.isSpeaking) return;
    _playbackGeneration++;
    state = state.copyWith(isSpeaking: false, isPaused: true);
    _notifySpeakingChanged(false);
    await platformStopSpeaking();
  }

  /// Resumes paused speech output from the current sentence index (or replays the last message).
  Future<void> resume() async {
    if (state.isSpeaking) return;
    final String msgId = state.activeMessageId ?? 'tts_manual_replay';
    if (state.activeSentences.isNotEmpty) {
      final int resumeIndex = state.activeSentenceIndex.clamp(
        0,
        state.activeSentences.length - 1,
      );
      final String joined = state.activeSentences.join(' ');
      await speakMessage(
        msgId,
        joined,
        startSentenceIndex: resumeIndex,
        speakBySentence: true,
      );
    } else if (state.lastSpokenText != null &&
        state.lastSpokenText!.trim().isNotEmpty) {
      await speakMessage(msgId, state.lastSpokenText!);
    }
  }

  /// Stops active speech output and clears the active message session.
  Future<void> stop() async {
    _playbackGeneration++;
    _streamingMessageId = null;
    _streamingRawBuffer = '';
    _streamingEmittedSentences = 0;
    state = state.copyWith(
      isSpeaking: false,
      isPaused: false,
      clearActiveMessage: true,
    );
    _notifySpeakingChanged(false);
    await platformStopSpeaking();
  }
}

/// Global Riverpod provider for `flutter_tts` / spoken assistant responses.
final ttsProvider = StateNotifierProvider<TtsNotifier, TtsState>((ref) {
  return TtsNotifier();
});
