import 'package:flutter/foundation.dart';

/// Playback speed options for Text-to-Speech read-aloud (`0.75x` to `2.0x`).
enum TtsPlaybackSpeed {
  speed0_75(0.75, '0.75x'),
  speed1_0(1.0, '1.0x'),
  speed1_25(1.25, '1.25x'),
  speed1_5(1.5, '1.5x'),
  speed2_0(2.0, '2.0x');

  final double value;
  final String label;

  const TtsPlaybackSpeed(this.value, this.label);
}

/// Policy governing when assistant responses are automatically spoken aloud via `flutter_tts`.
///
/// Mirrors `flm_config::voice::TtsResponseMode` in `crates/flm-config/src/voice.rs`.
enum TtsResponseMode {
  /// Default: Only speak assistant responses automatically when the user's input for that turn
  /// was via Speech-to-Text (`STT`). Keyboard-typed prompts remain silent.
  whenInputWasStt(
    tomlValue: 'when_input_was_stt',
    label: 'Only When Input Was STT (Default)',
    shortLabel: 'STT Only',
  ),

  /// Speak all assistant responses aloud at all times (both typed and spoken prompts).
  alwaysEnabled(
    tomlValue: 'always_enabled',
    label: 'Enabled at All Times',
    shortLabel: 'Always On',
  ),

  /// Disable automatic Text-to-Speech at all times.
  alwaysDisabled(
    tomlValue: 'always_disabled',
    label: 'Disabled at All Times',
    shortLabel: 'Disabled',
  );

  final String tomlValue;
  final String label;
  final String shortLabel;

  const TtsResponseMode({
    required this.tomlValue,
    required this.label,
    required this.shortLabel,
  });

  /// Canonical wire/TOML string representation (`when_input_was_stt`, `always_enabled`, `always_disabled`).
  String get wireName => tomlValue;

  /// Human-readable display title for settings UI.
  String get displayName => label;

  /// Detailed policy description for settings UI.
  String get description {
    switch (this) {
      case TtsResponseMode.whenInputWasStt:
        return 'Only read responses aloud when the prompt was entered via Speech-to-Text (keyboard prompts stay silent).';
      case TtsResponseMode.alwaysEnabled:
        return 'Read all assistant responses aloud automatically (both keyboard and voice prompts).';
      case TtsResponseMode.alwaysDisabled:
        return 'Never read assistant responses aloud automatically.';
    }
  }

  /// Parses a [TtsResponseMode] from its wire/TOML name, defaulting to [TtsResponseMode.whenInputWasStt].
  static TtsResponseMode fromWireName(String? raw) {
    switch (raw) {
      case 'always_enabled':
        return TtsResponseMode.alwaysEnabled;
      case 'always_disabled':
        return TtsResponseMode.alwaysDisabled;
      case 'when_input_was_stt':
      default:
        return TtsResponseMode.whenInputWasStt;
    }
  }

  /// Returns `true` if TTS should automatically speak the assistant response for a turn.
  bool shouldAutoSpeak({required bool inputWasStt}) {
    switch (this) {
      case TtsResponseMode.whenInputWasStt:
        return inputWasStt;
      case TtsResponseMode.alwaysEnabled:
        return true;
      case TtsResponseMode.alwaysDisabled:
        return false;
    }
  }

  /// Cycles to the next mode (`whenInputWasStt -> alwaysEnabled -> alwaysDisabled`).
  TtsResponseMode get next {
    switch (this) {
      case TtsResponseMode.whenInputWasStt:
        return TtsResponseMode.alwaysEnabled;
      case TtsResponseMode.alwaysEnabled:
        return TtsResponseMode.alwaysDisabled;
      case TtsResponseMode.alwaysDisabled:
        return TtsResponseMode.whenInputWasStt;
    }
  }

  /// Parses a canonical Rust `agent.toml` string into a [TtsResponseMode].
  static TtsResponseMode fromTomlString(String? raw) {
    switch (raw?.trim().toLowerCase()) {
      case 'always_enabled':
      case 'always':
      case 'enabled':
        return TtsResponseMode.alwaysEnabled;
      case 'always_disabled':
      case 'never':
      case 'disabled':
        return TtsResponseMode.alwaysDisabled;
      case 'when_input_was_stt':
      default:
        return TtsResponseMode.whenInputWasStt;
    }
  }
}

/// State of the Text-to-Speech (`flutter_tts` / Web SpeechSynthesis) voice response subsystem.
@immutable
class TtsState {
  /// Configured policy controlling when assistant responses are spoken aloud (`whenInputWasStt` by default).
  final TtsResponseMode responseMode;

  /// Whether TTS is currently speaking a message.
  final bool isSpeaking;

  /// Whether TTS playback is currently paused mid-message.
  final bool isPaused;

  /// Active playback speed (`1.0x` by default).
  final TtsPlaybackSpeed speed;

  /// ID of the message currently being read aloud (or paused), if any.
  final String? activeMessageId;

  /// Zero-based index of the sentence currently being spoken (`-1` when idle).
  final int activeSentenceIndex;

  /// Segmented sentences of the active message being spoken.
  final List<String> activeSentences;

  /// Last cleaned text spoken aloud by the TTS engine.
  final String? lastSpokenText;

  /// History of spoken texts during this session.
  final List<String> spokenHistory;

  const TtsState({
    this.responseMode = TtsResponseMode.whenInputWasStt,
    this.isSpeaking = false,
    this.isPaused = false,
    this.speed = TtsPlaybackSpeed.speed1_0,
    this.activeMessageId,
    this.activeSentenceIndex = -1,
    this.activeSentences = const <String>[],
    this.lastSpokenText,
    this.spokenHistory = const <String>[],
  });

  /// Convenience getter: true whenever automatic voice responses are not globally disabled.
  bool get autoSpeakVoiceResponses =>
      responseMode != TtsResponseMode.alwaysDisabled;

  /// Whether a message is currently speaking or paused in the read-aloud player.
  bool get hasActiveSession =>
      isSpeaking || isPaused || activeMessageId != null;

  /// Returns the text of the sentence currently being spoken, or [lastSpokenText].
  String? get currentSentenceText {
    if (activeSentenceIndex >= 0 &&
        activeSentenceIndex < activeSentences.length) {
      return activeSentences[activeSentenceIndex];
    }
    return lastSpokenText;
  }

  /// Evaluates whether the assistant reply for a turn should be spoken aloud.
  bool shouldSpeakTurn({required bool inputWasStt}) =>
      responseMode.shouldAutoSpeak(inputWasStt: inputWasStt);

  TtsState copyWith({
    TtsResponseMode? responseMode,
    bool? autoSpeakVoiceResponses,
    bool? isSpeaking,
    bool? isPaused,
    TtsPlaybackSpeed? speed,
    String? activeMessageId,
    int? activeSentenceIndex,
    List<String>? activeSentences,
    String? lastSpokenText,
    List<String>? spokenHistory,
    bool clearActiveMessage = false,
  }) {
    final TtsResponseMode resolvedMode = responseMode ??
        (autoSpeakVoiceResponses == null
            ? this.responseMode
            : (autoSpeakVoiceResponses
                ? TtsResponseMode.whenInputWasStt
                : TtsResponseMode.alwaysDisabled));
    return TtsState(
      responseMode: resolvedMode,
      isSpeaking: isSpeaking ?? this.isSpeaking,
      isPaused: clearActiveMessage ? false : (isPaused ?? this.isPaused),
      speed: speed ?? this.speed,
      activeMessageId:
          clearActiveMessage ? null : (activeMessageId ?? this.activeMessageId),
      activeSentenceIndex: clearActiveMessage
          ? -1
          : (activeSentenceIndex ?? this.activeSentenceIndex),
      activeSentences: clearActiveMessage
          ? const <String>[]
          : (activeSentences ?? this.activeSentences),
      lastSpokenText: lastSpokenText ?? this.lastSpokenText,
      spokenHistory: spokenHistory ?? this.spokenHistory,
    );
  }
}
