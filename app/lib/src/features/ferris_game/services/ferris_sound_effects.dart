import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'ferris_sound_player_stub.dart'
    if (dart.library.io) 'ferris_sound_player_io.dart'
    if (dart.library.js_interop) 'ferris_sound_player_web.dart';

/// How strongly a cue is allowed to buzz the device.
enum FerrisHapticStrength {
  /// Never vibrates. Used for everything the simulation emits on its own.
  none,

  /// A single crisp tick, for a control the user just pressed.
  selection,

  /// A fuller thud, reserved for rare milestone moments.
  medium,
}

/// Why a cue is being played, which decides its rate limit and haptic policy.
///
/// The Reef Foundry simulation ticks several times per second, so cues it
/// raises on its own ([ambient]) must stay quiet and must never vibrate —
/// otherwise the device rattles continuously while the factory runs.
enum FerrisSoundImpact {
  /// Emitted by the background simulation. Heavily throttled, never haptic.
  ambient(
    minIntervalMs: 2600,
    hapticStrength: FerrisHapticStrength.none,
  ),

  /// Direct response to a tap. Snappy, with a light tick.
  interactive(
    minIntervalMs: 80,
    hapticStrength: FerrisHapticStrength.selection,
  ),

  /// Rare milestone: level up, perfect melody, geyser detonation.
  celebration(
    minIntervalMs: 260,
    hapticStrength: FerrisHapticStrength.medium,
  );

  final int minIntervalMs;
  final FerrisHapticStrength hapticStrength;

  const FerrisSoundImpact({
    required this.minIntervalMs,
    required this.hapticStrength,
  });
}

/// Subtle, pleasant underwater & companion sound cues for Ferris's Lagoon Sanctuary.
enum FerrisSoundCue {
  bubblePop(
    wireName: 'bubble_pop',
    startHz: 660.0,
    endHz: 960.0,
    harmonicHz: 1320.0,
    durationMs: 85,
    amplitude: 0.16,
    impact: FerrisSoundImpact.interactive,
  ),
  pearlChime(
    wireName: 'pearl_chime',
    startHz: 523.25,
    endHz: 783.99,
    harmonicHz: 659.25,
    durationMs: 175,
    amplitude: 0.18,
    impact: FerrisSoundImpact.ambient,
  ),
  coralPlant(
    wireName: 'coral_plant',
    startHz: 392.00,
    endHz: 587.33,
    harmonicHz: 784.00,
    durationMs: 110,
    amplitude: 0.18,
    impact: FerrisSoundImpact.interactive,
  ),
  crabPurr(
    wireName: 'crab_purr',
    startHz: 329.63,
    endHz: 554.37,
    harmonicHz: 440.00,
    durationMs: 160,
    amplitude: 0.20,
    impact: FerrisSoundImpact.interactive,
  ),
  tideSurge(
    wireName: 'tide_surge',
    startHz: 440.00,
    endHz: 880.00,
    harmonicHz: 659.25,
    durationMs: 220,
    amplitude: 0.20,
    impact: FerrisSoundImpact.celebration,
  ),
  urchinZap(
    wireName: 'urchin_zap',
    startHz: 740.00,
    endHz: 440.00,
    harmonicHz: 587.33,
    durationMs: 115,
    amplitude: 0.17,
    impact: FerrisSoundImpact.ambient,
  ),
  chatTurnReady(
    wireName: 'chat_turn_ready',
    startHz: 587.33,
    endHz: 880.00,
    harmonicHz: 1174.66,
    durationMs: 195,
    amplitude: 0.19,
    impact: FerrisSoundImpact.celebration,
  ),
  pocketAttackHit(
    wireName: 'pocket_attack_hit',
    startHz: 520.00,
    midHz: 340.00,
    endHz: 196.00,
    harmonicHz: 780.00,
    durationMs: 115,
    amplitude: 0.19,
    impact: FerrisSoundImpact.interactive,
  ),
  pocketSuperEffective(
    wireName: 'pocket_super_effective',
    startHz: 523.25,
    midHz: 659.25,
    endHz: 1046.50,
    harmonicHz: 1318.51,
    durationMs: 195,
    amplitude: 0.22,
    impact: FerrisSoundImpact.celebration,
  ),
  pocketPodThrow(
    wireName: 'pocket_pod_throw',
    startHz: 440.00,
    midHz: 659.25,
    endHz: 880.00,
    harmonicHz: 1174.66,
    durationMs: 135,
    amplitude: 0.18,
    impact: FerrisSoundImpact.interactive,
  ),
  pocketPodGotcha(
    wireName: 'pocket_pod_gotcha',
    startHz: 523.25,
    midHz: 783.99,
    endHz: 1046.50,
    harmonicHz: 1567.98,
    durationMs: 250,
    amplitude: 0.23,
    impact: FerrisSoundImpact.celebration,
  ),
  pocketEvolutionFanfare(
    wireName: 'pocket_evolution_fanfare',
    startHz: 392.00,
    midHz: 587.33,
    endHz: 1174.66,
    harmonicHz: 880.00,
    durationMs: 290,
    amplitude: 0.24,
    impact: FerrisSoundImpact.celebration,
  ),
  pocketHealChime(
    wireName: 'pocket_heal_chime',
    startHz: 493.88,
    midHz: 415.30,
    endHz: 659.25,
    harmonicHz: 987.77,
    durationMs: 210,
    amplitude: 0.20,
    impact: FerrisSoundImpact.interactive,
  ),
  pocketGymVictory(
    wireName: 'pocket_gym_victory',
    startHz: 523.25,
    midHz: 659.25,
    endHz: 1318.51,
    harmonicHz: 1046.50,
    durationMs: 310,
    amplitude: 0.24,
    impact: FerrisSoundImpact.celebration,
  ),
  arcadeComboChime(
    wireName: 'arcade_combo_chime',
    startHz: 523.25,
    midHz: 659.25,
    endHz: 783.99,
    harmonicHz: 1046.50,
    durationMs: 140,
    amplitude: 0.20,
    impact: FerrisSoundImpact.interactive,
  ),
  arcadeParryBlast(
    wireName: 'arcade_parry_blast',
    startHz: 784.00,
    midHz: 1046.50,
    endHz: 1318.51,
    harmonicHz: 1567.98,
    durationMs: 180,
    amplitude: 0.22,
    impact: FerrisSoundImpact.celebration,
  ),
  covePacketCash(
    wireName: 'cove_packet_cash',
    startHz: 659.25,
    midHz: 880.00,
    endHz: 1318.51,
    harmonicHz: 1760.00,
    durationMs: 160,
    amplitude: 0.20,
    impact: FerrisSoundImpact.interactive,
  ),
  pocketCritCrunch(
    wireName: 'pocket_crit_crunch',
    startHz: 280.00,
    midHz: 520.00,
    endHz: 1040.00,
    harmonicHz: 1200.00,
    durationMs: 160,
    amplitude: 0.23,
    impact: FerrisSoundImpact.celebration,
  ),
  pocketPodWobble(
    wireName: 'pocket_pod_wobble',
    startHz: 440.00,
    midHz: 330.00,
    endHz: 440.00,
    harmonicHz: 880.00,
    durationMs: 90,
    amplitude: 0.18,
    impact: FerrisSoundImpact.interactive,
  ),
  pocketErrorThud(
    wireName: 'pocket_error_thud',
    startHz: 180.00,
    midHz: 120.00,
    endHz: 80.00,
    harmonicHz: 90.00,
    durationMs: 140,
    amplitude: 0.22,
    impact: FerrisSoundImpact.interactive,
  );

  final String wireName;
  final double startHz;
  final double? midHz;
  final double endHz;
  final double harmonicHz;
  final int durationMs;
  final double amplitude;

  /// Default rate-limit and haptic policy for this cue.
  final FerrisSoundImpact impact;

  const FerrisSoundCue({
    required this.wireName,
    required this.startHz,
    this.midHz,
    required this.endHz,
    required this.harmonicHz,
    required this.durationMs,
    required this.amplitude,
    required this.impact,
  });
}

/// Pure-Dart procedural PCM WAV synthesizer and gentle sound effect player
/// for Ferris's Lagoon Sanctuary.
final class FerrisSoundEffectsService {
  FerrisSoundEffectsService._();

  static final FerrisSoundEffectsService instance =
      FerrisSoundEffectsService._();

  static const int _sampleRate = 22050;

  /// Absolute floor between any two cues, so nothing can flood the mixer.
  static const int _globalFloorMs = 70;

  /// Minimum gap between two vibrations, independent of the audio rate limit.
  /// Without this the device buzzes continuously during fast tapping.
  static const int _hapticFloorMs = 420;

  final Stopwatch _monotonicClock = Stopwatch()..start();
  final Map<FerrisSoundCue, Uint8List> _wavCache =
      <FerrisSoundCue, Uint8List>{};
  final Map<FerrisSoundCue, int> _lastPlayedMsByCue = <FerrisSoundCue, int>{};

  int? _lastPlayedMs;
  int? _lastHapticMs;
  FerrisSoundCue? _lastPlayedCue;
  int _playedCueCount = 0;

  FerrisSoundCue? get lastPlayedCue => _lastPlayedCue;
  int get playedCueCount => _playedCueCount;

  @visibleForTesting
  void resetStatsForTest() {
    _lastPlayedCue = null;
    _playedCueCount = 0;
    _lastPlayedMs = null;
    _lastHapticMs = null;
    _lastPlayedMsByCue.clear();
  }

  /// Generates a valid 16-bit mono 22.05 kHz RIFF WAVE byte buffer for [cue].
  Uint8List synthesizeWavBytes(FerrisSoundCue cue) {
    final Uint8List? cached = _wavCache[cue];
    if (cached != null) return cached;

    final int numSamples = ((_sampleRate * cue.durationMs) ~/ 1000).clamp(
      64,
      _sampleRate,
    );
    final int dataByteLength = numSamples * 2;
    final ByteData buffer = ByteData(44 + dataByteLength);

    // RIFF header
    const List<int> riff = <int>[0x52, 0x49, 0x46, 0x46]; // "RIFF"
    const List<int> wave = <int>[0x57, 0x41, 0x56, 0x45]; // "WAVE"
    const List<int> fmt = <int>[0x66, 0x6D, 0x74, 0x20]; // "fmt "
    const List<int> data = <int>[0x64, 0x61, 0x74, 0x61]; // "data"

    for (int i = 0; i < 4; i++) {
      buffer.setUint8(i, riff[i]);
      buffer.setUint8(8 + i, wave[i]);
      buffer.setUint8(12 + i, fmt[i]);
      buffer.setUint8(36 + i, data[i]);
    }
    buffer.setUint32(4, 36 + dataByteLength, Endian.little);
    buffer.setUint32(16, 16, Endian.little); // PCM chunk size
    buffer.setUint16(20, 1, Endian.little); // AudioFormat = 1 (PCM)
    buffer.setUint16(22, 1, Endian.little); // NumChannels = 1 (Mono)
    buffer.setUint32(24, _sampleRate, Endian.little);
    buffer.setUint32(28, _sampleRate * 2, Endian.little); // ByteRate
    buffer.setUint16(32, 2, Endian.little); // BlockAlign
    buffer.setUint16(34, 16, Endian.little); // BitsPerSample = 16
    buffer.setUint32(40, dataByteLength, Endian.little);

    double phase1 = 0.0;
    double phase2 = 0.0;
    final double? mid = cue.midHz;
    for (int i = 0; i < numSamples; i++) {
      final double progress = i / numSamples;
      // Smooth attack (first 10%) + warm exponential decay
      final double attack = (progress / 0.10).clamp(0.0, 1.0);
      final double decay = math.exp(-3.1 * progress);
      final double envelope = attack * decay * cue.amplitude;

      final double instantHz;
      if (mid != null) {
        // 3-note stepped chiptune arpeggio for Pocket Crabs RPG actions
        instantHz =
            progress < 0.33 ? cue.startHz : (progress < 0.66 ? mid : cue.endHz);
      } else {
        instantHz =
            cue.startHz + (cue.endHz - cue.startHz) * math.pow(progress, 0.85);
      }
      phase1 += (2.0 * math.pi * instantHz) / _sampleRate;
      phase2 += (2.0 * math.pi * cue.harmonicHz) / _sampleRate;

      final double fundamental = math.sin(phase1);
      final double chiptuneThird =
          mid != null ? 0.16 * math.sin(phase1 * 3.0) : 0.0;
      final double rawWave =
          0.68 * fundamental + 0.24 * math.sin(phase2) + chiptuneThird;
      final int pcm16 = (rawWave * envelope * 32767.0).round().clamp(
            -32768,
            32767,
          );
      buffer.setInt16(44 + i * 2, pcm16, Endian.little);
    }

    final Uint8List wavBytes = buffer.buffer.asUint8List();
    _wavCache[cue] = wavBytes;
    return wavBytes;
  }

  /// Plays a gentle synthesized underwater sound cue if [enabled] is true.
  ///
  /// [impactOverride] lets a call site promote a normally ambient timbre to a
  /// direct-touch response — e.g. the pearl chime is background chatter when
  /// the foundry refines a token, but a deliberate tap on a clam should feel
  /// immediate.
  void play(
    FerrisSoundCue cue, {
    required bool enabled,
    required bool isTestEnvironment,
    FerrisSoundImpact? impactOverride,
  }) {
    if (!enabled) return;

    final FerrisSoundImpact impact = impactOverride ?? cue.impact;
    final int nowMs = _monotonicClock.elapsedMilliseconds;

    if (!isTestEnvironment && !_passesRateLimit(cue, impact, nowMs)) {
      return;
    }

    _lastPlayedMs = nowMs;
    _lastPlayedMsByCue[cue] = nowMs;
    _lastPlayedCue = cue;
    _playedCueCount += 1;

    // Synthesize & cache WAV buffer (fast, <1ms, also verifies PCM generator in tests)
    final Uint8List wavBytes = synthesizeWavBytes(cue);

    if (isTestEnvironment) {
      return;
    }

    _emitHaptic(impact.hapticStrength, nowMs);

    FerrisPlatformSoundPlayer.playWav(
      wireName: cue.wireName,
      wavBytes: wavBytes,
      isInteractive: impact != FerrisSoundImpact.ambient,
    );
  }

  /// Exposes monotonic throttle evaluation for deterministic Gate R testing.
  @visibleForTesting
  bool checkRateLimitAtMonotonicMs({
    required FerrisSoundCue cue,
    required int nowMs,
    FerrisSoundImpact? impactOverride,
    bool recordPlay = false,
  }) {
    final FerrisSoundImpact impact = impactOverride ?? cue.impact;
    final bool allowed = _passesRateLimit(cue, impact, nowMs);
    if (allowed && recordPlay) {
      _lastPlayedMs = nowMs;
      _lastPlayedMsByCue[cue] = nowMs;
    }
    return allowed;
  }

  bool _passesRateLimit(
    FerrisSoundCue cue,
    FerrisSoundImpact impact,
    int nowMs,
  ) {
    if (_lastPlayedMs != null && (nowMs - _lastPlayedMs!) < _globalFloorMs) {
      return false;
    }
    final int? lastForCue = _lastPlayedMsByCue[cue];
    if (lastForCue == null) {
      return true;
    }
    return (nowMs - lastForCue) >= impact.minIntervalMs;
  }

  void _emitHaptic(FerrisHapticStrength strength, int nowMs) {
    if (strength == FerrisHapticStrength.none) return;
    if (_lastHapticMs != null && (nowMs - _lastHapticMs!) < _hapticFloorMs) {
      return;
    }
    _lastHapticMs = nowMs;

    try {
      switch (strength) {
        case FerrisHapticStrength.none:
          return;
        case FerrisHapticStrength.selection:
          HapticFeedback.selectionClick();
        case FerrisHapticStrength.medium:
          HapticFeedback.mediumImpact();
      }
    } on Object catch (err) {
      debugPrint('[FerrisSoundEffectsService] haptic unavailable: $err');
    }
  }
}
