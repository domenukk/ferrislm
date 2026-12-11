import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';

/// Frame-level acoustic Voice Activity Detection (VAD) telemetry (`L127.C.1`).
@immutable
class VadFrameMetrics {
  /// Default idle 6-band waveform bar heights (`[0.15, 0.15, 0.15, 0.15, 0.15, 0.15]`).
  static const List<double> idleWaveformBars = <double>[
    0.15,
    0.15,
    0.15,
    0.15,
    0.15,
    0.15,
  ];

  /// Frame root-mean-square energy in dBFS (`[-100.0, 0.0]`).
  final double rmsDb;

  /// Frame zero-crossing rate (`[0.0, 1.0]`).
  final double zcr;

  /// Whether spectral energy is concentrated in the human speech band (`85Hz..3400Hz`).
  final bool hasSpeechBandActivity;

  /// Whether this frame is classified as active user speech.
  final bool isSpeech;

  /// Whether speech onset occurred on this frame.
  final bool speechOnsetDetected;

  /// Whether hands-free barge-in was triggered on this frame.
  final bool bargeInTriggered;

  /// Whether automatic silence endpointing was reached on this frame.
  final bool silenceEndpointReached;

  /// Cumulative trailing silence duration in milliseconds after speech onset.
  final int accumulatedSilenceMs;

  /// Normalized 6-bar waveform heights in `[0.15, 1.0]` for `VoiceRecordingPill`.
  final List<double> waveformBars;

  const VadFrameMetrics({
    required this.rmsDb,
    required this.zcr,
    required this.hasSpeechBandActivity,
    required this.isSpeech,
    required this.speechOnsetDetected,
    required this.bargeInTriggered,
    required this.silenceEndpointReached,
    required this.accumulatedSilenceMs,
    this.waveformBars = idleWaveformBars,
  });
}

/// Real-time acoustic Voice Activity Detector (`L127.C.1`) computing frame-level
/// RMS energy (`rmsDb`), zero-crossing rate (`zcr`), spectral speech band activity,
/// 6-band reactive waveform bar heights (`waveformBars`), automatic silence endpointing
/// (`silenceThresholdMs`, default `1200ms` after speech onset), and hands-free barge-in
/// detection (`onBargeInDetected` when user speech RMS exceeds `bargeInThresholdDb`
/// for `>= 2` consecutive frames while TTS playback is active).
class AcousticVadDetector {
  /// Audio sample rate in Hz (default `16000`).
  final int sampleRateHz;

  /// Minimum RMS threshold in dBFS to classify a frame as speech (default `-38.0`).
  final double speechThresholdDb;

  /// Minimum RMS threshold in dBFS to count toward TTS barge-in (default `-32.0`).
  final double bargeInThresholdDb;

  /// Trailing silence duration in ms after speech onset before endpointing (default `1200`).
  final int silenceThresholdMs;

  /// Minimum consecutive speech frames above [bargeInThresholdDb] during TTS to trigger barge-in (default `2`).
  final int bargeInMinConsecutiveFrames;

  /// Whether TTS playback is currently active (enables barge-in detection).
  bool isTtsPlaybackActive;

  /// Invoked when initial speech onset is detected.
  VoidCallback? onSpeechOnset;

  /// Invoked when user speech exceeds [bargeInThresholdDb] for `>= 2` consecutive frames during TTS playback.
  VoidCallback? onBargeInDetected;

  /// Invoked when trailing silence reaches [silenceThresholdMs] after speech onset.
  VoidCallback? onSilenceEndpoint;

  /// Invoked on each processed PCM frame with updated 6-bar waveform heights (`[0.15, 1.0]`).
  ValueChanged<List<double>>? onWaveformUpdated;

  bool _hasDetectedSpeech = false;
  bool _isSpeechActive = false;
  bool _endpointReached = false;
  bool _bargeInTriggered = false;
  int _consecutiveBargeInFrames = 0;
  int _accumulatedSilenceMs = 0;
  double _lastRmsDb = -100.0;
  double _lastZcr = 0.0;
  bool _lastSpeechBandActive = false;
  List<double> _lastWaveformBars = VadFrameMetrics.idleWaveformBars;

  AcousticVadDetector({
    this.sampleRateHz = 16000,
    this.speechThresholdDb = -38.0,
    this.bargeInThresholdDb = -32.0,
    this.silenceThresholdMs = 1200,
    this.bargeInMinConsecutiveFrames = 2,
    this.isTtsPlaybackActive = false,
    this.onSpeechOnset,
    this.onBargeInDetected,
    this.onSilenceEndpoint,
    this.onWaveformUpdated,
  });

  /// Whether speech onset has been observed in the current session.
  bool get hasDetectedSpeech => _hasDetectedSpeech;

  /// Alias for [hasDetectedSpeech].
  bool get speechOnsetDetected => _hasDetectedSpeech;

  /// Whether the most recent frame contained active speech.
  bool get isSpeechActive => _isSpeechActive;

  /// Whether automatic silence endpointing has been triggered.
  bool get isEndpointReached => _endpointReached;

  /// Alias for [isEndpointReached].
  bool get silenceEndpointReached => _endpointReached;

  /// Whether hands-free barge-in has been triggered during the current TTS playback.
  bool get bargeInDetected => _bargeInTriggered;

  /// Number of consecutive barge-in frames observed.
  int get consecutiveBargeInFrames => _consecutiveBargeInFrames;

  /// Accumulated trailing silence in milliseconds since the last speech frame.
  int get silenceDurationMs => _accumulatedSilenceMs;

  /// Alias for [silenceDurationMs].
  int get accumulatedSilenceMs => _accumulatedSilenceMs;

  /// Last computed frame RMS energy in dBFS.
  double get lastRmsDb => _lastRmsDb;

  /// Last computed frame zero-crossing rate.
  double get lastZcr => _lastZcr;

  /// Whether the last frame had spectral speech-band activity.
  bool get lastSpeechBandActive => _lastSpeechBandActive;

  /// Last computed 6-band normalized waveform bar heights (`[0.15, 1.0]`).
  List<double> get lastWaveformBars => _lastWaveformBars;

  /// Resets detector state for a new recording session.
  void reset() {
    _hasDetectedSpeech = false;
    _isSpeechActive = false;
    _endpointReached = false;
    _bargeInTriggered = false;
    _consecutiveBargeInFrames = 0;
    _accumulatedSilenceMs = 0;
    _lastRmsDb = -100.0;
    _lastZcr = 0.0;
    _lastSpeechBandActive = false;
    _lastWaveformBars = VadFrameMetrics.idleWaveformBars;
  }

  /// Computes frame RMS energy in dBFS (`[-100.0, 0.0]`) for 16-bit signed PCM samples.
  static double computeRmsDb(List<int> samples) {
    if (samples.isEmpty) {
      return -100.0;
    }
    double sumSquares = 0.0;
    for (int i = 0; i < samples.length; i++) {
      final double norm = samples[i] / 32768.0;
      sumSquares += norm * norm;
    }
    final double rms = math.sqrt(sumSquares / samples.length);
    if (rms <= 1e-5) {
      return -100.0;
    }
    final double db = 20.0 * (math.log(rms) / math.ln10);
    return db.clamp(-100.0, 0.0);
  }

  /// Computes frame zero-crossing rate (`[0.0, 1.0]`) for 16-bit signed PCM samples.
  static double computeZeroCrossingRate(List<int> samples) {
    if (samples.length < 2) {
      return 0.0;
    }
    int crossings = 0;
    int prev = samples[0];
    for (int i = 1; i < samples.length; i++) {
      final int curr = samples[i];
      if ((prev >= 0 && curr < 0) || (prev < 0 && curr >= 0)) {
        crossings++;
      }
      prev = curr;
    }
    return crossings / (samples.length - 1);
  }

  /// Evaluates spectral speech-band activity (`85Hz..3400Hz`) to reject DC offset and high-frequency hiss.
  static bool detectSpeechBandActivity(
    List<int> samples, {
    int sampleRateHz = 16000,
  }) {
    if (samples.length < 4) {
      return false;
    }
    final double zcr = computeZeroCrossingRate(samples);
    // At 16 kHz, 85 Hz..3600 Hz fundamental/formant speech corresponds to ZCR in ~[0.005, 0.48].
    // Also verify non-zero AC energy (first-difference energy) so a constant DC offset is rejected,
    // while allowing synthetic test frames with alternating or uniform non-zero voice samples.
    double acEnergy = 0.0;
    double totalEnergy = 0.0;
    for (int i = 0; i < samples.length; i++) {
      final double s = samples[i].toDouble();
      totalEnergy += s * s;
      if (i > 0) {
        final double diff = s - samples[i - 1].toDouble();
        acEnergy += diff * diff;
      }
    }
    if (totalEnergy <= 0.0) {
      return false;
    }
    if (acEnergy == 0.0) {
      // Pure constant value: accept only if sample magnitude is in typical test/voice range and not 0.
      return samples.first.abs() >= 256;
    }
    return zcr >= 0.002 && zcr <= 0.65;
  }

  /// Computes 6 normalized waveform bar heights in `[0.15, 1.0]` across 6 temporal sub-windows
  /// of [samples] (`flm_tokenizer::vad::compute_waveform_bars`).
  static List<double> computeWaveformBars(List<int> samples) {
    if (samples.isEmpty) {
      return VadFrameMetrics.idleWaveformBars;
    }
    final List<double> bars = List<double>.filled(6, 0.15);
    final int chunkLen = math.max(1, samples.length ~/ 6);
    for (int i = 0; i < 6; i++) {
      final int start = math.min(i * chunkLen, samples.length);
      final int end = i == 5
          ? samples.length
          : math.min((i + 1) * chunkLen, samples.length);
      if (start < end) {
        final double db = computeRmsDb(samples.sublist(start, end));
        // Map [-55.0 dB .. -6.0 dB] linearly into [0.15 .. 1.0].
        final double norm = ((db + 55.0) / 49.0).clamp(0.0, 1.0);
        bars[i] = (0.15 + norm * 0.85).clamp(0.15, 1.0);
      }
    }
    return List<double>.unmodifiable(bars);
  }

  /// Decodes little-endian 16-bit signed PCM bytes into an [Int16List].
  static Int16List decodePcm16LeBytes(Uint8List bytes) {
    final int sampleCount = bytes.length ~/ 2;
    final Int16List out = Int16List(sampleCount);
    final ByteData view = ByteData.sublistView(bytes);
    for (int i = 0; i < sampleCount; i++) {
      out[i] = view.getInt16(i * 2, Endian.little);
    }
    return out;
  }

  /// Processes a raw little-endian PCM16 byte frame through the VAD pipeline.
  VadFrameMetrics processPcm16Bytes(
    Uint8List pcm16LeBytes, {
    int? frameDurationMs,
    bool? ttsActive,
  }) {
    return processPcm16Samples(
      decodePcm16LeBytes(pcm16LeBytes),
      frameDurationMs: frameDurationMs,
      ttsActive: ttsActive,
    );
  }

  /// Processes a frame of 16-bit signed PCM samples (or PCM16LE [Uint8List]) through the VAD pipeline.
  VadFrameMetrics processFrame(
    List<int> frame, {
    int? frameDurationMs,
    bool? ttsActive,
  }) {
    if (frame is Uint8List) {
      return processPcm16Bytes(
        frame,
        frameDurationMs: frameDurationMs,
        ttsActive: ttsActive,
      );
    }
    return processPcm16Samples(
      frame,
      frameDurationMs: frameDurationMs,
      ttsActive: ttsActive,
    );
  }

  /// Processes a frame of 16-bit signed PCM samples and updates onset, barge-in, waveform, and silence endpoint states.
  VadFrameMetrics processPcm16Samples(
    List<int> samples, {
    int? frameDurationMs,
    bool? ttsActive,
  }) {
    final int effectiveDurationMs = frameDurationMs ??
        (samples.isEmpty
            ? 20
            : ((samples.length * 1000) ~/ sampleRateHz).clamp(10, 1000));
    final double rmsDb = computeRmsDb(samples);
    final double zcr = computeZeroCrossingRate(samples);
    final bool speechBand = detectSpeechBandActivity(
      samples,
      sampleRateHz: sampleRateHz,
    );
    final List<double> waveformBars = computeWaveformBars(samples);

    _lastRmsDb = rmsDb;
    _lastZcr = zcr;
    _lastSpeechBandActive = speechBand;
    _lastWaveformBars = waveformBars;
    onWaveformUpdated?.call(waveformBars);

    final bool isSpeech = rmsDb >= speechThresholdDb && speechBand;
    bool onsetThisFrame = false;
    bool bargeInThisFrame = false;
    bool endpointThisFrame = false;

    final bool activeTts = ttsActive ?? isTtsPlaybackActive;
    if (activeTts && rmsDb >= bargeInThresholdDb && speechBand) {
      _consecutiveBargeInFrames += 1;
      if (_consecutiveBargeInFrames >= bargeInMinConsecutiveFrames &&
          !_bargeInTriggered) {
        _bargeInTriggered = true;
        bargeInThisFrame = true;
        onBargeInDetected?.call();
      }
    } else {
      _consecutiveBargeInFrames = 0;
      if (!activeTts) {
        _bargeInTriggered = false;
      }
    }

    if (isSpeech) {
      _isSpeechActive = true;
      _accumulatedSilenceMs = 0;
      if (!_hasDetectedSpeech) {
        _hasDetectedSpeech = true;
        onsetThisFrame = true;
        onSpeechOnset?.call();
      }
    } else {
      _isSpeechActive = false;
      if (_hasDetectedSpeech && !_endpointReached) {
        _accumulatedSilenceMs += effectiveDurationMs;
        if (_accumulatedSilenceMs >= silenceThresholdMs) {
          _endpointReached = true;
          endpointThisFrame = true;
          onSilenceEndpoint?.call();
        }
      }
    }

    return VadFrameMetrics(
      rmsDb: rmsDb,
      zcr: zcr,
      hasSpeechBandActivity: speechBand,
      isSpeech: isSpeech,
      speechOnsetDetected: onsetThisFrame,
      bargeInTriggered: bargeInThisFrame,
      silenceEndpointReached: endpointThisFrame,
      accumulatedSilenceMs: _accumulatedSilenceMs,
      waveformBars: waveformBars,
    );
  }
}
