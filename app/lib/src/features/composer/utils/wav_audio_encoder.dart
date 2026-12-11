import 'dart:math' as math;
import 'dart:typed_data';

/// Encodes raw PCM samples into standard 16-bit PCM RIFF WAV audio buffers.
abstract final class WavAudioEncoder {
  const WavAudioEncoder._();

  /// Standard mono ASR / multimodal speech sample rate in Hz (`16 kHz`).
  static const int defaultSampleRateHz = 16000;

  /// Standard mono channel count.
  static const int monoChannels = 1;

  /// Byte size of the canonical PCM RIFF/WAVE header.
  static const int pcm16HeaderBytes = 44;

  static const int _riffHeaderOverheadBytes = 36;
  static const int _fmtSubchunkSize = 16;
  static const int _pcmAudioFormat = 1;
  static const int _pcm16BitsPerSample = 16;
  static const int _pcm16BytesPerSample = 2;
  static const int _pcm16Min = -32768;
  static const int _pcm16Max = 32767;
  static const double _pcm16NegativeScale = 32768.0;
  static const double _pcm16PositiveScale = 32767.0;
  static const double _downsampleBinEpsilon = 1e-9;

  static const List<int> _riffTag = <int>[0x52, 0x49, 0x46, 0x46]; // "RIFF"
  static const List<int> _waveFmtTag = <int>[
    0x57,
    0x41,
    0x56,
    0x45,
    0x66,
    0x6D,
    0x74,
    0x20,
  ]; // "WAVEfmt "
  static const List<int> _dataTag = <int>[0x64, 0x61, 0x74, 0x61]; // "data"

  /// Mixes one or more equal-length float32 PCM [channels] down to a single mono buffer.
  static Float32List mixChannelsToMono(List<Float32List> channels) {
    if (channels.isEmpty) {
      return Float32List(0);
    }
    if (channels.length == 1) {
      return channels.first;
    }
    int minLen = channels.first.length;
    for (int ch = 1; ch < channels.length; ch++) {
      if (channels[ch].length < minLen) {
        minLen = channels[ch].length;
      }
    }
    final Float32List mono = Float32List(minLen);
    final double invChannels = 1.0 / channels.length;
    for (int i = 0; i < minLen; i++) {
      double acc = 0.0;
      for (int ch = 0; ch < channels.length; ch++) {
        final double sample = channels[ch][i];
        if (sample.isFinite) {
          acc += sample;
        }
      }
      mono[i] = acc * invChannels;
    }
    return mono;
  }

  /// Resamples mono IEEE-754 float32 PCM [samples] (nominally in `[-1.0, 1.0]`)
  /// from [sourceSampleRate] to [targetSampleRate] (default 16 kHz) and encodes
  /// a standard 16-bit signed little-endian mono RIFF/WAVE container.
  static Uint8List encodeFloat32MonoResampledToWav(
    Float32List samples, {
    required int sourceSampleRate,
    int targetSampleRate = defaultSampleRateHz,
  }) {
    if (sourceSampleRate <= 0) {
      throw ArgumentError.value(
        sourceSampleRate,
        'sourceSampleRate',
        'Source sample rate must be positive',
      );
    }
    if (targetSampleRate <= 0) {
      throw ArgumentError.value(
        targetSampleRate,
        'targetSampleRate',
        'Target sample rate must be positive',
      );
    }
    if (samples.isEmpty) {
      return encodePcm16Wav(
        samples: const <int>[],
        sampleRate: targetSampleRate,
        numChannels: monoChannels,
      );
    }
    if (sourceSampleRate == targetSampleRate) {
      final Int16List direct = Int16List(samples.length);
      for (int i = 0; i < samples.length; i++) {
        direct[i] = _floatSampleToPcm16(samples[i]);
      }
      return encodePcm16Wav(
        samples: direct,
        sampleRate: targetSampleRate,
        numChannels: monoChannels,
      );
    }

    final int srcLen = samples.length;
    final int outLen = math.max(
      1,
      ((srcLen * targetSampleRate) / sourceSampleRate).round(),
    );
    final double ratio = sourceSampleRate / targetSampleRate;
    final Int16List resampled = Int16List(outLen);

    if (sourceSampleRate > targetSampleRate) {
      for (int i = 0; i < outLen; i++) {
        final double binStart = i * ratio;
        final double binEnd = math.min((i + 1) * ratio, srcLen.toDouble());
        final int firstIdx = binStart.floor().clamp(0, srcLen - 1);
        final int lastIdx = (binEnd - _downsampleBinEpsilon)
            .floor()
            .clamp(firstIdx, srcLen - 1);
        double weightedSum = 0.0;
        double weightTotal = 0.0;
        for (int j = firstIdx; j <= lastIdx; j++) {
          final double wStart = math.max(binStart, j.toDouble());
          final double wEnd = math.min(binEnd, (j + 1).toDouble());
          final double weight = wEnd - wStart;
          if (weight > 0.0) {
            final double v = samples[j];
            weightedSum += (v.isFinite ? v : 0.0) * weight;
            weightTotal += weight;
          }
        }
        final double averaged =
            weightTotal > 0.0 ? weightedSum / weightTotal : 0.0;
        resampled[i] = _floatSampleToPcm16(averaged);
      }
    } else {
      for (int i = 0; i < outLen; i++) {
        final double srcPos = i * ratio;
        final int idx0 = srcPos.floor().clamp(0, srcLen - 1);
        final int idx1 = math.min(idx0 + 1, srcLen - 1);
        final double frac = srcPos - idx0;
        final double s0 = samples[idx0].isFinite ? samples[idx0] : 0.0;
        final double s1 = samples[idx1].isFinite ? samples[idx1] : 0.0;
        resampled[i] = _floatSampleToPcm16(s0 + (s1 - s0) * frac);
      }
    }

    return encodePcm16Wav(
      samples: resampled,
      sampleRate: targetSampleRate,
      numChannels: monoChannels,
    );
  }

  static int _floatSampleToPcm16(double sample) {
    if (!sample.isFinite) {
      return 0;
    }
    final double clamped = sample.clamp(-1.0, 1.0);
    final double scaled = clamped < 0.0
        ? clamped * _pcm16NegativeScale
        : clamped * _pcm16PositiveScale;
    return scaled.round().clamp(_pcm16Min, _pcm16Max);
  }

  /// Encodes interleaved 16-bit signed PCM [samples] into a standard RIFF WAV container.
  static Uint8List encodePcm16Wav({
    required List<int> samples,
    int sampleRate = defaultSampleRateHz,
    int numChannels = monoChannels,
  }) {
    if (sampleRate <= 0) {
      throw ArgumentError.value(
        sampleRate,
        'sampleRate',
        'Sample rate must be positive',
      );
    }
    if (numChannels <= 0) {
      throw ArgumentError.value(
        numChannels,
        'numChannels',
        'Channel count must be positive',
      );
    }
    final int numSamples = samples.length;
    if (numChannels > 1 && numSamples % numChannels != 0) {
      throw ArgumentError.value(
        numSamples,
        'samples.length',
        'Interleaved sample count ($numSamples) must be divisible by numChannels ($numChannels)',
      );
    }
    final int blockAlign = _pcm16BytesPerSample * numChannels;
    final int dataBytes = numSamples * _pcm16BytesPerSample;
    final ByteData buffer = ByteData(pcm16HeaderBytes + dataBytes);

    // RIFF chunk descriptor
    for (int i = 0; i < 4; i++) {
      buffer.setUint8(i, _riffTag[i]);
    }
    buffer.setUint32(4, _riffHeaderOverheadBytes + dataBytes, Endian.little);

    // WAVE and fmt sub-chunks
    for (int i = 0; i < 8; i++) {
      buffer.setUint8(8 + i, _waveFmtTag[i]);
    }
    buffer.setUint32(16, _fmtSubchunkSize, Endian.little);
    buffer.setUint16(20, _pcmAudioFormat, Endian.little);
    buffer.setUint16(22, numChannels, Endian.little);
    buffer.setUint32(24, sampleRate, Endian.little);
    buffer.setUint32(28, sampleRate * blockAlign, Endian.little);
    buffer.setUint16(32, blockAlign, Endian.little);
    buffer.setUint16(34, _pcm16BitsPerSample, Endian.little);

    // data sub-chunk
    for (int i = 0; i < 4; i++) {
      buffer.setUint8(36 + i, _dataTag[i]);
    }
    buffer.setUint32(40, dataBytes, Endian.little);

    for (int i = 0; i < numSamples; i++) {
      final int sample = samples[i].clamp(_pcm16Min, _pcm16Max);
      buffer.setInt16(
        pcm16HeaderBytes + i * _pcm16BytesPerSample,
        sample,
        Endian.little,
      );
    }

    return buffer.buffer.asUint8List();
  }

  /// Synthesizes a deterministic 16-bit PCM test audio recording based on [transcriptSeed].
  static Uint8List synthesizeFromTranscript(
    String transcriptSeed, {
    int sampleRate = defaultSampleRateHz,
  }) {
    final List<int> units = transcriptSeed.codeUnits;
    final int numSamples = (units.length.clamp(1, 64)) * 160;
    final samples = List<int>.generate(numSamples, (i) {
      final int code = units[i % units.length];
      return (((i * (180 + (code % 97))) % 6000) - 3000);
    });
    return encodePcm16Wav(
      samples: samples,
      sampleRate: sampleRate,
      numChannels: monoChannels,
    );
  }
}
