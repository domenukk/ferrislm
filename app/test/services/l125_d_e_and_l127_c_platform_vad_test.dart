import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:ferrislm_app/src/core/platform/desktop_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/ios_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_io.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List _buildSinePcm16Le({
  required int sampleRateHz,
  required int durationMs,
  required double frequencyHz,
  required double amplitude,
}) {
  final int numSamples = (sampleRateHz * durationMs) ~/ 1000;
  final ByteData byteData = ByteData(numSamples * 2);
  for (int i = 0; i < numSamples; i++) {
    final double t = i / sampleRateHz;
    final int sample =
        (amplitude * 32767.0 * math.sin(2.0 * math.pi * frequencyHz * t))
            .round()
            .clamp(-32768, 32767);
    byteData.setInt16(i * 2, sample, Endian.little);
  }
  return byteData.buffer.asUint8List();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L125.D.1: Hardware Probe & iOS/Desktop Lifecycle', () {
    test(
      'DefaultPlatformDetector and FrbChatEventFfi.probeHardware return real probed RAM (> 0) and compute isIosRam6GbCeiling accurately',
      () {
        const DefaultPlatformDetector hostDetector = DefaultPlatformDetector();
        final int memoryBytes = hostDetector.getDeviceMemoryBytes();
        expect(memoryBytes, greaterThan(0));
        expect(hostDetector.totalRamMb, greaterThan(0));
        expect(hostDetector.availableRamMb, greaterThan(0));

        final HardwareProbeResult probe = FrbChatEventFfi.probeHardware();
        expect(probe.totalRamMb, greaterThan(0));
        expect(probe.availableRamMb, greaterThan(0));
        expect(probe.availableVramMib, greaterThanOrEqualTo(0));
        expect(probe.gpuOrNpuName, isNotEmpty);

        const DefaultPlatformDetector ios6GbDetector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.ios,
          memoryOverrideBytes: kIosMemoryBudgetCeilingBytes, // 6144 MiB
        );
        expect(ios6GbDetector.isIosRam6GbCeiling, isTrue);

        final IosLifecycleHandler ios6GbHandler = IosLifecycleHandler(
          detector: ios6GbDetector,
        );
        final IosMemoryAssessment assessment6Gb = ios6GbHandler.assessMemory();
        expect(assessment6Gb.totalRamMb, equals(6144));
        expect(assessment6Gb.isIosRam6GbCeiling, isTrue);
        expect(ios6GbHandler.isIosRam6GbCeiling, isTrue);
        expect(assessment6Gb.isConstrained, isTrue);
        expect(assessment6Gb.shouldDefaultToRemote, isTrue);

        const DefaultPlatformDetector ios8GbDetector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.ios,
          memoryOverrideBytes: 8589934592, // 8192 MiB
        );
        expect(ios8GbDetector.isIosRam6GbCeiling, isFalse);

        final IosLifecycleHandler ios8GbHandler = IosLifecycleHandler(
          detector: ios8GbDetector,
        );
        final IosMemoryAssessment assessment8Gb = ios8GbHandler.assessMemory();
        expect(assessment8Gb.totalRamMb, equals(8192));
        expect(assessment8Gb.isIosRam6GbCeiling, isFalse);
        expect(ios8GbHandler.isIosRam6GbCeiling, isFalse);
        expect(assessment8Gb.isConstrained, isFalse);
      },
    );

    test(
      'IosLifecycleHandler invokes onSuspendGpuDrain and onBackgroundCheckpoint on background transition',
      () async {
        final List<String> order = <String>[];
        final IosLifecycleHandler handler = IosLifecycleHandler(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.ios,
          ),
          onSuspendGpuDrain: () async {
            order.add('gpu_drain');
          },
          onBackgroundCheckpoint: () async {
            order.add('checkpoint');
          },
        );

        await handler.didEnterBackground(
          onFinishToken: () async {
            order.add('finish_token');
          },
          onStopGpu: () {
            order.add('stop_gpu');
          },
        );

        expect(
          order,
          equals(<String>[
            'finish_token',
            'gpu_drain',
            'checkpoint',
            'stop_gpu',
          ]),
        );
        expect(handler.state, equals(IosExecutionState.paused));
      },
    );

    test(
      'DesktopLifecycleManager.shutdown() invokes registered flush callbacks before stopping',
      () async {
        final List<String> events = <String>[];
        final DesktopLifecycleManager manager = DesktopLifecycleManager(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.linux,
            vulkanStatusOverride: VulkanSupportStatus.supported,
          ),
          onFlushState: () async {
            events.add('constructor_flush');
          },
        );

        manager.registerFlushCallback(() async {
          events.add('registered_flush_1');
        });
        manager.addShutdownCallback(() {
          events.add('registered_flush_2');
        });

        final bool initialized = await manager.initializeLocalBackend();
        expect(initialized, isTrue);
        expect(manager.state, equals(LocalBackendState.ready));

        await manager.shutdown(
          onFlushState: () async {
            events.add('shutdown_arg_flush');
          },
        );

        expect(manager.state, equals(LocalBackendState.stopped));
        expect(
          events,
          equals(<String>[
            'constructor_flush',
            'registered_flush_1',
            'registered_flush_2',
            'shutdown_arg_flush',
          ]),
        );
      },
    );
  });

  group('L127.C.1: AcousticVadDetector, Barge-In, & Silence Endpointing', () {
    tearDown(() {
      VoiceDictationService.debugSimulatedTranscript = null;
      VoiceDictationService.debugSimulatedAudioAttachment = null;
      IoVoiceDictationService.onGlobalBargeInDetected = null;
      IoVoiceDictationService.onGlobalSilenceEndpoint = null;
    });

    test(
      'AcousticVadDetector detects speech onset, triggers onBargeInDetected on >= 2 voice frames during TTS, and triggers silence endpointing after silenceThresholdMs',
      () {
        int onsetCount = 0;
        int bargeInCount = 0;
        int endpointCount = 0;

        final AcousticVadDetector vad = AcousticVadDetector(
          sampleRateHz: 16000,
          speechThresholdDb: -38.0,
          bargeInThresholdDb: -32.0,
          silenceThresholdMs: 1200,
          bargeInMinConsecutiveFrames: 2,
          isTtsPlaybackActive: true,
          onSpeechOnset: () => onsetCount++,
          onBargeInDetected: () => bargeInCount++,
          onSilenceEndpoint: () => endpointCount++,
        );

        final Uint8List voiceFrame100ms = _buildSinePcm16Le(
          sampleRateHz: 16000,
          durationMs: 100,
          frequencyHz: 440.0,
          amplitude: 0.25, // ~ -15 dBFS
        );
        final Uint8List silenceFrame400ms = Uint8List(16000 * 2 * 400 ~/ 1000);

        // Frame 1 of speech: speech onset detected, but only 1 barge-in frame so far (< 2).
        final VadFrameMetrics m1 = vad.processPcm16Bytes(
          voiceFrame100ms,
          frameDurationMs: 100,
        );
        expect(m1.isSpeech, isTrue);
        expect(m1.speechOnsetDetected, isTrue);
        expect(vad.hasDetectedSpeech, isTrue);
        expect(onsetCount, equals(1));
        expect(m1.bargeInTriggered, isFalse);
        expect(bargeInCount, equals(0));

        // Frame 2 of speech during TTS: reaches 2 consecutive frames above bargeInThresholdDb -> triggers barge-in!
        final VadFrameMetrics m2 = vad.processPcm16Bytes(
          voiceFrame100ms,
          frameDurationMs: 100,
        );
        expect(m2.isSpeech, isTrue);
        expect(m2.bargeInTriggered, isTrue);
        expect(vad.bargeInDetected, isTrue);
        expect(bargeInCount, equals(1));

        // Trailing silence frames: 2 x 400ms = 800ms (< 1200ms threshold)
        final VadFrameMetrics s1 = vad.processPcm16Bytes(
          silenceFrame400ms,
          frameDurationMs: 400,
        );
        expect(s1.isSpeech, isFalse);
        expect(s1.silenceEndpointReached, isFalse);
        expect(vad.accumulatedSilenceMs, equals(400));

        final VadFrameMetrics s2 = vad.processPcm16Bytes(
          silenceFrame400ms,
          frameDurationMs: 400,
        );
        expect(s2.silenceEndpointReached, isFalse);
        expect(vad.accumulatedSilenceMs, equals(800));
        expect(endpointCount, equals(0));

        // 3rd 400ms silence frame reaches 1200ms -> triggers silence endpointing!
        final VadFrameMetrics s3 = vad.processPcm16Bytes(
          silenceFrame400ms,
          frameDurationMs: 400,
        );
        expect(s3.silenceEndpointReached, isTrue);
        expect(vad.isEndpointReached, isTrue);
        expect(vad.accumulatedSilenceMs, equals(1200));
        expect(endpointCount, equals(1));
      },
    );

    test(
      'IoVoiceDictationService feeds live PCM frames through AcousticVadDetector and auto-stops on silence endpoint',
      () async {
        VoiceDictationService.debugSimulatedTranscript = 'Barge in test prompt';
        VoiceDictationService.debugSimulatedAudioAttachment =
            FileIngestionHelper.createAudioAttachment(
          filename: 'barge_in.wav',
          audioBytes: Uint8List.fromList(List<int>.generate(32, (int i) => i)),
        );

        int bargeInCalls = 0;
        int silenceEndpointCalls = 0;
        final IoVoiceDictationService service = IoVoiceDictationService(
          vadDetector: AcousticVadDetector(
            silenceThresholdMs: 600,
            isTtsPlaybackActive: true,
          ),
          onBargeInDetected: () => bargeInCalls++,
          onSilenceEndpoint: () => silenceEndpointCalls++,
        );

        final List<String> transcripts = <String>[];
        final List<AttachmentItem> clips = <AttachmentItem>[];

        await service.startRecording(
          onTranscriptDelta: transcripts.add,
          onAudioClipRecorded: clips.add,
        );

        final Uint8List voiceFrame = _buildSinePcm16Le(
          sampleRateHz: 16000,
          durationMs: 100,
          frequencyHz: 300.0,
          amplitude: 0.3,
        );
        final Uint8List silenceFrame300ms = Uint8List(16000 * 2 * 300 ~/ 1000);

        await service.ingestPcm16Frame(voiceFrame, frameDurationMs: 100);
        await service.ingestPcm16Frame(voiceFrame, frameDurationMs: 100);
        expect(bargeInCalls, equals(1));
        expect(transcripts, isEmpty);

        await service.ingestPcm16Frame(silenceFrame300ms, frameDurationMs: 300);
        expect(silenceEndpointCalls, equals(0));

        await service.ingestPcm16Frame(silenceFrame300ms, frameDurationMs: 300);
        expect(silenceEndpointCalls, equals(1));
        expect(transcripts, equals(<String>['Barge in test prompt']));
        expect(clips, hasLength(1));
      },
    );
  });
}
