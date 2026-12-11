import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

const String _kVoiceChannelName = 'com.ferrislm.app/voice_dictation';
const String _kAudioOnlyModelId = 'local/l209-audio-only-model';
const String _kTextOnlyModelId = 'local/l209-text-only-model';

class _GrantedMicPermissions implements RuntimePermissionService {
  const _GrantedMicPermissions();

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async =>
      RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: RuntimePermissionSurface.desktopNative,
      );

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) =>
      checkPermission(kind);
}

class _FakeRemoteHttpTransport implements BinaryHttpTransport {
  final Future<HttpResponseData> Function(
    Uri uri,
    Map<String, String>? headers,
    Uint8List bodyBytes,
  )? onPostBytes;
  final Stream<String> Function(
    Uri uri,
    Map<String, String>? headers,
    String? body,
  )? onStreamSse;

  Uri? lastPostUri;
  Map<String, String>? lastPostHeaders;
  String? lastPostBody;
  Uint8List? lastPostBytes;

  _FakeRemoteHttpTransport({
    this.onPostBytes,
    this.onStreamSse,
  });

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    lastPostUri = uri;
    lastPostHeaders = headers;
    lastPostBody = body;
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> postBytes(
    Uri uri, {
    Map<String, String>? headers,
    required Uint8List bodyBytes,
  }) async {
    lastPostUri = uri;
    lastPostHeaders = headers;
    lastPostBytes = bodyBytes;
    if (onPostBytes != null) {
      return onPostBytes!(uri, headers, bodyBytes);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    if (onStreamSse != null) {
      return onStreamSse!(uri, headers, body);
    }
    return const Stream<String>.empty();
  }
}

Uint8List _minimalValidWav16k() => WavAudioEncoder.encodePcm16Wav(
      samples: const <int>[0, 4096, -4096, 8192, -8192, 0],
      sampleRate: WavAudioEncoder.defaultSampleRateHz,
    );

Future<void> _sendPlatformVoiceCallback(
  WidgetTester tester,
  String method,
  Object? arguments,
) async {
  final ByteData encoded = const StandardMethodCodec().encodeMethodCall(
    MethodCall(method, arguments),
  );
  await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
    _kVoiceChannelName,
    encoded,
    (ByteData? _) {},
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    VoiceDictationService.debugSimulatedTranscript = null;
    VoiceDictationService.debugSimulatedAudioAttachment = null;
  });

  group('WavAudioEncoder.encodeFloat32MonoResampledToWav (L209.C)', () {
    test(
      'downsamples 48 kHz sine wave to 16 kHz mono RIFF/WAVE with valid header, duration, and non-silent RMS',
      () {
        const int srcRate = 48000;
        const int dstRate = 16000;
        const double toneHz = 440.0;
        const double amplitude = 0.8;
        final Float32List samples48k = Float32List(srcRate);
        for (int i = 0; i < srcRate; i++) {
          samples48k[i] =
              amplitude * math.sin(2.0 * math.pi * toneHz * i / srcRate);
        }

        final Uint8List wav = WavAudioEncoder.encodeFloat32MonoResampledToWav(
          samples48k,
          sourceSampleRate: srcRate,
          targetSampleRate: dstRate,
        );

        expect(wav.length, equals(44 + dstRate * 2));
        final ByteData view = ByteData.sublistView(wav);
        expect(ascii.decode(wav.sublist(0, 4)), equals('RIFF'));
        expect(view.getUint32(4, Endian.little), equals(36 + dstRate * 2));
        expect(ascii.decode(wav.sublist(8, 16)), equals('WAVEfmt '));
        expect(view.getUint32(16, Endian.little), equals(16));
        expect(view.getUint16(20, Endian.little), equals(1)); // PCM
        expect(view.getUint16(22, Endian.little), equals(1)); // mono
        expect(view.getUint32(24, Endian.little), equals(dstRate));
        expect(view.getUint32(28, Endian.little), equals(dstRate * 2));
        expect(view.getUint16(32, Endian.little), equals(2));
        expect(view.getUint16(34, Endian.little), equals(16));
        expect(ascii.decode(wav.sublist(36, 40)), equals('data'));
        expect(view.getUint32(40, Endian.little), equals(dstRate * 2));

        double sumSq = 0.0;
        for (int i = 0; i < dstRate; i++) {
          final double norm =
              view.getInt16(44 + i * 2, Endian.little) / 32768.0;
          sumSq += norm * norm;
        }
        final double rms = math.sqrt(sumSq / dstRate);
        // Expected RMS for amplitude 0.8 sine wave is 0.8 / sqrt(2) ~= 0.5657.
        expect(rms, greaterThan(0.50));
        expect(rms, lessThan(0.62));
      },
    );

    test(
      'handles fractional 44.1 kHz downsampling, 8 kHz upsampling, clipping bounds, non-finite inputs, and stereo mixdown',
      () {
        const int srcRate44k = 44100;
        final Float32List samples44k = Float32List(srcRate44k);
        for (int i = 0; i < srcRate44k; i++) {
          samples44k[i] =
              0.5 * math.sin(2.0 * math.pi * 300.0 * i / srcRate44k);
        }
        final Uint8List wavFrom44k =
            WavAudioEncoder.encodeFloat32MonoResampledToWav(
          samples44k,
          sourceSampleRate: srcRate44k,
        );
        expect(wavFrom44k.length, equals(44 + 16000 * 2));

        // Upsample 8 kHz -> 16 kHz doubles sample count cleanly.
        final Float32List samples8k = Float32List.fromList(
          const <double>[0.0, 0.5, 1.0, 0.5],
        );
        final Uint8List wavFrom8k =
            WavAudioEncoder.encodeFloat32MonoResampledToWav(
          samples8k,
          sourceSampleRate: 8000,
          targetSampleRate: 16000,
        );
        expect(wavFrom8k.length, equals(44 + 8 * 2));

        // Out-of-range values clamp strictly to [-32768, 32767] and NaN/Inf become 0.
        final Float32List extreme = Float32List.fromList(const <double>[
          2.5,
          -2.5,
          double.nan,
          double.infinity,
          double.negativeInfinity,
        ]);
        final Uint8List wavExtreme =
            WavAudioEncoder.encodeFloat32MonoResampledToWav(
          extreme,
          sourceSampleRate: 16000,
          targetSampleRate: 16000,
        );
        final ByteData view = ByteData.sublistView(wavExtreme);
        expect(view.getInt16(44, Endian.little), equals(32767));
        expect(view.getInt16(46, Endian.little), equals(-32768));
        expect(view.getInt16(48, Endian.little), equals(0));
        expect(view.getInt16(50, Endian.little), equals(0));
        expect(view.getInt16(52, Endian.little), equals(0));

        // Stereo mixdown averages left and right channels cleanly.
        final Float32List mono = WavAudioEncoder.mixChannelsToMono(
          <Float32List>[
            Float32List.fromList(const <double>[0.8, -0.4, 1.0]),
            Float32List.fromList(const <double>[0.2, 0.4, -1.0]),
          ],
        );
        expect(mono[0], closeTo(0.5, 1e-5));
        expect(mono[1], closeTo(0.0, 1e-5));
        expect(mono[2], closeTo(0.0, 1e-5));

        expect(
          () => WavAudioEncoder.encodeFloat32MonoResampledToWav(
            extreme,
            sourceSampleRate: 0,
          ),
          throwsArgumentError,
        );
      },
    );
  });

  group('MultimodalAttachmentSheet & Composer voice regressions (L209.C)', () {
    testWidgets(
      'MultimodalAttachmentSheet forwards supportsNativeAudio: true when active model supportsAudio is true (even when supportsVision is false)',
      (WidgetTester tester) async {
        const MethodChannel voiceChannel = MethodChannel(_kVoiceChannelName);
        final Uint8List recordedWav = _minimalValidWav16k();

        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (MethodCall call) async {
            if (call.method == 'startRecording') {
              return true;
            }
            if (call.method == 'stopRecording') {
              return <String, Object>{
                'transcript': 'Spoken audio prompt',
                'wavBytes': recordedWav,
                'filename': 'voice_recording.wav',
              };
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(voiceChannel, null);
        });

        final MockBackendService backend = MockBackendService(
          seedConversations: false,
          catalogue: <ModelCatalogueEntry>[
            ModelCatalogueEntry(
              id: _kAudioOnlyModelId,
              displayName: 'Audio Only Model',
              runtimeFamily: 'local_weights',
              providerLabel: 'Local',
              appRamOverheadBytes: BigInt.from(1024 * 1024 * 1024),
              sizeTag: '2B',
              hubRepo: null,
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: '/tmp/audio_only.gguf',
              diskUsageBytes: BigInt.from(1024 * 1024 * 1024),
              architecture: 'audio_lm',
              numHiddenLayers: BigInt.from(24),
              quantization: null,
              supportsVision: false,
              supportsAudio: true,
              supportsThinking: false,
              supportsTools: false,
            ),
            ModelCatalogueEntry(
              id: _kTextOnlyModelId,
              displayName: 'Text Only Model',
              runtimeFamily: 'local_weights',
              providerLabel: 'Local',
              appRamOverheadBytes: BigInt.from(1024 * 1024 * 1024),
              sizeTag: '1B',
              hubRepo: null,
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: '/tmp/text_only.gguf',
              diskUsageBytes: BigInt.from(1024 * 1024 * 1024),
              architecture: 'text_lm',
              numHiddenLayers: BigInt.from(16),
              quantization: null,
              supportsVision: false,
              supportsAudio: false,
              supportsThinking: false,
              supportsTools: false,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedMicPermissions()),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(_kAudioOnlyModelId);
        expect(
          container.read(modelManagerProvider).activeModel.supportsVision,
          isFalse,
        );
        expect(
          container.read(modelManagerProvider).activeModel.supportsAudio,
          isTrue,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: MultimodalAttachmentSheet(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder sttTile =
            find.byKey(const ValueKey<String>('attach_stt_dictation_tile'));
        expect(sttTile, findsOneWidget);
        await tester.tap(sttTile);
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).isRecordingVoice, isTrue);

        // Stop recording: since supportsNativeAudio: true was forwarded, WAV is attached directly
        // without injecting STT text or setting isFromSpeechToText = true.
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: false);
        await tester.pumpAndSettle();

        final ComposerState stateAfterAudioModel =
            container.read(composerProvider);
        expect(stateAfterAudioModel.isRecordingVoice, isFalse);
        expect(stateAfterAudioModel.attachments, hasLength(1));
        expect(stateAfterAudioModel.attachments.single.isAudio, isTrue);
        expect(stateAfterAudioModel.isFromMicrophone, isTrue);
        expect(stateAfterAudioModel.isFromSpeechToText, isFalse);
      },
    );

    testWidgets(
      'ComposerNotifier preserves graceful transcript fallback without wavBytes and surfaces lastDiagnosticError in stopVoiceRecordingAndAttachWav',
      (WidgetTester tester) async {
        const MethodChannel voiceChannel = MethodChannel(_kVoiceChannelName);
        String stopTranscript = 'Fallback live transcript with no wav';

        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (MethodCall call) async {
            if (call.method == 'startRecording') {
              return true;
            }
            if (call.method == 'stopRecording') {
              return <String, Object>{
                'transcript': stopTranscript,
                'filename': 'voice_recording.wav',
              };
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(voiceChannel, null);
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedMicPermissions()),
          ],
        );
        addTearDown(container.dispose);

        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);

        // Pre-attach an older unrelated audio clip to ensure graceful fallback checks
        // session-recorded audio rather than blindly treating prior clips as new voice input.
        notifier.addAttachment(
          FileIngestionHelper.createAudioAttachment(
            filename: 'existing_upload.wav',
            audioBytes: _minimalValidWav16k(),
          ),
        );

        await notifier.toggleVoiceRecording(supportsNativeAudio: true);
        await _sendPlatformVoiceCallback(
          tester,
          'onTranscriptDelta',
          stopTranscript,
        );
        await tester.pump();
        await notifier.toggleVoiceRecording(supportsNativeAudio: true);
        await tester.pump();

        final ComposerState fallbackState = container.read(composerProvider);
        expect(fallbackState.isRecordingVoice, isFalse);
        expect(fallbackState.errorMessage, isNull);
        expect(fallbackState.isFromSpeechToText, isTrue);
        expect(fallbackState.isFromMicrophone, isTrue);
        expect(fallbackState.text, equals(stopTranscript));

        // Clear attachments, start recording, stop via stopVoiceRecordingAndAttachWav without wavBytes
        // and without diagnostic -> surfaces generic message.
        notifier.clear();
        stopTranscript = '';
        await notifier.toggleVoiceRecording(supportsNativeAudio: true);
        await notifier.stopVoiceRecordingAndAttachWav(
          supportsNativeAudio: true,
        );
        expect(
          container.read(composerProvider).errorMessage,
          equals(
            'No audio clip captured during voice recording. Check microphone input and try again.',
          ),
        );

        // Now trigger a platform diagnostic error and verify stopVoiceRecordingAndAttachWav
        // surfaces _voiceService.lastDiagnosticError instead of the generic fallback.
        const String diagnosticMsg =
            'Microphone audio recording error: device busy.';
        await notifier.toggleVoiceRecording(supportsNativeAudio: true);
        await _sendPlatformVoiceCallback(tester, 'onError', diagnosticMsg);
        await tester.pump();
        notifier.setVoiceRecordingStateForTest(
          isRecording: true,
          elapsed: const Duration(seconds: 1),
          waveformBars: ComposerState.defaultVoiceWaveformBars,
        );
        await notifier.stopVoiceRecordingAndAttachWav(
          supportsNativeAudio: true,
        );
        expect(
          container.read(composerProvider).errorMessage,
          equals(diagnosticMsg),
        );
      },
    );
  });

  group('RemoteProviderWireCodec & RemoteBackendProtocol multimodal (L209.C)',
      () {
    test(
      'encodes image_url, video_url, all OpenAI input_audio formats, and file attachments cleanly',
      () {
        final List<({String id, String name, String mime, Uint8List bytes})>
            fixtures = <({
          String id,
          String name,
          String mime,
          Uint8List bytes,
        })>[
          (
            id: 'l209_img',
            name: 'frame.png',
            mime: 'image/png',
            bytes: Uint8List.fromList(const <int>[0x89, 0x50, 0x4E, 0x47]),
          ),
          (
            id: 'l209_vid',
            name: 'demo.mp4',
            mime: 'video/mp4',
            bytes: Uint8List.fromList(const <int>[0x00, 0x00, 0x00, 0x18]),
          ),
          (
            id: 'l209_wav',
            name: 'clip.wav',
            mime: 'audio/wav',
            bytes: _minimalValidWav16k(),
          ),
          (
            id: 'l209_mp3',
            name: 'track.mp3',
            mime: 'audio/mpeg',
            bytes: Uint8List.fromList(const <int>[0x49, 0x44, 0x33, 0x03]),
          ),
          (
            id: 'l209_ogg',
            name: 'note.ogg',
            mime: 'audio/ogg;codecs=opus',
            bytes: Uint8List.fromList(const <int>[0x4F, 0x67, 0x67, 0x53]),
          ),
          (
            id: 'l209_flac',
            name: 'studio.flac',
            mime: 'audio/flac',
            bytes: Uint8List.fromList(const <int>[0x66, 0x4C, 0x61, 0x43]),
          ),
          (
            id: 'l209_m4a',
            name: 'memo.mp4',
            mime: 'audio/mp4',
            bytes: Uint8List.fromList(const <int>[0x00, 0x00, 0x00, 0x20]),
          ),
          (
            id: 'l209_webm',
            name: 'browser.webm',
            mime: 'audio/webm;codecs=opus',
            bytes: Uint8List.fromList(const <int>[0x1A, 0x45, 0xDF, 0xA3]),
          ),
          (
            id: 'l209_pdf',
            name: 'spec.pdf',
            mime: 'application/pdf',
            bytes: Uint8List.fromList(const <int>[0x25, 0x50, 0x44, 0x46]),
          ),
        ];

        final List<AttachmentRef> refs = <AttachmentRef>[];
        for (final fixture in fixtures) {
          final String hash = 'hash_${fixture.id}';
          AttachmentStoreService.instance.storeBytes(
            id: fixture.id,
            contentHash: hash,
            filename: fixture.name,
            mimeType: fixture.mime,
            bytes: fixture.bytes,
          );
          refs.add(
            AttachmentRef(
              name: fixture.name,
              mimeType: fixture.mime,
              sizeBytes: BigInt.from(fixture.bytes.length),
              hash: hash,
            ),
          );
        }

        final Map<String, Object?> payload =
            RemoteProviderWireCodec.buildOpenAiPayload(
          dialect: RemoteProviderDialect.flmServe,
          modelOverride: 'gemma-4',
          history: <RemoteHistoryMessage>[
            RemoteHistoryMessage(
              role: RemoteHistoryRole.user,
              content: 'Inspect all media parts',
              attachments: refs,
            ),
          ],
        );

        final List<Map<String, Object?>> messages =
            payload['messages'] as List<Map<String, Object?>>;
        final List<Map<String, Object?>> parts =
            messages.single['content'] as List<Map<String, Object?>>;

        expect(parts[0]['type'], equals('text'));
        expect(parts[1]['type'], equals('image_url'));
        expect(
          (parts[1]['image_url'] as Map<String, Object?>)['url'],
          startsWith('data:image/png;base64,'),
        );

        expect(parts[2]['type'], equals('video_url'));
        expect(
          (parts[2]['video_url'] as Map<String, Object?>)['url'],
          startsWith('data:video/mp4;base64,'),
        );

        final List<String> expectedAudioFormats = <String>[
          'wav',
          'mp3',
          'ogg',
          'flac',
          'm4a',
          'webm',
        ];
        for (int i = 0; i < expectedAudioFormats.length; i++) {
          final Map<String, Object?> part = parts[3 + i];
          expect(part['type'], equals('input_audio'));
          final Map<String, Object?> audioObj =
              part['input_audio'] as Map<String, Object?>;
          expect(audioObj['format'], equals(expectedAudioFormats[i]));
          expect((audioObj['data'] as String).isNotEmpty, isTrue);
        }

        expect(parts[9]['type'], equals('file'));
      },
    );

    test(
      'exposes audio/image routes and decodes SSE delta.audio and delta.image/images payloads',
      () {
        expect(
          RemoteBackendProtocol.audioTranscriptionsRoute,
          equals('/v1/audio/transcriptions'),
        );
        expect(
          RemoteBackendProtocol.audioSpeechRoute,
          equals('/v1/audio/speech'),
        );
        expect(
          RemoteBackendProtocol.imagesGenerationsRoute,
          equals('/v1/images/generations'),
        );

        final RemoteSseDelta audioDelta = RemoteBackendProtocol.decodeSseChunk(
          jsonEncode(<String, Object?>{
            'id': 'chatcmpl-audio-1',
            'choices': <Object?>[
              <String, Object?>{
                'index': 0,
                'delta': <String, Object?>{
                  'audio': <String, Object?>{
                    'id': 'audio_chunk_1',
                    'data': 'UklGRg==',
                    'transcript': 'Hello from neural speech.',
                  },
                },
                'finish_reason': null,
              },
            ],
          }),
        );
        expect(audioDelta.audioId, equals('audio_chunk_1'));
        expect(audioDelta.audioDataBase64, equals('UklGRg=='));
        expect(audioDelta.audioTranscript, equals('Hello from neural speech.'));
        expect(audioDelta.imageDataOrUrl, isNull);

        final RemoteSseDelta imageUrlDelta =
            RemoteBackendProtocol.decodeSseChunk(
          jsonEncode(<String, Object?>{
            'id': 'chatcmpl-img-1',
            'choices': <Object?>[
              <String, Object?>{
                'index': 0,
                'delta': <String, Object?>{
                  'image': <String, Object?>{
                    'url': 'https://example.invalid/render.png',
                  },
                },
              },
            ],
          }),
        );
        expect(
          imageUrlDelta.imageDataOrUrl,
          equals('https://example.invalid/render.png'),
        );

        final RemoteSseDelta imageB64Delta =
            RemoteBackendProtocol.decodeSseChunk(
          jsonEncode(<String, Object?>{
            'id': 'chatcmpl-img-2',
            'choices': <Object?>[
              <String, Object?>{
                'index': 0,
                'delta': <String, Object?>{
                  'image': <String, Object?>{'b64_json': 'iVBORw0KGgo='},
                },
              },
            ],
          }),
        );
        expect(imageB64Delta.imageDataOrUrl, equals('iVBORw0KGgo='));

        final RemoteSseDelta flmServeImagesDelta =
            RemoteBackendProtocol.decodeSseChunk(
          jsonEncode(<String, Object?>{
            'id': 'chatcmpl-img-3',
            'choices': <Object?>[
              <String, Object?>{
                'index': 0,
                'delta': <String, Object?>{
                  'images': <Object?>[
                    <String, Object?>{
                      'image_url': <String, Object?>{
                        'url': 'data:image/png;base64,iVBORw0KGgo=',
                      },
                    },
                  ],
                },
              },
            ],
          }),
        );
        expect(
          flmServeImagesDelta.imageDataOrUrl,
          equals('data:image/png;base64,iVBORw0KGgo='),
        );

        expect(
          () => RemoteBackendProtocol.decodeSseChunk(
            jsonEncode(<String, Object?>{
              'choices': <Object?>[
                <String, Object?>{
                  'delta': <String, Object?>{'audio': 'not-an-object'},
                },
              ],
            }),
          ),
          throwsFormatException,
        );
      },
    );

    test(
      'RemoteBackendService streams audio chunks + transcript + generated image deltas and posts multipart/form-data on transcribeAudioWav',
      () async {
        final _FakeRemoteHttpTransport transport = _FakeRemoteHttpTransport(
          onPostBytes: (
            Uri uri,
            Map<String, String>? headers,
            Uint8List bodyBytes,
          ) async {
            return HttpResponseData(
              statusCode: 200,
              body: jsonEncode(<String, Object?>{
                'text': 'Transcribed remote speech',
                'model': 'whisper-1',
                'duration': 1.0,
                'task': 'transcribe',
              }),
            );
          },
          onStreamSse: (Uri uri, Map<String, String>? headers, String? body) =>
              Stream<String>.fromIterable(<String>[
            'data: ${jsonEncode(<String, Object?>{
                  'id': 'cmpl-1',
                  'choices': <Object?>[
                    <String, Object?>{
                      'delta': <String, Object?>{
                        'audio': <String, Object?>{
                          'id': 'aud_1',
                          'data': 'UklGRg==',
                          'transcript': 'Spoken reply.',
                        },
                      },
                    },
                  ],
                })}',
            'data: ${jsonEncode(<String, Object?>{
                  'id': 'cmpl-1',
                  'choices': <Object?>[
                    <String, Object?>{
                      'delta': <String, Object?>{
                        'image': <String, Object?>{'b64_json': 'iVBORw0KGgo='},
                      },
                      'finish_reason': 'stop',
                    },
                  ],
                })}',
            'data: [DONE]',
          ]),
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          defaultModel: 'omni-model',
          transport: transport,
        );
        final List<RemoteStreamedAudioChunk> receivedAudioChunks =
            <RemoteStreamedAudioChunk>[];
        service.onAudioChunk = receivedAudioChunks.add;

        final String convId = await service.createConversation('default');
        final List<TurnEvent> events = await service
            .send(
              convId,
              const UserInput(
                text: 'Speak and draw',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();

        final String emittedText =
            events.whereType<TextDelta>().map((TextDelta d) => d.text).join();
        expect(emittedText, contains('Spoken reply.'));
        expect(
          emittedText,
          contains('![Generated image](data:image/png;base64,iVBORw0KGgo=)'),
        );
        expect(receivedAudioChunks, hasLength(1));
        expect(receivedAudioChunks.single.audioId, equals('aud_1'));
        expect(
          ascii.decode(receivedAudioChunks.single.decodeBytes()),
          equals('RIFF'),
        );

        final Uint8List wavBytes = _minimalValidWav16k();
        final String transcript = await service.transcribeAudioWav(
          wavBytes,
          promptHint: 'technical terms',
        );
        expect(transcript, equals('Transcribed remote speech'));
        expect(
          transport.lastPostUri.toString(),
          equals('http://127.0.0.1:8080/v1/audio/transcriptions'),
        );
        expect(
          transport.lastPostHeaders?['Content-Type'],
          startsWith('multipart/form-data; boundary='),
        );
        final Uint8List sentBytes = transport.lastPostBytes!;
        final String sentLatin1 = latin1.decode(sentBytes);
        expect(sentLatin1, contains('name="file"; filename="speech.wav"'));
        expect(sentLatin1, contains('Content-Type: audio/wav'));
        expect(sentLatin1, contains('name="model"\r\n\r\nomni-model'));
        expect(sentLatin1, contains('name="prompt"\r\n\r\ntechnical terms'));
        expect(sentLatin1, contains(latin1.decode(wavBytes)));
      },
    );
  });

  group('Android native voice capture contract (L209.C)', () {
    test(
      'AndroidVoiceCaptureHelper captures real AudioRecord PCM16 + RIFF WAV + API 33 pipe without fake 500 Hz square wave',
      () {
        final File helperFile = File(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/AndroidVoiceCaptureHelper.kt',
        ).existsSync()
            ? File(
                'android/app/src/main/kotlin/com/ferrislm/app/bridge/AndroidVoiceCaptureHelper.kt',
              )
            : File(
                'app/android/app/src/main/kotlin/com/ferrislm/app/bridge/AndroidVoiceCaptureHelper.kt',
              );
        final String kotlinSrc = helperFile.readAsStringSync();

        expect(kotlinSrc, contains('AudioRecord('));
        expect(kotlinSrc, contains('MAX_RECORDED_PCM_BYTES'));
        expect(kotlinSrc, contains('ParcelFileDescriptor.createPipe()'));
        expect(kotlinSrc, contains('EXTRA_AUDIO_SOURCE'));
        expect(kotlinSrc, contains('encodePcm16MonoWav'));
        expect(kotlinSrc, contains('KEY_WAV_BYTES'));
        expect(kotlinSrc, contains('FINAL_RESULTS_WAIT_TIMEOUT_MS'));
        expect(kotlinSrc, isNot(contains('500 Hz')));
      },
    );
  });
}
