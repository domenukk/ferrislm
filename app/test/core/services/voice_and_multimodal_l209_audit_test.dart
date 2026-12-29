import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_voice_session_controller.dart';
import 'package:ferrislm_app/src/features/composer/utils/wav_audio_encoder.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

class _AuditBinaryTransport implements BinaryHttpTransport {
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

  Uri? lastUri;
  Map<String, String>? lastHeaders;
  Uint8List? lastBytes;

  _AuditBinaryTransport({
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
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> postBytes(
    Uri uri, {
    Map<String, String>? headers,
    required Uint8List bodyBytes,
  }) async {
    lastUri = uri;
    lastHeaders = headers;
    lastBytes = bodyBytes;
    if (onPostBytes != null) {
      return onPostBytes!(uri, headers, bodyBytes);
    }
    return const HttpResponseData(statusCode: 200, body: '{"text":"ok"}');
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

File _resolveRepoFile(String relativeFromApp) {
  final File direct = File(relativeFromApp);
  if (direct.existsSync()) {
    return direct;
  }
  return File('app/$relativeFromApp');
}

void main() {
  group(
      'P0-8: formatStreamedImageMarkdown sanitization & case-insensitive data URI',
      () {
    test(
      'normalizes uppercase DATA:image/ URIs without double-prefixing and blocks Markdown link injection and unsafe schemes',
      () {
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'DATA:image/png;base64,iVBORw0KGgo=',
          ),
          equals('\n![Generated image](data:image/png;base64,iVBORw0KGgo=)\n'),
        );
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'DATA:IMAGE/WEBP;BASE64,UklGRg==',
          ),
          equals('\n![Generated image](data:image/webp;base64,UklGRg==)\n'),
        );

        final String injected =
            RemoteBackendProtocol.formatStreamedImageMarkdown(
          'https://x.invalid/a.png)[click](https://evil.invalid)\r\n',
        );
        expect(injected, startsWith('\n![Generated image](https://x.invalid/'));
        expect(injected, isNot(contains(')[click](')));
        expect(injected, contains('%29%5Bclick%5D%28https://evil.invalid%29'));

        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'javascript:alert(1)',
          ),
          isEmpty,
        );
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'data:text/html;base64,PHNjcmlwdD4=',
          ),
          isEmpty,
        );
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'data:image/svg+xml;base64,PHN2Zz4=',
          ),
          isEmpty,
        );
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'data:image/png;base64,iVBORw0KGgo=)[pwn](https://evil.invalid)',
          ),
          isEmpty,
        );
        expect(
          RemoteBackendProtocol.formatStreamedImageMarkdown(
            'file:///etc/passwd',
          ),
          isEmpty,
        );
      },
    );
  });

  group(
      'P1-8: remote capabilities, multi-image SSE, audio chunks, and multipart STT',
      () {
    test(
      'parseModelCatalog extracts capabilities.vision/audio and modalities flags instead of hardcoding false',
      () {
        const BackendCaps fallbackCaps = BackendCaps(
          supportsReasoning: true,
          supportsTools: false,
          maxContextLength: 32768,
          executionPath: ExecutionPath.remote,
        );
        final String catalogJson = jsonEncode(<String, Object?>{
          'object': 'list',
          'data': <Object?>[
            <String, Object?>{
              'id': 'flm/omni-model',
              'capabilities': <String, Object?>{
                'vision': true,
                'audio': true,
                'thinking': false,
                'tools': true,
              },
            },
            <String, Object?>{
              'id': 'cloud/modalities-map',
              'modalities': <String, Object?>{
                'supports_vision': true,
                'supports_audio': false,
              },
            },
            <String, Object?>{
              'id': 'cloud/modalities-list',
              'modalities': <String>['text', 'audio'],
            },
            <String, Object?>{
              'id': 'plain/text-only',
            },
          ],
        });

        final List<ModelCatalogueEntry> entries =
            RemoteBackendProtocol.parseModelCatalog(
          Uri.parse('http://127.0.0.1:8080/v1/models'),
          catalogJson,
          fallbackCaps,
        );
        expect(entries, hasLength(4));

        expect(entries[0].supportsVision, isTrue);
        expect(entries[0].supportsAudio, isTrue);
        expect(entries[0].supportsThinking, isFalse);
        expect(entries[0].supportsTools, isTrue);

        expect(entries[1].supportsVision, isTrue);
        expect(entries[1].supportsAudio, isFalse);

        expect(entries[2].supportsVision, isFalse);
        expect(entries[2].supportsAudio, isTrue);

        expect(entries[3].supportsVision, isFalse);
        expect(entries[3].supportsAudio, isFalse);
        expect(entries[3].supportsThinking, isTrue);
        expect(entries[3].supportsTools, isFalse);
      },
    );

    test(
      'decodeSseChunk and RemoteBackendService preserve ALL images in delta.images and forward audioDataBase64 chunks',
      () async {
        final String multiImageChunk = jsonEncode(<String, Object?>{
          'id': 'cmpl-multi-1',
          'choices': <Object?>[
            <String, Object?>{
              'delta': <String, Object?>{
                'audio': <String, Object?>{
                  'id': 'aud_multi',
                  'data': 'UklGRg==',
                  'transcript': 'Two renders ready.',
                },
                'images': <Object?>[
                  <String, Object?>{
                    'image_url': <String, Object?>{
                      'url': 'DATA:image/png;base64,iVBORw0KGgo=',
                    },
                  },
                  <String, Object?>{
                    'url': 'https://cdn.example.invalid/second.png',
                  },
                  <String, Object?>{
                    'url': 'javascript:alert(1)',
                  },
                ],
              },
              'finish_reason': 'stop',
            },
          ],
        });

        final RemoteSseDelta decoded =
            RemoteBackendProtocol.decodeSseChunk(multiImageChunk);
        expect(decoded.imageDataOrUrls, hasLength(3));
        expect(
          decoded.imageDataOrUrl,
          equals('DATA:image/png;base64,iVBORw0KGgo='),
        );

        final RemoteSseStreamProcessor processor = RemoteSseStreamProcessor();
        final List<TurnEvent> procEvents = <TurnEvent>[];
        final List<RemoteStreamedAudioChunk> procAudio =
            <RemoteStreamedAudioChunk>[];
        processor.processLine(
          'data: $multiImageChunk',
          onEvent: procEvents.add,
          onAudioChunk: procAudio.add,
        );
        expect(procAudio, hasLength(1));
        expect(procAudio.single.dataBase64, equals('UklGRg=='));
        final String procText = procEvents
            .whereType<TextDelta>()
            .map((TextDelta d) => d.text)
            .join();
        expect(
          procText,
          contains('![Generated image](data:image/png;base64,iVBORw0KGgo=)'),
        );
        expect(
          procText,
          contains(
              '![Generated image](https://cdn.example.invalid/second.png)'),
        );
        expect(procText, isNot(contains('javascript:')));

        final _AuditBinaryTransport transport = _AuditBinaryTransport(
          onStreamSse: (Uri uri, Map<String, String>? headers, String? body) =>
              Stream<String>.fromIterable(<String>[
            'data: $multiImageChunk',
            'data: [DONE]',
          ]),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          defaultModel: 'omni',
          transport: transport,
        );
        final List<RemoteStreamedAudioChunk> broadcastAudio =
            <RemoteStreamedAudioChunk>[];
        final StreamSubscription<RemoteStreamedAudioChunk> sub =
            service.audioChunkStream.listen(broadcastAudio.add);
        addTearDown(sub.cancel);

        final String convId = await service.createConversation('default');
        final List<TurnEvent> events = await service
            .send(
              convId,
              const UserInput(
                text: 'Generate two images with audio',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        await Future<void>.delayed(Duration.zero);

        final String streamedText =
            events.whereType<TextDelta>().map((TextDelta d) => d.text).join();
        expect(
          streamedText,
          contains('![Generated image](data:image/png;base64,iVBORw0KGgo=)'),
        );
        expect(
          streamedText,
          contains(
              '![Generated image](https://cdn.example.invalid/second.png)'),
        );
        expect(streamedText, isNot(contains('javascript:')));
        expect(broadcastAudio, hasLength(1));
        expect(broadcastAudio.single.audioId, equals('aud_multi'));
        expect(broadcastAudio.single.conversationId, equals(convId));
      },
    );

    test(
      'transcribeAudioWav routes cloud: profiles via _resolveEffectiveTarget and sends lossless binary multipart/form-data',
      () async {
        final _AuditBinaryTransport transport = _AuditBinaryTransport(
          onPostBytes: (
            Uri uri,
            Map<String, String>? headers,
            Uint8List bodyBytes,
          ) async =>
              HttpResponseData(
            statusCode: 200,
            body: jsonEncode(<String, Object?>{'text': 'Cloud whisper text'}),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: '',
          transport: transport,
          cloudModelCredentialResolver: (String modelId) async {
            if (modelId == 'cloud:openai/whisper-1') {
              return (
                endpointUrl: 'https://api.openai.com/v1',
                apiKey: 'sk-test-token-123',
                providerWire: 'openai',
              );
            }
            return null;
          },
        );

        // Include raw high bytes (>= 0x80) inside WAV payload to prove zero UTF-8 corruption.
        final Uint8List binaryWav = WavAudioEncoder.encodePcm16Wav(
          samples: const <int>[-32768, 32767, -128, 255, -20000, 20000],
          sampleRate: 16000,
        );
        final String text = await service.transcribeAudioWav(
          binaryWav,
          modelOverride: 'cloud:openai/whisper-1',
          promptHint: 'domain vocabulary',
        );

        expect(text, equals('Cloud whisper text'));
        expect(
          transport.lastUri.toString(),
          equals('https://api.openai.com/v1/audio/transcriptions'),
        );
        expect(
          transport.lastHeaders?['Authorization'],
          equals('Bearer sk-test-token-123'),
        );
        expect(
          transport.lastHeaders?['Content-Type'],
          startsWith('multipart/form-data; boundary='),
        );
        final Uint8List sent = transport.lastBytes!;
        // Verify exact binary WAV subsequence is preserved byte-for-byte without UTF-8 inflation.
        bool foundExactBinaryWav = false;
        for (int i = 0; i <= sent.length - binaryWav.length; i++) {
          bool allMatch = true;
          for (int j = 0; j < binaryWav.length; j++) {
            if (sent[i + j] != binaryWav[j]) {
              allMatch = false;
              break;
            }
          }
          if (allMatch) {
            foundExactBinaryWav = true;
            break;
          }
        }
        expect(foundExactBinaryWav, isTrue);
        final String sentStr = latin1.decode(sent);
        expect(sentStr, contains('name="model"\r\n\r\nwhisper-1'));
        expect(sentStr, contains('name="prompt"\r\n\r\ndomain vocabulary'));

        // Empty base URL without cloud: prefix fails loudly.
        await expectLater(
          service.transcribeAudioWav(binaryWav),
          throwsStateError,
        );
      },
    );
  });

  group('P2-1: WavAudioEncoder multi-channel PCM16 byte sizing', () {
    test(
      'computes exact interleaved dataBytes = numSamples * 2 for stereo WAV and validates frame alignment',
      () {
        final List<int> stereoInterleaved = <int>[
          1000, -1000, // frame 0 (L, R)
          2000, -2000, // frame 1 (L, R)
          3000, -3000, // frame 2 (L, R)
          4000, -4000, // frame 3 (L, R)
        ];
        final Uint8List wav = WavAudioEncoder.encodePcm16Wav(
          samples: stereoInterleaved,
          sampleRate: 48000,
          numChannels: 2,
        );
        // 8 interleaved int16 samples = 16 bytes payload + 44 byte header = 60 bytes (NOT 76!).
        expect(wav.length, equals(60));
        final ByteData view = ByteData.sublistView(wav);
        expect(view.getUint32(4, Endian.little), equals(36 + 16));
        expect(view.getUint16(22, Endian.little), equals(2));
        expect(view.getUint32(24, Endian.little), equals(48000));
        expect(view.getUint32(28, Endian.little), equals(48000 * 4));
        expect(view.getUint16(32, Endian.little), equals(4));
        expect(view.getUint32(40, Endian.little), equals(16));
        expect(view.getInt16(44, Endian.little), equals(1000));
        expect(view.getInt16(46, Endian.little), equals(-1000));
        expect(view.getInt16(58, Endian.little), equals(-4000));

        expect(
          () => WavAudioEncoder.encodePcm16Wav(
            samples: const <int>[100, 200, 300],
            sampleRate: 48000,
            numChannels: 2,
          ),
          throwsArgumentError,
        );
      },
    );
  });

  group(
      'P1-7: Web voice MIME fallback, error cleanup, and cancel-during-stop race',
      () {
    test(
      'returns null MIME when browser rejects all candidates, adopts recorder.mimeType, and prevents silence-endpoint resurrection on cancel',
      () async {
        expect(
          resolveSupportedWebRecorderMimeType((String _) => false),
          isNull,
        );
        expect(
          resolveEffectiveWebRecorderMimeType(
            recorderReportedMime: 'audio/mp4;codecs=mp4a.40.2',
            requestedMime: null,
            fallbackMime: 'audio/webm',
          ),
          equals('audio/mp4;codecs=mp4a.40.2'),
        );

        final WebVoiceSessionLifecycleController ctrl =
            WebVoiceSessionLifecycleController();
        ctrl.beginNewSession();

        // 2 speech frames >= -34 dB establish speech onset; 15 silent frames < -45 dB trigger endpoint.
        expect(ctrl.evaluateFrameDb(-20.0).silenceEndpointTriggered, isFalse);
        expect(ctrl.evaluateFrameDb(-22.0).silenceEndpointTriggered, isFalse);
        expect(ctrl.heardSpeechInSession, isTrue);
        for (int i = 0; i < 14; i++) {
          expect(ctrl.evaluateFrameDb(-60.0).silenceEndpointTriggered, isFalse);
        }
        expect(ctrl.evaluateFrameDb(-60.0).silenceEndpointTriggered, isTrue);

        // Cancel-during-in-flight-stop race: silence endpoint starts async transcode;
        // caller cancels mid-transcode -> cancel MUST await active stop future AND suppress endpointCb!
        final Completer<void> transcodeGate = Completer<void>();
        int endpointCallbackCalls = 0;
        int performStopCalls = 0;

        final Future<void> endpointStop = ctrl.coordinateStop(
          triggeredBySilenceEndpoint: true,
          onSilenceEndpoint: () => endpointCallbackCalls++,
          performStop: (
            int stopSessionId,
            bool Function() isSessionStillCurrent,
          ) async {
            performStopCalls++;
            await transcodeGate.future;
          },
        );

        bool cancelFinished = false;
        final Future<void> cancelStop = ctrl
            .coordinateStop(
              triggeredBySilenceEndpoint: false,
              performStop: (
                int stopSessionId,
                bool Function() isSessionStillCurrent,
              ) async {
                performStopCalls++;
              },
            )
            .then((_) => cancelFinished = true);

        await Future<void>.delayed(Duration.zero);
        expect(
          cancelFinished,
          isFalse,
          reason:
              'cancel stopRecording() must await in-flight silence-endpoint transcode rather than returning early',
        );

        transcodeGate.complete();
        await Future.wait(<Future<void>>[endpointStop, cancelStop]);

        expect(cancelFinished, isTrue);
        expect(performStopCalls, equals(1));
        expect(
          endpointCallbackCalls,
          equals(0),
          reason:
              'external cancel joining an in-flight silence-endpoint stop must suppress endpoint finalization callback',
        );
      },
    );

    test(
      'voice_dictation_web.dart omits MediaRecorderOptions on null MIME and releases MediaStream + analyser on MediaRecorder init failure',
      () {
        final String webSrc =
            _resolveRepoFile('lib/src/core/services/voice_dictation_web.dart')
                .readAsStringSync();
        expect(webSrc, contains('supportedMime != null'));
        expect(webSrc, contains('recorder.mimeType'));
        expect(webSrc, contains('_stopWebAudioWaveformAnalyser()'));
        expect(webSrc, contains('leakedStream.getTracks().toDart'));
        expect(webSrc, contains('coordinateStop('));
      },
    );

    test(
      'beginNewSession and abortActiveSession clear stale _activeStopFuture so Session 2 stopRecording still runs',
      () async {
        final WebVoiceSessionLifecycleController ctrl =
            WebVoiceSessionLifecycleController();
        ctrl.beginNewSession();
        final Completer<void> hungStop1 = Completer<void>();
        int stopRuns = 0;
        final Future<void> firstStop = ctrl.coordinateStop(
          triggeredBySilenceEndpoint: false,
          performStop: (int gen, bool Function() isActive) {
            stopRuns++;
            return hungStop1.future;
          },
        );
        ctrl.abortActiveSession();
        ctrl.beginNewSession();
        bool secondStopRan = false;
        await ctrl.coordinateStop(
          triggeredBySilenceEndpoint: false,
          performStop: (int gen, bool Function() isActive) async {
            stopRuns++;
            secondStopRan = true;
          },
        );
        expect(secondStopRan, isTrue);
        expect(stopRuns, equals(2));
        hungStop1.complete();
        await firstStop;
      },
    );
  });

  group(
      'P0-1, P0-2, P2-2: Android voice capture concurrency & deadlock invariants',
      () {
    test(
      'AndroidVoiceCaptureHelper uses lock-free pipe queue, single capture-thread AudioRecord.release(), non-blocking abort, start() cancellation guards, and main-thread onBufferReceived',
      () {
        final String kotlinSrc = _resolveRepoFile(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/AndroidVoiceCaptureHelper.kt',
        ).readAsStringSync();

        // Lock-free pipe decoupling (no pipeWriteLock held across stream.write).
        expect(kotlinSrc, contains('ArrayBlockingQueue<ByteArray>'));
        expect(kotlinSrc, contains('runPipeWriterLoop'));
        expect(kotlinSrc, isNot(contains('pipeWriteLock')));

        // Single owner of AudioRecord.release() for started capture threads.
        expect(
          kotlinSrc,
          contains('Single owner of AudioRecord.release()'),
        );

        // abortAndRelease must never synchronously call .join(...) on the UI main thread.
        final int abortStart = kotlinSrc.indexOf('fun abortAndRelease(');
        final int abortEnd =
            kotlinSrc.indexOf('private fun signalPipeWriterShutdown(');
        expect(abortStart, greaterThan(0));
        expect(abortEnd, greaterThan(abortStart));
        final String abortBody = kotlinSrc.substring(abortStart, abortEnd);
        expect(abortBody, isNot(contains('.join(')));

        // P0-2: start() checks stopRequested / isFinalized both at entry and before startRecording().
        expect(kotlinSrc,
            contains('if (stopRequested.get() || isFinalized.get())'));
        expect(
            kotlinSrc, contains('Looper.myLooper() == Looper.getMainLooper()'));

        // P2-2: onBufferReceived dispatches channel invokeMethod on mainHandler.
        final int bufStart =
            kotlinSrc.indexOf('override fun onBufferReceived(');
        final int bufEnd = kotlinSrc.indexOf('override fun onEndOfSpeech()');
        expect(bufStart, greaterThan(0));
        expect(bufEnd, greaterThan(bufStart));
        final String bufBody = kotlinSrc.substring(bufStart, bufEnd);
        expect(bufBody, contains('mainHandler.post'));

        // Android voice hardening: generation-scoped pipe recreation, UI PCM coalescing,
        // utterance restart, diagnostic propagation, and >= 1 s final-results timeout.
        expect(kotlinSrc, contains('pipeGeneration'));
        expect(kotlinSrc, contains('recreatePipeAndStartWriter'));
        expect(kotlinSrc, contains('uiPcmFlushScheduled'));
        expect(kotlinSrc, contains('scheduleUtteranceRestart'));
        expect(kotlinSrc, contains('emitTranscriptIfChanged'));
        expect(kotlinSrc, contains('KEY_DIAGNOSTIC_ERROR'));
        expect(kotlinSrc, contains('FINAL_RESULTS_WAIT_TIMEOUT_MS = 1500L'));

        // Post-utterance regression guards: clear initialOfflinePackErrorCode once online
        // recognition produces results/partials or restarts utterance 2+, notify Dart via
        // METHOD_ON_SESSION_ENDED for legacy-mode pauses, and route errors through classifyRecognitionError.
        expect(kotlinSrc, contains('METHOD_ON_SESSION_ENDED'));
        expect(kotlinSrc, contains('clearOfflinePackFallbackState()'));
        expect(kotlinSrc, contains('notifySessionEnded()'));
        expect(kotlinSrc, contains('sessionEndedNotified'));
        expect(kotlinSrc, contains('classifyRecognitionError('));
        final int onResultsStart = kotlinSrc.indexOf('override fun onResults(');
        final int onPartialStart =
            kotlinSrc.indexOf('override fun onPartialResults(');
        final int onEventStart = kotlinSrc.indexOf('override fun onEvent(');
        final int schedStart =
            kotlinSrc.indexOf('private fun scheduleUtteranceRestart()');
        final int cancelStart =
            kotlinSrc.indexOf('private fun cancelPendingRestart()');
        expect(onResultsStart, greaterThan(0));
        expect(onPartialStart, greaterThan(onResultsStart));
        expect(onEventStart, greaterThan(onPartialStart));
        expect(schedStart, greaterThan(0));
        expect(cancelStart, greaterThan(schedStart));
        expect(
          kotlinSrc.substring(onResultsStart, onPartialStart),
          contains('clearOfflinePackFallbackState()'),
        );
        expect(
          kotlinSrc.substring(onPartialStart, onEventStart),
          contains('clearOfflinePackFallbackState()'),
        );
        expect(
          kotlinSrc.substring(schedStart, cancelStart),
          contains('clearOfflinePackFallbackState()'),
        );

        final String supportSrc = _resolveRepoFile(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/AndroidVoiceCaptureSupport.kt',
        ).readAsStringSync();
        expect(supportSrc, contains('enum class AndroidSpeechErrorAction'));
        expect(supportSrc, contains('KEEP_AUDIO_RECORD_ALIVE'));
        expect(supportSrc, contains('FINALIZE_WITH_COMMITTED_TRANSCRIPT'));
        expect(supportSrc, contains('ABORT_AND_REPORT_ERROR'));
        expect(supportSrc, contains('fun isGracefulPostUtteranceError('));
        expect(supportSrc, contains('ERROR_SPEECH_TIMEOUT'));
        expect(supportSrc, contains('ERROR_NO_MATCH'));
        expect(supportSrc, contains('fun classifyRecognitionError('));
        expect(
          supportSrc,
          contains(
              'if (isExhaustedOfflinePackError && !hasCommittedTranscript)'),
        );
      },
    );
  });

  group(
      'WebVoiceSessionLifecycleController restart throttling & mic contention',
      () {
    test(
      'backs off and caps consecutive empty restarts, requests releasing MediaRecorder on contention, and resets after speech result',
      () {
        final WebVoiceSessionLifecycleController ctrl =
            WebVoiceSessionLifecycleController();
        ctrl.beginNewSession();
        ctrl.recordSpeechRecognitionStarted();
        ctrl.recordSpeechRecognitionError('audio-capture');

        // 1st empty attempt after audio-capture: restarts with backoff and releases MediaRecorder (STT mode).
        final WebSpeechRestartDecision first =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: true,
          preferRawAudio: false,
          hasAnySessionTranscript: false,
        );
        expect(first.shouldRestart, isTrue);
        expect(first.releaseMediaRecorderFirst, isTrue);
        expect(
          first.delay,
          equals(WebVoiceSessionLifecycleController
              .defaultEmptyRestartBackoffDelays[0]),
        );

        // 2nd consecutive empty attempt: slower backoff.
        ctrl.recordSpeechRecognitionStarted();
        ctrl.recordSpeechRecognitionError('no-speech');
        final WebSpeechRestartDecision second =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: false,
          preferRawAudio: false,
          hasAnySessionTranscript: false,
        );
        expect(second.shouldRestart, isTrue);
        expect(second.releaseMediaRecorderFirst, isFalse);
        expect(
          second.delay,
          equals(WebVoiceSessionLifecycleController
              .defaultEmptyRestartBackoffDelays[1]),
        );

        // 3rd consecutive empty attempt: stopped instead of looping 20 times.
        ctrl.recordSpeechRecognitionStarted();
        final WebSpeechRestartDecision third =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: false,
          preferRawAudio: false,
          hasAnySessionTranscript: false,
        );
        expect(third.shouldRestart, isFalse);
        expect(
          third.action,
          equals(WebSpeechEndAction.terminateSessionWithError),
        );

        // Receiving a real result resets empty counter and resumes prompt restart without releasing MediaRecorder.
        ctrl.recordSpeechRecognitionResult();
        final WebSpeechRestartDecision afterSpeech =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: true,
          preferRawAudio: false,
          hasAnySessionTranscript: true,
        );
        expect(afterSpeech.shouldRestart, isTrue);
        expect(afterSpeech.releaseMediaRecorderFirst, isFalse);
        expect(
          afterSpeech.delay,
          equals(WebVoiceSessionLifecycleController.defaultNormalRestartDelay),
        );

        // preferRawAudio=true never asks to drop MediaRecorder.
        ctrl.beginNewSession();
        ctrl.recordSpeechRecognitionStarted();
        ctrl.recordSpeechRecognitionError('no-speech');
        final WebSpeechRestartDecision rawAudio =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: true,
          preferRawAudio: true,
          hasAnySessionTranscript: false,
        );
        expect(rawAudio.shouldRestart, isTrue);
        expect(rawAudio.releaseMediaRecorderFirst, isFalse);
      },
    );

    test(
      'returns terminal close action on post-release empty-restart exhaustion, fatal errors, or thrown start() so recording never hangs in a zombie state',
      () {
        final WebVoiceSessionLifecycleController ctrl =
            WebVoiceSessionLifecycleController();
        ctrl.beginNewSession();

        // 1. User speaks a phrase after MediaRecorder was released, then pauses through
        //    empty-restart exhaustion -> must finalize cleanly with the transcript.
        ctrl.recordSpeechRecognitionStarted();
        ctrl.recordSpeechRecognitionError('no-speech');
        final WebSpeechRestartDecision release =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: true,
          preferRawAudio: false,
          hasAnySessionTranscript: false,
        );
        expect(release.releaseMediaRecorderFirst, isTrue);

        ctrl.recordSpeechRecognitionStarted();
        ctrl.recordSpeechRecognitionResult();
        final WebSpeechRestartDecision afterUtterance =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: false,
          preferRawAudio: false,
          hasAnySessionTranscript: true,
        );
        expect(afterUtterance.action, equals(WebSpeechEndAction.restart));

        for (int i = 0;
            i <
                WebVoiceSessionLifecycleController
                    .defaultMaxConsecutiveEmptyRestarts;
            i++) {
          ctrl.recordSpeechRecognitionStarted();
          ctrl.recordSpeechRecognitionError('no-speech');
          final WebSpeechRestartDecision retry =
              ctrl.decideSpeechRecognitionRestart(
            isActivelyRecording: true,
            hasFatalError: false,
            hasActiveMediaRecorder: false,
            preferRawAudio: false,
            hasAnySessionTranscript: true,
          );
          expect(retry.action, equals(WebSpeechEndAction.restart));
        }

        ctrl.recordSpeechRecognitionStarted();
        final WebSpeechRestartDecision exhaustedWithTranscript =
            ctrl.decideSpeechRecognitionRestart(
          isActivelyRecording: true,
          hasFatalError: false,
          hasActiveMediaRecorder: false,
          preferRawAudio: false,
          hasAnySessionTranscript: true,
        );
        expect(exhaustedWithTranscript.shouldRestart, isFalse);
        expect(
          exhaustedWithTranscript.action,
          equals(WebSpeechEndAction.finalizeSessionWithTranscript),
        );

        // 2. Post-release fatal error (e.g. network / language-not-supported) with no
        //    transcript terminates with error; with active MediaRecorder it keeps MediaRecorder.
        ctrl.beginNewSession();
        ctrl.recordSpeechRecognitionStarted();
        expect(
          ctrl
              .decideSpeechRecognitionRestart(
                isActivelyRecording: true,
                hasFatalError: true,
                hasActiveMediaRecorder: false,
                preferRawAudio: false,
                hasAnySessionTranscript: false,
              )
              .action,
          equals(WebSpeechEndAction.terminateSessionWithError),
        );
        expect(
          ctrl
              .decideSpeechRecognitionRestart(
                isActivelyRecording: true,
                hasFatalError: true,
                hasActiveMediaRecorder: true,
                preferRawAudio: false,
                hasAnySessionTranscript: false,
              )
              .action,
          equals(WebSpeechEndAction.keepMediaRecorderOnly),
        );

        // 3. Inactive or stopping sessions return none.
        expect(
          ctrl
              .decideSpeechRecognitionRestart(
                isActivelyRecording: false,
                hasFatalError: false,
                hasActiveMediaRecorder: false,
                preferRawAudio: false,
                hasAnySessionTranscript: false,
              )
              .action,
          equals(WebSpeechEndAction.none),
        );

        // 4. resolveTerminalEndAction covers thrown activeRec.start() cleanly.
        expect(
          WebVoiceSessionLifecycleController.resolveTerminalEndAction(
            hasActiveMediaRecorder: true,
            hasAnySessionTranscript: false,
          ),
          equals(WebSpeechEndAction.keepMediaRecorderOnly),
        );
        expect(
          WebVoiceSessionLifecycleController.resolveTerminalEndAction(
            hasActiveMediaRecorder: false,
            hasAnySessionTranscript: true,
          ),
          equals(WebSpeechEndAction.finalizeSessionWithTranscript),
        );
        expect(
          WebVoiceSessionLifecycleController.resolveTerminalEndAction(
            hasActiveMediaRecorder: false,
            hasAnySessionTranscript: false,
          ),
          equals(WebSpeechEndAction.terminateSessionWithError),
        );

        // 5. Verify voice_dictation_web.dart wires terminal close & avoids 800 ms flush
        //    stall on already-ended recognizers.
        final String webSrc =
            _resolveRepoFile('lib/src/core/services/voice_dictation_web.dart')
                .readAsStringSync();
        expect(webSrc, contains('_applyTerminalSpeechEndAction('));
        expect(webSrc, contains('_isSpeechRecognitionActive'));
        expect(webSrc, contains('shouldFlushRecognition'));
      },
    );
  });
}
