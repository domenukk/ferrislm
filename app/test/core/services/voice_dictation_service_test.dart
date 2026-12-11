import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/voice_dictation_io.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  group('VoiceDictationService (io) debug hooks', () {
    tearDown(() {
      VoiceDictationService.debugSimulatedTranscript = null;
      VoiceDictationService.debugSimulatedAudioAttachment = null;
    });

    test('simulated transcript is delivered exactly once, on stop', () async {
      const String transcript = 'Only once, please.';
      VoiceDictationService.debugSimulatedTranscript = transcript;
      VoiceDictationService.debugSimulatedAudioAttachment =
          FileIngestionHelper.createAudioAttachment(
        filename: 'once.wav',
        audioBytes: Uint8List.fromList(
          List<int>.generate(16, (int i) => i),
        ),
      );

      final VoiceDictationService service = VoiceDictationService();
      final List<String> transcripts = <String>[];
      final List<AttachmentItem> clips = <AttachmentItem>[];
      final List<String> errors = <String>[];

      await service.startRecording(
        onTranscriptDelta: transcripts.add,
        onAudioClipRecorded: clips.add,
        onError: errors.add,
      );
      expect(
        transcripts,
        isEmpty,
        reason: 'nothing may be emitted before stop',
      );
      expect(clips, isEmpty);
      expect(errors, isEmpty);

      await service.stopRecording();
      expect(transcripts, equals(<String>[transcript]));
      expect(clips, hasLength(1));

      // A second stop without a new start must not re-emit anything.
      await service.stopRecording();
      expect(transcripts, hasLength(1));
      expect(clips, hasLength(1));
    });

    test(
      'without debug hooks the io build reports dictation unavailable',
      () async {
        final VoiceDictationService service = VoiceDictationService();
        final List<String> transcripts = <String>[];
        final List<String> errors = <String>[];

        await service.startRecording(
          onTranscriptDelta: transcripts.add,
          onAudioClipRecorded: (AttachmentItem clip) =>
              fail('no clip may be fabricated: $clip'),
          onError: errors.add,
        );
        await service.stopRecording();

        expect(transcripts, isEmpty);
        expect(errors, equals(<String>[kIoVoiceDictationUnavailableMessage]));
      },
    );
  });

  group('FileIngestionHelper payload requirements', () {
    test('empty audio payload is a typed error, not a fabricated body', () {
      expect(
        () => FileIngestionHelper.createAudioAttachment(
          filename: 'empty.wav',
          audioBytes: Uint8List(0),
        ),
        throwsA(isA<EmptyAttachmentPayloadException>()),
      );
    });

    test('empty image payload is a typed error, not a placeholder PNG', () {
      expect(
        () => FileIngestionHelper.createImageAttachment(
          filename: 'empty.png',
          pngBytes: Uint8List(0),
        ),
        throwsA(isA<EmptyAttachmentPayloadException>()),
      );
    });
  });
}
