import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/attachment_store_io.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/project/domain/attach_file_to_chat.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
      'L150.A.1 — ContentAddressing NIST FIPS 180-2 Vectors & FFI Integration',
      () {
    test('computes exact SHA-256 for empty input string and bytes', () {
      const String expected =
          // FIXTURE-DIGEST: NIST FIPS 180-2 standard test vector for empty input
          'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
      final String fromString = ContentAddressing.computeSha256String('');
      final String fromHexBytes = ContentAddressing.computeSha256Hex(<int>[]);
      final Uint8List rawBytes = ContentAddressing.computeSha256Bytes(<int>[]);

      expect(fromString, equals(expected));
      expect(fromHexBytes, equals(expected));
      expect(ContentAddressing.bytesToHex(rawBytes), equals(expected));
      expect(rawBytes.length, equals(32));
    });

    test('computes exact SHA-256 for standard short NIST vector "abc"', () {
      const String input = 'abc';
      const String expected =
          'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad';

      final String fromString = ContentAddressing.computeSha256String(input);
      final String fromBytes =
          ContentAddressing.computeSha256Hex(utf8.encode(input));
      final Uint8List rawBytes =
          ContentAddressing.computeSha256Bytes(utf8.encode(input));

      expect(fromString, equals(expected));
      expect(fromBytes, equals(expected));
      expect(ContentAddressing.bytesToHex(rawBytes), equals(expected));
    });

    test(
        'computes exact SHA-256 for multi-block NIST vector "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"',
        () {
      const String input =
          'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq';
      const String expected =
          '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1';

      final String fromString = ContentAddressing.computeSha256String(input);
      final String fromBytes =
          ContentAddressing.computeSha256Hex(utf8.encode(input));
      final Uint8List rawBytes =
          ContentAddressing.computeSha256Bytes(utf8.encode(input));

      expect(fromString, equals(expected));
      expect(fromBytes, equals(expected));
      expect(ContentAddressing.bytesToHex(rawBytes), equals(expected));
    });

    test('FileIngestionHelper delegates hashing methods to ContentAddressing',
        () {
      const String input = 'abc';
      const String expected =
          'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad';

      expect(FileIngestionHelper.computeSha256String(input), equals(expected));
      expect(
        FileIngestionHelper.computeSha256Hex(utf8.encode(input)),
        equals(expected),
      );
      expect(
        ContentAddressing.bytesToHex(
          FileIngestionHelper.computeSha256Bytes(utf8.encode(input)),
        ),
        equals(expected),
      );
    });

    test('FileIngestionHelper.createFromBytes content addresses properly', () {
      final Uint8List payload = Uint8List.fromList(utf8.encode('hello world'));
      final String expectedHash = ContentAddressing.computeSha256Hex(payload);

      final AttachmentItem item = FileIngestionHelper.createFromBytes(
        filename: 'note.md',
        bytes: payload,
      );

      expect(item.name, equals('note.md'));
      expect(item.mimeType, equals('text/markdown'));
      expect(item.sizeBytes, equals(payload.length));
      expect(item.contentHash, equals(expectedHash));
      expect(item.id, equals('att_${expectedHash.substring(0, 16)}'));

      final Uint8List? stored =
          AttachmentStoreService.instance.tryGetBytesFor(item);
      expect(stored, isNotNull);
      expect(stored, equals(payload));
    });

    test(
        'computeWorkspaceFileSha256 produces byte-identical hash from ProjectFileItem',
        () {
      const String text = 'fn main() { println!("ferrisLM"); }';
      final String expectedHash = ContentAddressing.computeSha256String(text);

      final ProjectFileItem fileItem = ProjectFileItem(
        path: 'src/main.rs',
        name: 'main.rs',
        isDirectory: false,
        content: text,
        sizeBytes: text.length,
      );

      final String actualHash = computeWorkspaceFileSha256(fileItem);
      expect(actualHash, equals(expectedHash));
    });

    test('EmptyAttachmentPayloadException thrown on empty media attachments',
        () {
      expect(
        () => FileIngestionHelper.createImageAttachment(
          filename: 'empty.png',
          pngBytes: Uint8List(0),
        ),
        throwsA(isA<EmptyAttachmentPayloadException>()),
      );
      expect(
        () => FileIngestionHelper.createVideoAttachment(
          filename: 'empty.mp4',
          videoBytes: Uint8List(0),
        ),
        throwsA(isA<EmptyAttachmentPayloadException>()),
      );
      expect(
        () => FileIngestionHelper.createAudioAttachment(
          filename: 'empty.wav',
          audioBytes: Uint8List(0),
        ),
        throwsA(isA<EmptyAttachmentPayloadException>()),
      );
    });

    test(
        'persistAttachmentToDiskOrDb, loadAttachmentFromDiskOrDb, and exportAttachmentFile persist and reload bytes cleanly',
        () async {
      final Uint8List data =
          Uint8List.fromList(utf8.encode('persistent attachment payload'));
      final String hash = ContentAddressing.computeSha256Hex(data);
      const String id = 'att_persist_verify_01';

      persistAttachmentToDiskOrDb(
        id: id,
        contentHash: hash,
        filename: 'verify.txt',
        mimeType: 'text/plain',
        bytes: data,
      );

      expect(hasAttachmentOnDiskOrDb(id), isTrue);
      expect(hasAttachmentOnDiskOrDb(hash), isTrue);

      final Uint8List? loaded = loadAttachmentFromDiskOrDb(
        id: id,
        contentHash: hash,
      );
      expect(loaded, equals(data));

      final String exportedPath = await exportAttachmentFile(
        filename: 'verify_export.txt',
        mimeType: 'text/plain',
        bytes: data,
      );
      final File exportedFile = File(exportedPath);
      expect(exportedFile.existsSync(), isTrue);
      expect(exportedFile.readAsBytesSync(), equals(data));
    });
  });
}
