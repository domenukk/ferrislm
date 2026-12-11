import 'dart:typed_data';

Future<void> persistAttachmentToDiskOrDb({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async {}

Future<void> flushAttachmentStoreIo() async {}

void clearAttachmentIoMemoryCacheForTesting() {}

Future<void> persistAttachmentToDiskOrDbAsync({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async {}

Uint8List? loadAttachmentFromDiskOrDb({
  required String id,
  required String contentHash,
}) =>
    null;

Future<Uint8List?> loadAttachmentFromDiskOrDbAsync({
  required String id,
  required String contentHash,
}) async =>
    null;

bool hasAttachmentOnDiskOrDb(String idOrHash) => false;

Future<bool> hasAttachmentOnDiskOrDbAsync(String idOrHash) async => false;

Future<String> exportAttachmentFile({
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async =>
    filename;
