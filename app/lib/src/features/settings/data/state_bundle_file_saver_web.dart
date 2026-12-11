import 'dart:typed_data';

import 'package:file_picker/file_picker.dart' show FilePicker;

Future<bool> savePlatformStateArchive({
  required Uint8List bytes,
  required String dialogTitle,
  required String fileName,
}) async {
  await FilePicker.saveFile(
    dialogTitle: dialogTitle,
    fileName: fileName,
    bytes: bytes,
  );
  return true;
}
