import 'dart:typed_data';

import '../../../core/services/native_file_dialog_service.dart';

Future<bool> savePlatformStateArchive({
  required Uint8List bytes,
  required String dialogTitle,
  required String fileName,
}) async {
  final Uri? saved = await NativeFileDialogService.saveFile(
    dialogTitle: dialogTitle,
    fileName: fileName,
    bytes: bytes,
  );
  return saved != null;
}
