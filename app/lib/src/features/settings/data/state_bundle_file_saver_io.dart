import 'dart:io';
import 'dart:typed_data';

import '../../../core/services/native_file_dialog_service.dart';

Future<bool> savePlatformStateArchive({
  required Uint8List bytes,
  required String dialogTitle,
  required String fileName,
}) async {
  final Uri? savedUri = await NativeFileDialogService.saveFile(
    dialogTitle: dialogTitle,
    fileName: fileName,
    bytes: bytes,
  );
  if (savedUri == null) {
    return false;
  }
  if (!Platform.isAndroid && !Platform.isIOS && savedUri.scheme == 'file') {
    final File outFile = File.fromUri(savedUri);
    if (!outFile.existsSync() || outFile.lengthSync() != bytes.length) {
      await outFile.parent.create(recursive: true);
      await outFile.writeAsBytes(bytes, flush: true);
    }
  }
  return true;
}
