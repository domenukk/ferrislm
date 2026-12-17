import 'dart:typed_data';

import 'native_file_dialog_service.dart';

Future<List<PickedPlatformFile>> platformPickFiles({
  String? dialogTitle,
  required NativeFileFilter filter,
  required List<String> allowedExtensions,
  required bool allowMultiple,
  required bool withData,
}) async =>
    const <PickedPlatformFile>[];

Future<String?> platformPickDirectory({String? dialogTitle}) async => null;

Future<Uri?> platformSaveFile({
  String? dialogTitle,
  required String fileName,
  required Uint8List bytes,
}) async =>
    null;
