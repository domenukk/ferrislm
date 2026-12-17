import 'dart:io';

import 'package:flutter/foundation.dart';

import '../../features/composer/models/attachment_item.dart';
import '../utils/file_ingestion_helper.dart';
import 'file_picker_service.dart';
import 'native_file_dialog_service.dart';

class _IoFilePickerService implements FilePickerService {
  @override
  Future<List<AttachmentItem>> pickFiles({String? accept}) async {
    if (FilePickerService.debugOverrideFiles != null) {
      return FilePickerService.debugOverrideFiles!;
    }
    try {
      final List<PickedPlatformFile> files =
          await NativeFileDialogService.pickFiles();
      if (files.isEmpty) {
        return <AttachmentItem>[];
      }
      final List<AttachmentItem> items = <AttachmentItem>[];
      for (final PickedPlatformFile file in files) {
        Uint8List bytes = await file.readAsBytes();
        if (bytes.isEmpty && file.path != null && file.path!.isNotEmpty) {
          final File diskFile = File(file.path!);
          if (diskFile.existsSync()) {
            bytes = await diskFile.readAsBytes();
          }
        }
        if (bytes.isNotEmpty) {
          items.add(
            await FileIngestionHelper.createFromBytesAsync(
              filename: file.name,
              bytes: bytes,
            ),
          );
        }
      }
      return items;
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[_IoFilePickerService] NativeFileDialogService.pickFiles unavailable in environment: $err\n$stackTrace',
      );
      return <AttachmentItem>[];
    }
  }
}

FilePickerService createFilePickerService() => _IoFilePickerService();
