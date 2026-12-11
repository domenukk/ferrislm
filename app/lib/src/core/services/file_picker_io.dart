import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';

import '../../features/composer/models/attachment_item.dart';
import '../utils/file_ingestion_helper.dart';
import 'file_picker_service.dart';

class _IoFilePickerService implements FilePickerService {
  @override
  Future<List<AttachmentItem>> pickFiles({String? accept}) async {
    if (FilePickerService.debugOverrideFiles != null) {
      return FilePickerService.debugOverrideFiles!;
    }
    try {
      final List<PlatformFile> files = await FilePicker.pickFiles();
      if (files.isEmpty) {
        return <AttachmentItem>[];
      }
      final List<AttachmentItem> items = <AttachmentItem>[];
      for (final PlatformFile file in files) {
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
    } catch (err, stackTrace) {
      debugPrint(
        '[_IoFilePickerService] FilePicker.platform.pickFiles unavailable in environment: $err\n$stackTrace',
      );
      return <AttachmentItem>[];
    }
  }
}

FilePickerService createFilePickerService() => _IoFilePickerService();
