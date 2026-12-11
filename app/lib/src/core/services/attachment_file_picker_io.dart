import 'dart:typed_data';

import 'attachment_file_picker.dart';

/// IO stub for browser `<input type="file" capture="...">` picker; returns `null` so
/// `PlatformAttachmentFilePicker` uses the native `com.ferrislm.app/camera_capture` channel
/// or `FilePicker`.
Future<AttachmentPickOutcome?> pickWithBrowserCaptureInput(
  AttachmentPickKind kind,
) async {
  return null;
}

/// Dummy byte helper to keep unused import analyzer happy.
Uint8List? debugUnusedBytes(Uint8List? input) => input;
