import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/composer/models/attachment_item.dart';
import 'file_picker_stub.dart'
    if (dart.library.io) 'file_picker_io.dart'
    if (dart.library.js_interop) 'file_picker_web.dart';

/// Riverpod provider exposing the cross-platform [FilePickerService].
final Provider<FilePickerService> filePickerServiceProvider =
    Provider<FilePickerService>((Ref _) => FilePickerService());

/// Cross-platform file picker service supporting Web (`<input type="file">`) and Native/Test targets.
abstract interface class FilePickerService {
  /// Optional test hook allowing widget tests to inject picked attachments deterministically.
  static List<AttachmentItem>? debugOverrideFiles;

  /// Creates the platform-specific implementation.
  factory FilePickerService() => createFilePickerService();

  /// Opens the system file chooser dialog and returns content-addressed [AttachmentItem]s.
  Future<List<AttachmentItem>> pickFiles({String? accept});
}
