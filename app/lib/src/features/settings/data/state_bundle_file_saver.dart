import 'package:flutter/foundation.dart';

import '../../../core/constants/state_export_import_constants.dart';
import 'state_bundle_file_saver_stub.dart'
    if (dart.library.io) 'state_bundle_file_saver_io.dart'
    if (dart.library.js_interop) 'state_bundle_file_saver_web.dart' as impl;

/// Saves exported `.flmstate` archive bytes to disk (Desktop/Mobile) or triggers a browser download (Web).
abstract final class StateBundleFileSaver {
  /// Optional test hook overriding the platform file save dialog.
  @visibleForTesting
  static Future<bool> Function(Uint8List bytes)? debugSaveOverride;

  /// Prompts the user to save [bytes] as `ferrislm-backup.flmstate`, returning `false` when cancelled.
  static Future<bool> saveExportedArchive(
    Uint8List bytes, {
    String dialogTitle = StateExportImportConstants.saveArchiveDialogTitle,
    String fileName = StateExportImportConstants.defaultArchiveFileName,
  }) {
    final overrideFn = debugSaveOverride;
    if (overrideFn != null) {
      return overrideFn(bytes);
    }
    return impl.savePlatformStateArchive(
      bytes: bytes,
      dialogTitle: dialogTitle,
      fileName: fileName,
    );
  }
}
