import 'dart:io' show Directory, FileSystemException;

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform, kIsWeb;
import 'package:flutter/services.dart' show MissingPluginException;

import '../services/native_file_dialog_service.dart';
import '../services/workspace_service.dart'
    show WorkspaceRootAccess, WorkspaceRootKind;
import 'storage_access_bridge.dart' show PickedFolder;

/// Typed failure raised when the desktop directory dialog cannot run.
///
/// On Linux `file_picker` shells out to `zenity`, `qarma`, or `kdialog`; when
/// none is installed the plugin throws, and that is surfaced here instead of
/// being mistaken for a cancelled dialog.
final class DesktopFolderPickerException implements Exception {
  /// Human readable cause reported by the underlying plugin.
  final String detail;

  const DesktopFolderPickerException(this.detail);

  @override
  String toString() => 'DesktopFolderPickerException: $detail';
}

/// Directory chooser for desktop targets without a native storage plugin.
abstract interface class DesktopFolderPicker {
  /// Whether this picker can open a dialog on the current platform.
  bool get isSupported;

  /// Opens the dialog and returns the chosen absolute path, or `null` on cancel.
  Future<String?> pickDirectory();
}

/// Dialog title shown by the desktop directory chooser.
const String desktopFolderPickerDialogTitle = 'Choose a workspace folder';

/// [DesktopFolderPicker] backed by the `file_picker` plugin on Linux/Windows.
final class FilePickerFolderPicker implements DesktopFolderPicker {
  const FilePickerFolderPicker();

  @override
  bool get isSupported {
    if (kIsWeb) return false;
    return switch (defaultTargetPlatform) {
      TargetPlatform.linux || TargetPlatform.windows => true,
      TargetPlatform.android ||
      TargetPlatform.iOS ||
      TargetPlatform.macOS ||
      TargetPlatform.fuchsia =>
        false,
    };
  }

  @override
  Future<String?> pickDirectory() async {
    if (!isSupported) {
      throw DesktopFolderPickerException(
        'file_picker directory dialogs are not wired for '
        '${defaultTargetPlatform.name}',
      );
    }
    try {
      return await NativeFileDialogService.pickDirectory(
        dialogTitle: desktopFolderPickerDialogTitle,
      );
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[DesktopFolderPicker] pickDirectory unavailable: $err\n$stackTrace',
      );
      throw DesktopFolderPickerException(err.message ?? err.toString());
    } on UnimplementedError catch (err, stackTrace) {
      debugPrint(
        '[DesktopFolderPicker] getDirectoryPath unimplemented: $err\n$stackTrace',
      );
      throw DesktopFolderPickerException(err.message ?? err.toString());
    } on Exception catch (err, stackTrace) {
      debugPrint(
        '[DesktopFolderPicker] getDirectoryPath failed: $err\n$stackTrace',
      );
      throw DesktopFolderPickerException(err.toString());
    }
  }
}

/// Probe directory name used to test whether a picked folder accepts writes.
const String _writeProbePrefix = '.flm_write_probe_';

/// Checks real write access by creating and removing a temporary sub directory.
Future<bool> probeDirectoryWritable(String path) async {
  try {
    final probe = await Directory(path).createTemp(_writeProbePrefix);
    await probe.delete();
    return true;
  } on FileSystemException catch (err, stackTrace) {
    debugPrint(
      '[DesktopFolderPicker] probeDirectoryWritable($path) failed: $err\n$stackTrace',
    );
    return false;
  }
}

/// Last non-empty path segment for either `/` or `\` separated paths.
String folderDisplayName(String path) {
  final segments = path.split(RegExp(r'[\\/]+')).where((s) => s.isNotEmpty);
  return segments.isEmpty ? path : segments.last;
}

/// Runs [picker] and describes the result as a `native_fs` user-granted root.
///
/// Returns `null` when the dialog was cancelled. Writability is measured with
/// [probeDirectoryWritable] rather than assumed.
Future<PickedFolder?> pickDesktopFolder(DesktopFolderPicker picker) async {
  final path = await picker.pickDirectory();
  if (path == null) return null;
  if (!await Directory(path).exists()) {
    throw DesktopFolderPickerException(
      'picked path is not an existing directory: $path',
    );
  }
  return PickedFolder(
    kind: WorkspaceRootKind.userGrantedFolder,
    access: WorkspaceRootAccess.nativeFs,
    pathOrUri: path,
    displayName: folderDisplayName(path),
    writable: await probeDirectoryWritable(path),
  );
}
