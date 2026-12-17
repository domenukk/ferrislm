import 'package:flutter/foundation.dart';

import 'native_file_dialog_stub.dart'
    if (dart.library.io) 'native_file_dialog_io.dart'
    if (dart.library.js_interop) 'native_file_dialog_web.dart';

const String _kDotPrefix = '.';

/// Strongly-typed file category filter for native OS and Web file dialogs.
enum NativeFileFilter {
  any(
    mimeTypes: <String>[],
    defaultExtensions: <String>[],
    browserAccept: '',
  ),
  image(
    mimeTypes: <String>['image/*'],
    defaultExtensions: <String>['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp'],
    browserAccept: 'image/*',
  ),
  video(
    mimeTypes: <String>['video/*'],
    defaultExtensions: <String>['mp4', 'webm', 'mov', 'mkv', 'm4v'],
    browserAccept: 'video/*',
  ),
  audio(
    mimeTypes: <String>['audio/*'],
    defaultExtensions: <String>[
      'wav',
      'mp3',
      'm4a',
      'flac',
      'ogg',
      'aac',
      'opus',
    ],
    browserAccept: 'audio/*',
  ),
  custom(
    mimeTypes: <String>[],
    defaultExtensions: <String>[],
    browserAccept: '',
  );

  const NativeFileFilter({
    required this.mimeTypes,
    required this.defaultExtensions,
    required this.browserAccept,
  });

  /// MIME type filters forwarded to Android `ACTION_OPEN_DOCUMENT` / iOS `UIDocumentPickerViewController`.
  final List<String> mimeTypes;

  /// Default lowercase extensions applied on desktop file dialogs when `allowedExtensions` is empty.
  final List<String> defaultExtensions;

  /// HTML `<input type="file" accept="...">` filter for Web.
  final String browserAccept;

  /// Resolves the effective extension list combining [allowedExtensions] with [defaultExtensions].
  List<String> resolveExtensions(List<String> allowedExtensions) {
    if (allowedExtensions.isNotEmpty) {
      return allowedExtensions;
    }
    return defaultExtensions;
  }

  /// Resolves the HTML `<input accept="...">` attribute for Web dialogs.
  String resolveBrowserAccept(List<String> allowedExtensions) {
    if (allowedExtensions.isNotEmpty) {
      return allowedExtensions
          .map(
            (String ext) =>
                ext.startsWith(_kDotPrefix) ? ext : '$_kDotPrefix$ext',
          )
          .join(',');
    }
    return browserAccept;
  }
}

/// Strongly-typed file chosen from a native OS, mobile, or browser file dialog.
@immutable
class PickedPlatformFile {
  final String name;
  final String? path;
  final Uint8List? bytes;
  final Future<Uint8List> Function()? _lazyReader;

  const PickedPlatformFile({
    required this.name,
    this.path,
    this.bytes,
    Future<Uint8List> Function()? lazyReader,
  }) : _lazyReader = lazyReader;

  /// Reads the complete byte payload of this file.
  Future<Uint8List> readAsBytes() async {
    final Uint8List? inline = bytes;
    if (inline != null) {
      return inline;
    }
    final Future<Uint8List> Function()? reader = _lazyReader;
    if (reader != null) {
      return reader();
    }
    return Uint8List(0);
  }
}

/// Cross-platform native file/directory open & save service replacing third-party `file_picker`.
///
/// Backed by `flm-ffi` native OS dialogs on Windows/macOS/Linux, `package:web` on Web, and
/// first-party `com.ferrislm.app/file_picker` `MethodChannel` handlers on Android and iOS.
abstract final class NativeFileDialogService {
  /// Optional deterministic test hook for `pickFiles` / `pickFile`.
  static Future<List<PickedPlatformFile>> Function({
    String? dialogTitle,
    NativeFileFilter filter,
    List<String> allowedExtensions,
    bool allowMultiple,
    bool withData,
  })? debugOverridePickFiles;

  /// Optional deterministic test hook for `pickDirectory`.
  static Future<String?> Function({String? dialogTitle})?
      debugOverridePickDirectory;

  /// Optional deterministic test hook for `saveFile`.
  static Future<Uri?> Function({
    String? dialogTitle,
    required String fileName,
    required Uint8List bytes,
  })? debugOverrideSaveFile;

  /// Opens a file chooser dialog and returns all chosen files (empty list on cancel).
  static Future<List<PickedPlatformFile>> pickFiles({
    String? dialogTitle,
    NativeFileFilter filter = NativeFileFilter.any,
    List<String> allowedExtensions = const <String>[],
    bool allowMultiple = true,
    bool withData = true,
  }) {
    final override = debugOverridePickFiles;
    if (override != null) {
      return override(
        dialogTitle: dialogTitle,
        filter: filter,
        allowedExtensions: allowedExtensions,
        allowMultiple: allowMultiple,
        withData: withData,
      );
    }
    return platformPickFiles(
      dialogTitle: dialogTitle,
      filter: filter,
      allowedExtensions: allowedExtensions,
      allowMultiple: allowMultiple,
      withData: withData,
    );
  }

  /// Opens a single-file chooser dialog (`null` on cancel).
  static Future<PickedPlatformFile?> pickFile({
    String? dialogTitle,
    NativeFileFilter filter = NativeFileFilter.any,
    List<String> allowedExtensions = const <String>[],
    bool withData = true,
  }) async {
    final List<PickedPlatformFile> picked = await pickFiles(
      dialogTitle: dialogTitle,
      filter: filter,
      allowedExtensions: allowedExtensions,
      allowMultiple: false,
      withData: withData,
    );
    return picked.isEmpty ? null : picked.first;
  }

  /// Opens a folder chooser dialog and returns the selected directory path (`null` on cancel).
  static Future<String?> pickDirectory({String? dialogTitle}) {
    final override = debugOverridePickDirectory;
    if (override != null) {
      return override(dialogTitle: dialogTitle);
    }
    return platformPickDirectory(dialogTitle: dialogTitle);
  }

  /// Opens a save dialog / export sheet and writes [bytes] under [fileName] (`null` on cancel).
  static Future<Uri?> saveFile({
    String? dialogTitle,
    required String fileName,
    required Uint8List bytes,
  }) {
    final override = debugOverrideSaveFile;
    if (override != null) {
      return override(
        dialogTitle: dialogTitle,
        fileName: fileName,
        bytes: bytes,
      );
    }
    return platformSaveFile(
      dialogTitle: dialogTitle,
      fileName: fileName,
      bytes: bytes,
    );
  }
}
