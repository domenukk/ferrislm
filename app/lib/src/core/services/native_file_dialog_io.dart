import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';

import '../../rust/api/keybindings.dart';
import '../../rust/frb_generated.dart';
import 'frb_chat_event_ffi_io.dart';
import 'native_file_dialog_service.dart';

const MethodChannel _kMobileFilePickerChannel = MethodChannel(
  'com.ferrislm.app/file_picker',
);
const String _kMethodPickFiles = 'pickFiles';
const String _kMethodPickDirectory = 'pickDirectory';
const String _kMethodSaveFile = 'saveFile';
const String _kHostPlatformRpcPrefix = '__host_platform__:';
const String _kFieldName = 'name';
const String _kFieldPath = 'path';
const String _kFieldPaths = 'paths';
const String _kFieldBytes = 'bytes';
const String _kDefaultDocumentName = 'document';
const String _kContentUriSchemePrefix = 'content://';

bool _canInvokeDesktopFfi() =>
    RustLib.instance.initialized ||
    DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols;

String _basenameOfPath(String fullPath) {
  final Iterable<String> segments =
      fullPath.split(RegExp(r'[\\/]+')).where((String s) => s.isNotEmpty);
  return segments.isEmpty ? fullPath : segments.last;
}

Future<Map<String, Object?>> _invokeHostPlatformRpc(
  Map<String, Object?> request,
) async {
  if (!_canInvokeDesktopFfi()) {
    throw MissingPluginException(
      'Native flm_ffi host_platform dialog bridge is not initialized',
    );
  }
  final String rawResp = await dispatchKeyAction(
    actionId: '$_kHostPlatformRpcPrefix${jsonEncode(request)}',
  );
  final Object? decoded = jsonDecode(rawResp);
  if (decoded is Map<String, Object?>) {
    return decoded;
  }
  throw const FormatException('Invalid host_platform RPC response');
}

Future<List<PickedPlatformFile>> platformPickFiles({
  String? dialogTitle,
  required NativeFileFilter filter,
  required List<String> allowedExtensions,
  required bool allowMultiple,
  required bool withData,
}) async {
  if (Platform.isAndroid || Platform.isIOS) {
    final List<String> mimes = filter.mimeTypes;
    final List<String> resolvedExts =
        filter.resolveExtensions(allowedExtensions);
    final Object? raw = await _kMobileFilePickerChannel.invokeMethod<Object?>(
      _kMethodPickFiles,
      <String, Object?>{
        'dialogTitle': dialogTitle,
        'mimeTypes': mimes,
        'allowedExtensions': resolvedExts,
        'allowMultiple': allowMultiple,
        'withData': withData,
      },
    );
    if (raw is! List<Object?>) {
      return const <PickedPlatformFile>[];
    }
    final List<PickedPlatformFile> out = <PickedPlatformFile>[];
    for (final Object? entry in raw) {
      if (entry is Map<Object?, Object?>) {
        final String name =
            (entry[_kFieldName] as String?) ?? _kDefaultDocumentName;
        final String? path = entry[_kFieldPath] as String?;
        final Uint8List? bytes = entry[_kFieldBytes] as Uint8List?;
        out.add(
          PickedPlatformFile(
            name: name,
            path: path,
            bytes: bytes,
            lazyReader:
                (path != null && !path.startsWith(_kContentUriSchemePrefix))
                    ? () => File(path).readAsBytes()
                    : null,
          ),
        );
      }
    }
    return out;
  }

  final Map<String, Object?> resp =
      await _invokeHostPlatformRpc(<String, Object?>{
    'op': 'pick_files',
    'dialog_title': dialogTitle,
    'allowed_extensions': filter.resolveExtensions(allowedExtensions),
    'allow_multiple': allowMultiple,
  });
  final Object? rawPaths = resp[_kFieldPaths];
  if (rawPaths is! List<Object?> || rawPaths.isEmpty) {
    return const <PickedPlatformFile>[];
  }
  final List<PickedPlatformFile> results = <PickedPlatformFile>[];
  for (final Object? item in rawPaths) {
    if (item is! String || item.trim().isEmpty) {
      continue;
    }
    final String filePath = item.trim();
    final File diskFile = File(filePath);
    final Uint8List? loadedBytes = (withData && diskFile.existsSync())
        ? await diskFile.readAsBytes()
        : null;
    results.add(
      PickedPlatformFile(
        name: _basenameOfPath(filePath),
        path: filePath,
        bytes: loadedBytes,
        lazyReader: () => diskFile.readAsBytes(),
      ),
    );
  }
  return results;
}

Future<String?> platformPickDirectory({String? dialogTitle}) async {
  if (Platform.isAndroid || Platform.isIOS) {
    return _kMobileFilePickerChannel.invokeMethod<String>(
      _kMethodPickDirectory,
      <String, Object?>{'dialogTitle': dialogTitle},
    );
  }
  final Map<String, Object?> resp =
      await _invokeHostPlatformRpc(<String, Object?>{
    'op': 'pick_directory',
    'dialog_title': dialogTitle,
  });
  final Object? rawPath = resp[_kFieldPath];
  if (rawPath is String && rawPath.trim().isNotEmpty) {
    return rawPath.trim();
  }
  return null;
}

Future<Uri?> platformSaveFile({
  String? dialogTitle,
  required String fileName,
  required Uint8List bytes,
}) async {
  if (Platform.isAndroid || Platform.isIOS) {
    final String? uriStr = await _kMobileFilePickerChannel.invokeMethod<String>(
      _kMethodSaveFile,
      <String, Object?>{
        'dialogTitle': dialogTitle,
        'fileName': fileName,
        'bytes': bytes,
      },
    );
    if (uriStr == null || uriStr.trim().isEmpty) {
      return null;
    }
    return Uri.tryParse(uriStr) ?? Uri.file(uriStr);
  }

  final Map<String, Object?> resp =
      await _invokeHostPlatformRpc(<String, Object?>{
    'op': 'save_file_path',
    'dialog_title': dialogTitle,
    'suggested_name': fileName,
  });
  final Object? rawPath = resp[_kFieldPath];
  if (rawPath is! String || rawPath.trim().isEmpty) {
    return null;
  }
  final File outFile = File(rawPath.trim());
  await outFile.parent.create(recursive: true);
  await outFile.writeAsBytes(bytes, flush: true);
  return outFile.uri;
}
