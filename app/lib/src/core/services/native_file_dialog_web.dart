import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'native_file_dialog_service.dart';

const String _kInputTypeFile = 'file';
const String _kEventChange = 'change';
const String _kEventCancel = 'cancel';
const String _kOctetStreamMime = 'application/octet-stream';

Future<List<PickedPlatformFile>> platformPickFiles({
  String? dialogTitle,
  required NativeFileFilter filter,
  required List<String> allowedExtensions,
  required bool allowMultiple,
  required bool withData,
}) {
  final Completer<List<PickedPlatformFile>> completer =
      Completer<List<PickedPlatformFile>>();
  final web.HTMLInputElement input = web.HTMLInputElement()
    ..type = _kInputTypeFile
    ..multiple = allowMultiple;
  final String accept = filter.resolveBrowserAccept(allowedExtensions);
  if (accept.isNotEmpty) {
    input.accept = accept;
  }

  input.addEventListener(
    _kEventCancel,
    (web.Event _) {
      if (!completer.isCompleted) {
        completer.complete(const <PickedPlatformFile>[]);
      }
    }.toJS,
  );

  input.addEventListener(
    _kEventChange,
    (web.Event _) {
      unawaited(_readWebFiles(input, withData, completer));
    }.toJS,
  );

  input.click();
  return completer.future;
}

Future<void> _readWebFiles(
  web.HTMLInputElement input,
  bool withData,
  Completer<List<PickedPlatformFile>> completer,
) async {
  final web.FileList? files = input.files;
  if (files == null || files.length == 0) {
    if (!completer.isCompleted) {
      completer.complete(const <PickedPlatformFile>[]);
    }
    return;
  }
  final List<PickedPlatformFile> out = <PickedPlatformFile>[];
  for (int i = 0; i < files.length; i++) {
    final web.File? file = files.item(i);
    if (file == null) {
      continue;
    }
    final Uint8List? bytes = withData ? await _readWebFileBytes(file) : null;
    out.add(
      PickedPlatformFile(
        name: file.name,
        bytes: bytes,
        lazyReader: () => _readWebFileBytes(file),
      ),
    );
  }
  if (!completer.isCompleted) {
    completer.complete(out);
  }
}

Future<Uint8List> _readWebFileBytes(web.File file) async {
  try {
    final JSArrayBuffer buf = await file.arrayBuffer().toDart;
    return buf.toDart.asUint8List();
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[NativeFileDialogWeb] File.arrayBuffer() failed for ${file.name}: $err\n$stackTrace',
    );
    return Uint8List(0);
  }
}

Future<String?> platformPickDirectory({String? dialogTitle}) async => null;

Future<Uri?> platformSaveFile({
  String? dialogTitle,
  required String fileName,
  required Uint8List bytes,
}) async {
  final JSUint8Array jsBytes = bytes.toJS;
  final web.Blob blob = web.Blob(
    <JSAny>[jsBytes].toJS,
    web.BlobPropertyBag(type: _kOctetStreamMime),
  );
  final String objectUrl = web.URL.createObjectURL(blob);
  final web.HTMLAnchorElement anchor = web.HTMLAnchorElement()
    ..href = objectUrl
    ..download = fileName;
  anchor.click();
  Timer(const Duration(seconds: 1), () {
    web.URL.revokeObjectURL(objectUrl);
  });
  return Uri.parse('blob:$fileName');
}
