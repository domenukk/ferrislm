import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import '../../features/composer/models/attachment_item.dart';
import '../utils/file_ingestion_helper.dart';
import 'file_picker_service.dart';

const String _kInputTypeFile = 'file';
const String _kEventChange = 'change';
const String _kEventCancel = 'cancel';

class _WebFilePickerService implements FilePickerService {
  @override
  Future<List<AttachmentItem>> pickFiles({String? accept}) async {
    if (FilePickerService.debugOverrideFiles != null) {
      return FilePickerService.debugOverrideFiles!;
    }

    final Completer<List<AttachmentItem>> completer =
        Completer<List<AttachmentItem>>();
    final web.HTMLInputElement input = web.HTMLInputElement()
      ..type = _kInputTypeFile
      ..multiple = true;
    if (accept != null && accept.isNotEmpty) {
      input.accept = accept;
    }

    input.addEventListener(
      _kEventCancel,
      (web.Event _) {
        if (!completer.isCompleted) {
          completer.complete(const <AttachmentItem>[]);
        }
      }.toJS,
    );

    input.addEventListener(
      _kEventChange,
      (web.Event _) {
        unawaited(_readSelectedFiles(input, completer));
      }.toJS,
    );

    input.click();
    return completer.future;
  }

  Future<void> _readSelectedFiles(
    web.HTMLInputElement input,
    Completer<List<AttachmentItem>> completer,
  ) async {
    final web.FileList? files = input.files;
    if (files == null || files.length == 0) {
      if (!completer.isCompleted) {
        completer.complete(const <AttachmentItem>[]);
      }
      return;
    }

    final List<AttachmentItem> results = <AttachmentItem>[];
    for (int i = 0; i < files.length; i++) {
      final web.File? file = files.item(i);
      if (file == null) {
        continue;
      }
      final Uint8List bytes = await _readWebFileBytes(file);
      if (bytes.isNotEmpty) {
        final AttachmentItem item = FileIngestionHelper.createFromBytes(
          filename: file.name,
          bytes: bytes,
          mimeTypeOverride: file.type.isNotEmpty ? file.type : null,
        );
        results.add(item);
      }
    }

    if (!completer.isCompleted) {
      completer.complete(results);
    }
  }

  Future<Uint8List> _readWebFileBytes(web.File file) async {
    try {
      final JSArrayBuffer arrayBuffer = await file.arrayBuffer().toDart;
      return arrayBuffer.toDart.asUint8List();
    } catch (err, stackTrace) {
      debugPrint(
        '[WebFilePicker] File.arrayBuffer() failed reading ${file.name}, falling back to FileReader: $err\n$stackTrace',
      );
      return _readViaFileReader(file);
    }
  }

  Future<Uint8List> _readViaFileReader(web.File file) {
    final Completer<Uint8List> readCompleter = Completer<Uint8List>();
    final web.FileReader reader = web.FileReader();
    reader.onloadend = (web.ProgressEvent _) {
      if (readCompleter.isCompleted) {
        return;
      }
      final JSAny? raw = reader.result;
      if (raw != null && raw.isA<JSArrayBuffer>()) {
        readCompleter.complete((raw as JSArrayBuffer).toDart.asUint8List());
      } else if (raw != null && raw.isA<JSUint8Array>()) {
        readCompleter.complete((raw as JSUint8Array).toDart);
      } else {
        readCompleter.complete(Uint8List(0));
      }
    }.toJS;
    reader.onerror = (web.Event event) {
      debugPrint(
        '[WebFilePicker] FileReader error reading ${file.name}: $event',
      );
      if (!readCompleter.isCompleted) {
        readCompleter.complete(Uint8List(0));
      }
    }.toJS;
    reader.readAsArrayBuffer(file);
    return readCompleter.future;
  }
}

FilePickerService createFilePickerService() => _WebFilePickerService();
