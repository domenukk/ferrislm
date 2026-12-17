@TestOn('browser')
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:ferrislm_app/src/core/services/native_file_dialog_service.dart';
import 'package:ferrislm_app/src/core/services/url_launcher_service.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:web/web.dart' as web;

/// Wraps a Dart callback taking the JS receiver (`this`) without requiring Dart 3.6 `toJSCaptureThis`.
JSFunction _bindJsThisCallback(void Function(JSObject self) fn) {
  final JSFunction jsFunctionCtor = globalContext.getProperty<JSFunction>(
    'Function'.toJS,
  );
  final JSFunction factory = jsFunctionCtor.callAsFunction(
    null,
    'cb'.toJS,
    'return function() { return cb(this); };'.toJS,
  )! as JSFunction;
  return factory.callAsFunction(null, fn.toJS)! as JSFunction;
}

void main() {
  group(
    'Live browser verification for native_file_dialog_web & url_launcher_web',
    () {
      test(
        'UrlLauncherService calls browser window.open with noopener,noreferrer and enforces scheme guards',
        () async {
          final List<String> opened = <String>[];
          final JSFunction? originalOpen = web.window.getProperty<JSFunction?>(
            'open'.toJS,
          );
          web.window.setProperty(
            'open'.toJS,
            ((JSAny? url, JSAny? target, JSAny? features) {
              opened.add(
                '${url.dartify()}|${target.dartify()}|${features.dartify()}',
              );
              return null;
            }).toJS,
          );
          try {
            expect(
              await UrlLauncherService.launch(Uri.parse('javascript:alert(1)')),
              isFalse,
            );
            expect(
              await UrlLauncherService.launch(
                Uri.parse('https://ferrislm.com/docs'),
                mode: UrlLaunchMode.externalNonBrowserApplication,
              ),
              isFalse,
            );
            expect(opened, isEmpty);

            expect(
              await UrlLauncherService.launch(
                Uri.parse('https://ferrislm.com/docs?web=1'),
              ),
              isTrue,
            );
            expect(
              await UrlLauncherService.launch(
                Uri.parse('vscode://file/workspace/main.rs:12:1'),
                mode: UrlLaunchMode.externalNonBrowserApplication,
              ),
              isTrue,
            );
            expect(opened, <String>[
              'https://ferrislm.com/docs?web=1|_blank|noopener,noreferrer',
              'vscode://file/workspace/main.rs:12:1|_blank|noopener,noreferrer',
            ]);
          } finally {
            if (originalOpen != null) {
              web.window.setProperty('open'.toJS, originalOpen);
            }
          }
        },
      );

      test(
        'NativeFileDialogService.saveFile creates a fetchable Blob URL, clicks anchor download, and defers revokeObjectURL',
        () async {
          final List<String> createdUrls = <String>[];
          final List<String> revokedUrls = <String>[];
          final List<String> clickedDownloads = <String>[];

          final JSObject urlCtor = globalContext.getProperty<JSObject>(
            'URL'.toJS,
          );
          final JSFunction origCreate = urlCtor.getProperty<JSFunction>(
            'createObjectURL'.toJS,
          );
          final JSFunction origRevoke = urlCtor.getProperty<JSFunction>(
            'revokeObjectURL'.toJS,
          );
          final JSObject anchorProto = globalContext
              .getProperty<JSObject>('HTMLAnchorElement'.toJS)
              .getProperty<JSObject>('prototype'.toJS);
          final JSFunction origClick = anchorProto.getProperty<JSFunction>(
            'click'.toJS,
          );

          urlCtor.setProperty(
            'createObjectURL'.toJS,
            ((JSAny? blob) {
              final JSString realUrl =
                  origCreate.callAsFunction(urlCtor, blob)! as JSString;
              final String urlStr = realUrl.toDart;
              createdUrls.add(urlStr);
              return realUrl;
            }).toJS,
          );
          urlCtor.setProperty(
            'revokeObjectURL'.toJS,
            ((JSAny? url) {
              final String urlStr = (url! as JSString).toDart;
              revokedUrls.add(urlStr);
              origRevoke.callAsFunction(urlCtor, url);
            }).toJS,
          );
          anchorProto.setProperty(
            'click'.toJS,
            _bindJsThisCallback((JSObject self) {
              final String dl =
                  self.getProperty<JSString?>('download'.toJS)?.toDart ?? '';
              final String href =
                  self.getProperty<JSString?>('href'.toJS)?.toDart ?? '';
              clickedDownloads.add('$dl|$href');
            }),
          );

          try {
            final Uint8List payload = Uint8List.fromList(
              'ferrisLM web save payload'.codeUnits,
            );
            final Uri? saved = await NativeFileDialogService.saveFile(
              fileName: 'web_verified_export.txt',
              bytes: payload,
            );
            expect(saved, Uri.parse('blob:web_verified_export.txt'));
            expect(createdUrls.length, 1);
            expect(clickedDownloads.length, 1);
            expect(
              clickedDownloads.single,
              'web_verified_export.txt|${createdUrls.single}',
            );
            expect(
              revokedUrls,
              isEmpty,
              reason:
                  'revokeObjectURL must be deferred so browser download fetch does not abort',
            );

            final web.Response fetched =
                await web.window.fetch(createdUrls.single.toJS).toDart;
            final String fetchedText = (await fetched.text().toDart).toDart;
            expect(fetchedText, 'ferrisLM web save payload');

            await Future<void>.delayed(const Duration(milliseconds: 1200));
            expect(revokedUrls, equals(createdUrls));
          } finally {
            urlCtor.setProperty('createObjectURL'.toJS, origCreate);
            urlCtor.setProperty('revokeObjectURL'.toJS, origRevoke);
            anchorProto.setProperty('click'.toJS, origClick);
          }
        },
      );

      test(
        'NativeFileDialogService.pickFiles handles real HTMLInputElement change (File.arrayBuffer) and cancel events',
        () async {
          final JSObject inputProto = globalContext
              .getProperty<JSObject>('HTMLInputElement'.toJS)
              .getProperty<JSObject>('prototype'.toJS);
          final JSFunction origInputClick = inputProto.getProperty<JSFunction>(
            'click'.toJS,
          );
          bool simulateCancel = false;
          String? capturedAccept;
          bool? capturedMultiple;

          inputProto.setProperty(
            'click'.toJS,
            _bindJsThisCallback((JSObject self) {
              final web.HTMLInputElement input = self as web.HTMLInputElement;
              capturedAccept = input.accept;
              capturedMultiple = input.multiple;
              if (simulateCancel) {
                input.dispatchEvent(web.Event('cancel'));
              } else {
                final web.DataTransfer dt = web.DataTransfer();
                final web.File fakeFile = web.File(
                  <JSAny>['live chrome file bytes'.toJS].toJS,
                  'chrome_live_note.txt',
                  web.FilePropertyBag(type: 'text/plain'),
                );
                dt.items.add(fakeFile);
                input.files = dt.files;
                input.dispatchEvent(web.Event('change'));
              }
            }),
          );

          try {
            simulateCancel = false;
            final List<PickedPlatformFile> picked =
                await NativeFileDialogService.pickFiles(
              filter: NativeFileFilter.custom,
              allowedExtensions: const <String>['txt', 'md'],
              allowMultiple: true,
              withData: true,
            );
            expect(capturedAccept, '.txt,.md');
            expect(capturedMultiple, isTrue);
            expect(picked.length, 1);
            expect(picked.single.name, 'chrome_live_note.txt');
            expect(
              String.fromCharCodes(picked.single.bytes!),
              'live chrome file bytes',
            );

            simulateCancel = true;
            final List<PickedPlatformFile> cancelled =
                await NativeFileDialogService.pickFiles(
              filter: NativeFileFilter.image,
              allowMultiple: false,
            );
            expect(capturedAccept, 'image/*');
            expect(capturedMultiple, isFalse);
            expect(cancelled, isEmpty);
          } finally {
            inputProto.setProperty('click'.toJS, origInputClick);
          }
        },
      );
    },
  );
}
