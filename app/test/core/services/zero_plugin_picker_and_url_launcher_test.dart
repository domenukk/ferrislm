import 'dart:io';

import 'package:ferrislm_app/src/core/services/attachment_file_picker.dart';
import 'package:ferrislm_app/src/core/services/file_picker_service.dart';
import 'package:ferrislm_app/src/core/services/native_file_dialog_service.dart';
import 'package:ferrislm_app/src/core/services/url_launcher_service.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  tearDown(() {
    UrlLauncherService.debugOverrideLauncher = null;
    NativeFileDialogService.debugOverridePickFiles = null;
    NativeFileDialogService.debugOverridePickDirectory = null;
    NativeFileDialogService.debugOverrideSaveFile = null;
    FilePickerService.debugOverrideFiles = null;
  });

  group('Zero native Flutter plugins (Windows Developer Mode-free build)', () {
    test(
      'pubspec.yaml and Windows generated_plugins.cmake contain zero third-party native plugins',
      () {
        final String pubspec = File('pubspec.yaml').readAsStringSync();
        expect(
          pubspec.contains('url_launcher:'),
          isFalse,
          reason: 'url_launcher must be removed from app/pubspec.yaml',
        );
        expect(
          pubspec.contains('file_picker:'),
          isFalse,
          reason: 'file_picker must be removed from app/pubspec.yaml',
        );

        final File winPluginsCmake = File(
          'windows/flutter/generated_plugins.cmake',
        );
        expect(winPluginsCmake.existsSync(), isTrue);
        final String cmakeText = winPluginsCmake.readAsStringSync();
        expect(
          cmakeText.contains('url_launcher'),
          isFalse,
          reason: 'Windows CMake must not reference url_launcher_windows',
        );
        expect(
          cmakeText.contains('file_picker'),
          isFalse,
          reason: 'Windows CMake must not reference file_picker',
        );
        expect(
          RegExp(r'list\(APPEND FLUTTER_PLUGIN_LIST\s*\)').hasMatch(cmakeText),
          isTrue,
          reason: 'FLUTTER_PLUGIN_LIST must be empty on Windows',
        );
      },
    );

    test(
      'UrlLauncherService rejects unsafe schemes and dispatches externalApplication vs externalNonBrowserApplication',
      () async {
        // Without override and without loaded libflm_ffi in headless test process:
        expect(
          await UrlLauncherService.launch(Uri.parse('javascript:alert(1)')),
          isFalse,
        );
        expect(
          await UrlLauncherService.launch(
            Uri.parse('https://ferrislm.com'),
            mode: UrlLaunchMode.externalNonBrowserApplication,
          ),
          isFalse,
        );

        final List<(Uri, UrlLaunchMode)> recorded = <(Uri, UrlLaunchMode)>[];
        UrlLauncherService.debugOverrideLauncher =
            (Uri uri, UrlLaunchMode mode) async {
          recorded.add((uri, mode));
          return true;
        };

        expect(
          await UrlLauncherService.launch(
            Uri.parse('https://ferrislm.com/docs'),
          ),
          isTrue,
        );
        expect(
          await UrlLauncherService.launch(
            Uri.parse('vscode://file/workspace/main.rs:10:1'),
            mode: UrlLaunchMode.externalNonBrowserApplication,
          ),
          isTrue,
        );
        expect(recorded.length, 2);
        expect(recorded[0].$2, UrlLaunchMode.externalApplication);
        expect(recorded[1].$2, UrlLaunchMode.externalNonBrowserApplication);
      },
    );

    test(
      'NativeFileDialogService backs FilePickerService, AttachmentFilePicker, pickDirectory, and saveFile',
      () async {
        final Uint8List pngStub = Uint8List.fromList(<int>[
          0x89,
          0x50,
          0x4E,
          0x47,
          0x0D,
          0x0A,
          0x1A,
          0x0A,
        ]);
        NativeFileDialogService.debugOverridePickFiles = ({
          String? dialogTitle,
          NativeFileFilter filter = NativeFileFilter.any,
          List<String> allowedExtensions = const <String>[],
          bool allowMultiple = true,
          bool withData = true,
        }) async {
          return <PickedPlatformFile>[
            PickedPlatformFile(
              name: 'diagram.png',
              path: '/tmp/diagram.png',
              bytes: pngStub,
            ),
          ];
        };

        final items = await FilePickerService().pickFiles();
        expect(items.length, 1);
        expect(items.first.name, 'diagram.png');

        const picker = PlatformAttachmentFilePicker();
        final outcome = await picker.pick(AttachmentPickKind.image);
        expect(outcome, isA<AttachmentPicked>());
        final picked = (outcome as AttachmentPicked).file;
        expect(picked.name, 'diagram.png');
        expect(picked.bytes, equals(pngStub));

        NativeFileDialogService.debugOverridePickDirectory = ({
          String? dialogTitle,
        }) async =>
            '/tmp/models';
        expect(
          await NativeFileDialogService.pickDirectory(dialogTitle: 'Models'),
          '/tmp/models',
        );

        Uri? savedTarget;
        NativeFileDialogService.debugOverrideSaveFile = ({
          String? dialogTitle,
          required String fileName,
          required Uint8List bytes,
        }) async {
          savedTarget = Uri.file('/tmp/$fileName');
          return savedTarget;
        };
        final Uri? saved = await NativeFileDialogService.saveFile(
          fileName: 'export.md',
          bytes: Uint8List.fromList(<int>[1, 2, 3]),
        );
        expect(saved, equals(Uri.file('/tmp/export.md')));
      },
    );

    test(
      'first-party mobile/web/desktop native handlers avoid silent drops and broken blob revokes',
      () {
        final String swiftPlugin = File(
          'ios/Runner/PlatformPickerLauncherPlugin.swift',
        ).readAsStringSync();
        expect(
          swiftPlugin.contains('private static var shared'),
          isTrue,
          reason:
              'iOS plugin must retain its registered instance so MethodChannel handlers do not deallocate',
        );
        expect(
          swiftPlugin.contains('[weak instance]'),
          isFalse,
          reason:
              'weak capture of an unretained local instance drops all calls',
        );
        expect(
          swiftPlugin.contains('allowedExtensions'),
          isTrue,
          reason: 'iOS picker must map custom allowedExtensions to UTType',
        );

        final String kotlinPlugin = File(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/PlatformPickerLauncherPlugin.kt',
        ).readAsStringSync();
        expect(
          kotlinPlugin.contains('ARG_ALLOWED_EXTENSIONS'),
          isTrue,
          reason: 'Android picker must map allowedExtensions to MIME types',
        );
        expect(
          kotlinPlugin.contains('catch (err: SecurityException)'),
          isTrue,
          reason:
              'Android IO executor must report SecurityException back to MethodChannel.Result',
        );

        final String webDialog = File(
          'lib/src/core/services/native_file_dialog_web.dart',
        ).readAsStringSync();
        expect(
          webDialog.contains('Timer('),
          isTrue,
          reason:
              'Web blob save must defer revokeObjectURL so browser download does not race',
        );
      },
    );
  });
}
