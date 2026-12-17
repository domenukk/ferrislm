import 'dart:convert';

import 'package:ferrislm_app/src/core/services/native_file_dialog_service.dart';
import 'package:ferrislm_app/src/core/services/url_launcher_service.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const String _kProbePickFileName = 'flm_android_pick_probe.txt';
const String _kProbePickExpectedBody = 'ferrisLM Android SAF live bytes 2026';
const String _kProbeSaveFileName = 'flm_android_saved_probe.txt';
const String _kProbeSaveBody = 'ferrisLM Android SAF save OK';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('L213.C live Android MethodChannel verification', () {
    testWidgets(
      'UrlLauncherService enforces scheme guards, FLAG_ACTIVITY_REQUIRE_NON_BROWSER, and real ACTION_VIEW launch',
      (WidgetTester tester) async {
        expect(
          await UrlLauncherService.launch(Uri.parse('javascript:alert(1)')),
          isFalse,
          reason:
              'javascript: scheme must be rejected by PlatformPickerLauncherPlugin',
        );

        expect(
          await UrlLauncherService.launch(
            Uri.parse('https://ferrislm.com/docs'),
            mode: UrlLaunchMode.externalNonBrowserApplication,
          ),
          isFalse,
          reason:
              'FLAG_ACTIVITY_REQUIRE_NON_BROWSER must return false when only browsers handle https://ferrislm.com',
        );

        debugPrint('[L213C_STAGE:URL_BROWSER_LAUNCH]');
        final bool launched = await UrlLauncherService.launch(
          Uri.parse('https://ferrislm.com/docs?android=live'),
          mode: UrlLaunchMode.externalApplication,
        );
        expect(
          launched,
          isTrue,
          reason: 'externalApplication https launch must succeed on Android',
        );
        // Give host ADB driver time to observe top browser activity and return app to foreground.
        await Future<void>.delayed(const Duration(seconds: 3));
      },
    );

    testWidgets(
      'NativeFileDialogService exercises live Android SAF pickFiles (read + cancel), saveFile, and pickDirectory',
      (WidgetTester tester) async {
        // 1. Live SAF pickFiles -> select pushed file and verify exact name, content:// URI, and bytes.
        debugPrint('[L213C_STAGE:PICK_FILE_SELECT]');
        final List<PickedPlatformFile> picked =
            await NativeFileDialogService.pickFiles(
          filter: NativeFileFilter.custom,
          allowedExtensions: const <String>['txt'],
          allowMultiple: false,
          withData: true,
        );
        expect(picked.length, 1,
            reason: 'expected 1 file selected from Android SAF');
        expect(picked.single.name, _kProbePickFileName);
        expect(picked.single.path, isNotNull);
        expect(picked.single.path!.startsWith('content://'), isTrue);
        expect(
          utf8.decode(picked.single.bytes ?? Uint8List(0)).trim(),
          _kProbePickExpectedBody,
        );
        debugPrint(
          '[L213C_RESULT:PICK_FILE_OK] uri=${picked.single.path} bytes=${picked.single.bytes?.length}',
        );

        // 2. Live SAF pickFiles -> cancel via BACK returns empty list cleanly.
        debugPrint('[L213C_STAGE:PICK_FILE_CANCEL]');
        final List<PickedPlatformFile> cancelled =
            await NativeFileDialogService.pickFiles(
          filter: NativeFileFilter.custom,
          allowedExtensions: const <String>['txt'],
          allowMultiple: true,
          withData: true,
        );
        expect(cancelled, isEmpty,
            reason: 'BACK on DocumentsUI must return empty list');
        debugPrint('[L213C_RESULT:PICK_FILE_CANCEL_OK]');

        // 3. Live SAF saveFile -> ACTION_CREATE_DOCUMENT writes exact bytes to chosen URI.
        debugPrint('[L213C_STAGE:SAVE_FILE_CONFIRM]');
        final Uri? savedUri = await NativeFileDialogService.saveFile(
          fileName: _kProbeSaveFileName,
          bytes: Uint8List.fromList(utf8.encode(_kProbeSaveBody)),
        );
        expect(savedUri, isNotNull,
            reason: 'Save in DocumentsUI must return non-null content URI');
        expect(savedUri!.scheme, 'content');
        debugPrint('[L213C_RESULT:SAVE_FILE_OK] uri=$savedUri');

        // 4. Live SAF pickDirectory -> ACTION_OPEN_DOCUMENT_TREE select subfolder + persistable URI.
        debugPrint('[L213C_STAGE:PICK_DIR_SELECT]');
        final String? treeUri = await NativeFileDialogService.pickDirectory(
          dialogTitle: 'Select models folder',
        );
        expect(treeUri, isNotNull,
            reason: 'Selecting subfolder in SAF must return tree URI');
        expect(treeUri!.startsWith('content://'), isTrue);
        debugPrint('[L213C_RESULT:PICK_DIR_OK] uri=$treeUri');

        // 5. Live SAF pickDirectory -> cancel via BACK returns null cleanly.
        debugPrint('[L213C_STAGE:PICK_DIR_CANCEL]');
        final String? cancelledDir =
            await NativeFileDialogService.pickDirectory(
          dialogTitle: 'Cancel folder',
        );
        expect(cancelledDir, isNull,
            reason: 'BACK on directory SAF must return null');
        debugPrint('[L213C_RESULT:PICK_DIR_CANCEL_OK]');
      },
    );
  });
}
