import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/platform/desktop_folder_picker.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';

final class _FakePicker implements DesktopFolderPicker {
  _FakePicker(this._result);

  final String? _result;

  @override
  bool get isSupported => true;

  int calls = 0;

  @override
  Future<String?> pickDirectory() async {
    calls++;
    return _result;
  }
}

final class _ThrowingPicker implements DesktopFolderPicker {
  @override
  bool get isSupported => true;

  @override
  Future<String?> pickDirectory() async =>
      throw const DesktopFolderPickerException('no zenity/qarma/kdialog');
}

void main() {
  late Directory temp;

  setUp(() async {
    temp = await Directory.systemTemp.createTemp('flm_picker_test_');
  });

  tearDown(() async {
    await temp.delete(recursive: true);
  });

  test(
    'picked directory becomes a writable native_fs user-granted root',
    () async {
      final picker = _FakePicker(temp.path);
      final picked = await pickDesktopFolder(picker);
      expect(picker.calls, 1);
      expect(picked, isNotNull);
      expect(picked?.kind, WorkspaceRootKind.userGrantedFolder);
      expect(picked?.access, WorkspaceRootAccess.nativeFs);
      expect(picked?.pathOrUri, temp.path);
      expect(picked?.displayName, folderDisplayName(temp.path));
      expect(picked?.writable, isTrue);
      expect(
        temp.listSync(),
        isEmpty,
        reason: 'the writability probe must clean up after itself',
      );
    },
  );

  test(
    'cancelled dialog yields null without touching the filesystem',
    () async {
      final picked = await pickDesktopFolder(_FakePicker(null));
      expect(picked, isNull);
    },
  );

  test(
    'a path that is not a directory raises the typed picker exception',
    () async {
      final file = File('${temp.path}/not_a_dir.txt')..writeAsStringSync('x');
      expect(
        () => pickDesktopFolder(_FakePicker(file.path)),
        throwsA(isA<DesktopFolderPickerException>()),
      );
    },
  );

  test('plugin failures propagate as DesktopFolderPickerException', () async {
    expect(
      () => pickDesktopFolder(_ThrowingPicker()),
      throwsA(
        isA<DesktopFolderPickerException>().having(
          (e) => e.detail,
          'detail',
          contains('zenity'),
        ),
      ),
    );
  });

  test('folderDisplayName handles both separators and root paths', () {
    expect(folderDisplayName('/home/user/Docs'), 'Docs');
    expect(folderDisplayName('/home/user/Docs/'), 'Docs');
    expect(folderDisplayName(r'C:\Users\me\Projects'), 'Projects');
    expect(folderDisplayName('/'), '/');
  });

  test(
    'probeDirectoryWritable reports false for a missing directory',
    () async {
      expect(
        await probeDirectoryWritable('${temp.path}/does/not/exist'),
        isFalse,
      );
    },
  );
}
