import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/platform/storage_access_bridge.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('com.ferrislm.app/storage_access');
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final received = <MethodCall>[];

  void install(Future<Object?> Function(MethodCall call) handler) {
    messenger.setMockMethodCallHandler(channel, (call) {
      received.add(call);
      return handler(call);
    });
  }

  setUp(received.clear);
  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  StorageAccessBridge android() => StorageAccessBridge(
        channel: channel,
        platformOverride: TargetPlatform.android,
        isWebOverride: false,
      );

  test('unsupported platforms throw a typed exception before any call', () {
    final bridge = StorageAccessBridge(
      channel: channel,
      platformOverride: TargetPlatform.linux,
      isWebOverride: false,
    );
    expect(bridge.isSupported, isFalse);
    expect(
      bridge.pickFolder,
      throwsA(isA<StorageAccessUnsupportedException>()),
    );
    expect(received, isEmpty);
  });

  test('pickFolder decodes a document-tree grant and null on cancel', () async {
    install(
      (call) async => <String, Object?>{
        'access': 'platform_document_tree',
        'pathOrUri':
            'content://com.android.externalstorage.documents/tree/primary%3ADocs',
        'displayName': 'Docs',
        'writable': true,
      },
    );
    final picked = await android().pickFolder();
    expect(picked, isNotNull);
    expect(picked?.access, WorkspaceRootAccess.platformDocumentTree);
    expect(picked?.displayName, 'Docs');
    expect(picked?.writable, isTrue);
    expect(received.single.method, 'pickFolder');

    install((call) async => null);
    expect(await android().pickFolder(), isNull);
  });

  test(
    'treeList forwards arguments and decodes entries with BigInt sizes',
    () async {
      install(
        (call) async => <Object?>[
          <String, Object?>{
            'name': 'a.txt',
            'relPath': 'sub/a.txt',
            'isDir': false,
            'sizeBytes': 5,
            'modifiedAtMs': 1700000000000,
            'mime': 'text/plain',
          },
          <String, Object?>{
            'name': 'dir',
            'relPath': 'sub/dir',
            'isDir': true,
            'sizeBytes': 0,
            'modifiedAtMs': null,
            'mime': 'inode/directory',
          },
        ],
      );
      final entries = await android().treeList('content://tree', 'sub');
      expect(received.single.arguments, {
        'treeUri': 'content://tree',
        'relPath': 'sub',
      });
      expect(entries.length, 2);
      expect(entries.first.sizeBytes, BigInt.from(5));
      expect(entries.first.modifiedAtMs, BigInt.from(1700000000000));
      expect(entries.last.isDir, isTrue);
      expect(entries.last.modifiedAtMs, isNull);
    },
  );

  test(
    'malformed payloads raise a protocol exception naming the method',
    () async {
      install((call) async => <String, Object?>{'truncated': 'nope'});
      expect(
        () => android().treeRead('content://tree', 'x', maxBytes: 10),
        throwsA(
          isA<StorageAccessProtocolException>().having(
            (e) => e.method,
            'method',
            StorageAccessMethod.treeRead,
          ),
        ),
      );
    },
  );

  test('PlatformException codes map onto StorageAccessErrorCode', () async {
    install(
      (call) async => throw PlatformException(
        code: 'not_a_directory',
        message: "'x' is not a directory",
      ),
    );
    expect(
      () => android().treeList('content://tree', 'x'),
      throwsA(
        isA<StorageAccessException>().having(
          (e) => e.code,
          'code',
          StorageAccessErrorCode.notADirectory,
        ),
      ),
    );

    install((call) async => throw PlatformException(code: 'something_new'));
    expect(
      () => android().treeDelete('content://tree', 'x'),
      throwsA(
        isA<StorageAccessException>().having(
          (e) => e.code,
          'code',
          StorageAccessErrorCode.unknown,
        ),
      ),
    );
  });

  test(
    'missing plugin surfaces as an unsupported StorageAccessException',
    () async {
      messenger.setMockMethodCallHandler(channel, null);
      expect(
        android().externalFilesDirs,
        throwsA(
          isA<StorageAccessException>().having(
            (e) => e.code,
            'code',
            StorageAccessErrorCode.unsupported,
          ),
        ),
      );
    },
  );
}
