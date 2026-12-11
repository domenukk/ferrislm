import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/project/data/workspace_mappers.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';

void main() {
  group('bigIntToInt', () {
    test('converts values that fit and rejects those that do not', () {
      expect(bigIntToInt(BigInt.from(42), field: 'x'), 42);
      expect(
        () => bigIntToInt(BigInt.two.pow(70), field: 'size_bytes'),
        throwsA(isA<FormatException>()),
      );
    });
  });

  group('fileItemFromEntry', () {
    test('maps a file entry and marks pinned paths', () {
      final entry = WorkspaceEntry(
        name: 'a.txt',
        relPath: 'dir/a.txt',
        isDir: false,
        sizeBytes: BigInt.from(12),
        modifiedAtMs: BigInt.from(1700000000000),
        mime: 'text/plain',
      );
      final item = fileItemFromEntry(entry, pinnedPaths: const {'dir/a.txt'});
      expect(item.path, 'dir/a.txt');
      expect(item.name, 'a.txt');
      expect(item.isDirectory, isFalse);
      expect(item.sizeBytes, 12);
      expect(item.modifiedAtMs, 1700000000000);
      expect(item.isPinned, isTrue);
      expect(item.content, isNull);
      expect(
        item.previewUnavailableReason,
        FilePreviewUnavailableReason.notLoaded,
      );
    });

    test('directories carry no modified time and a Folder size label', () {
      final entry = WorkspaceEntry(
        name: 'src',
        relPath: 'src',
        isDir: true,
        sizeBytes: BigInt.zero,
        modifiedAtMs: null,
        mime: 'inode/directory',
      );
      final item = fileItemFromEntry(entry, pinnedPaths: const {});
      expect(item.isDirectory, isTrue);
      expect(item.modifiedAtMs, isNull);
      expect(item.formattedSize, 'Folder');
    });
  });

  group('applyFileContent', () {
    const base = ProjectFileItem(
      path: 'x.bin',
      name: 'x.bin',
      isDirectory: false,
      sizeBytes: 3,
    );

    test('text content is stored with its mime and truncation flag', () {
      final item = applyFileContent(
        base,
        const WorkspaceFileContent(
          text: 'abc',
          bytesBase64: null,
          truncated: true,
          mime: 'text/x-rust',
        ),
      );
      expect(item.content, 'abc');
      expect(item.contentTruncated, isTrue);
      expect(item.isBinary, isFalse);
      expect(item.mimeType, 'text/x-rust');
      expect(item.previewUnavailableReason, isNull);
    });

    test('binary content yields a typed binary preview reason', () {
      final item = applyFileContent(
        base,
        const WorkspaceFileContent(
          text: null,
          bytesBase64: 'AAEC',
          truncated: false,
          mime: 'application/octet-stream',
        ),
      );
      expect(item.content, isNull);
      expect(item.isBinary, isTrue);
      expect(
        item.previewUnavailableReason,
        FilePreviewUnavailableReason.binary,
      );
    });
  });

  group('isEagerPreviewCandidate', () {
    WorkspaceEntry entry({
      required bool isDir,
      required int size,
      required String mime,
    }) =>
        WorkspaceEntry(
          name: 'n',
          relPath: 'n',
          isDir: isDir,
          sizeBytes: BigInt.from(size),
          modifiedAtMs: null,
          mime: mime,
        );

    test('small textual files qualify, directories/binaries/large do not', () {
      expect(
        isEagerPreviewCandidate(
          entry(isDir: false, size: 10, mime: 'text/markdown'),
        ),
        isTrue,
      );
      expect(
        isEagerPreviewCandidate(
          entry(isDir: false, size: 10, mime: 'application/json'),
        ),
        isTrue,
      );
      expect(
        isEagerPreviewCandidate(
          entry(isDir: true, size: 0, mime: 'inode/directory'),
        ),
        isFalse,
      );
      expect(
        isEagerPreviewCandidate(
          entry(isDir: false, size: 10, mime: 'image/png'),
        ),
        isFalse,
      );
      expect(
        isEagerPreviewCandidate(
          entry(
            isDir: false,
            size: WorkspaceReadLimits.eagerPreviewMaxFileBytes + 1,
            mime: 'text/plain',
          ),
        ),
        isFalse,
      );
    });
  });
}
