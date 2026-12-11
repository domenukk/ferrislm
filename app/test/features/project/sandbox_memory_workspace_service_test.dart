import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/workspace_service.dart';

void main() {
  group('SandboxMemoryWorkspaceService', () {
    test(
      'round-trips files and snapshots',
      () async {
        Map<String, Object?>? latestSnapshot;
        final svc = SandboxMemoryWorkspaceService(
          onSnapshotChanged: (snap) => latestSnapshot = snap,
        );

        final roots = await svc.roots();
        expect(roots.single.id, defaultSandboxWorkspaceRoot.id);

        await svc.writeFile('sandbox', 'src/hello.py', 'print("hi")');
        await svc.mkdir('sandbox', 'docs');
        expect(latestSnapshot, isNotNull);

        final restored = SandboxMemoryWorkspaceService.fromSnapshot(
          latestSnapshot,
        );
        final rootEntries = await restored.listDir('sandbox', '');
        expect(
          rootEntries.map((e) => e.name).toSet(),
          equals(<String>{'src', 'docs'}),
        );
        final fileContent = await restored.readFile(
          'sandbox',
          'src/hello.py',
          maxBytes: 1024,
        );
        expect(fileContent.text, equals('print("hi")'));
      },
    );
  });
}
