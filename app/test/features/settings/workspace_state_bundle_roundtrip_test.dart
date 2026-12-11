import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/workspace_dialogs_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_store_codec.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/web_state_bundle_codec.dart';
import 'package:ferrislm_app/src/features/settings/state_export_import_modal.dart';
import 'package:ferrislm_app/src/rust/api/state_bundle.dart'
    show DeepStorageRecoverySummaryFields;

import '../tasks/fake_script_runner_service.dart';

void _clearWorkspaceStorage(BrowserConfigStorage storage) {
  storage.delete(kBrowserWorkspaceStorageKey);
  storage.delete(kBrowserWorkspaceCorruptStorageKey);
  storage.delete(WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey);
  storage.delete('${WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey}.corrupt');
  storage.delete(WebStateBundleCodec.browserConfigStorageKey);
  storage.delete(WebGpuWorkerStoreCodec.webGpuStoreStorageKey);
}

SandboxMemoryWorkspaceService _serviceFromBrowserStorage(
  BrowserConfigStorage storage,
) {
  final String? raw = storage.read(kBrowserWorkspaceStorageKey);
  Map<String, Object?>? snapshot;
  if (raw != null && raw.isNotEmpty) {
    final Object? decoded = jsonDecode(raw);
    if (decoded is Map) {
      snapshot = <String, Object?>{
        for (final MapEntry<Object?, Object?> e in decoded.entries)
          if (e.key is String) e.key as String: e.value,
      };
    }
  }
  return SandboxMemoryWorkspaceService.fromSnapshot(
    snapshot,
    onSnapshotChanged: (Map<String, Object?> next) {
      storage.write(kBrowserWorkspaceStorageKey, jsonEncode(next));
    },
  );
}

void main() {
  const BrowserConfigStorage storage = BrowserConfigStorage();

  setUp(() {
    ModalGate.resetForTesting();
    _clearWorkspaceStorage(storage);
  });

  tearDown(() {
    _clearWorkspaceStorage(storage);
  });

  group('WebStateBundleCodec workspace fidelity, merge, and security', () {
    test(
      'round-trips nested files, empty dirs, scripts count, secret scrubbing, and syncs both browser & worker storage keys',
      () {
        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{
              'README.md': '# Browser Workspace\n',
              'src/tools/run.py': 'print("hello")\n',
              'scripts/deploy.sh': '#!/bin/sh\necho ok\n',
              '.env': 'SECRET_TOKEN=must_not_leak',
              'keys/id_ed25519': 'PRIVATE KEY',
              'certs/tls.pem': 'PEM DATA',
              'secrets.toml': 'api_key = "nope"',
            },
            'dirs': <String>['drafts', 'archive/2026/empty'],
          }),
        );
        // Stale copy in flat worker key must NOT override browser workspace edit.
        storage.write(
          WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
          jsonEncode(<String, String>{
            'README.md': '# Stale Worker Copy\n',
            'worker_only/data.csv': 'a,b\n1,2\n',
          }),
        );

        final Uint8List exported = WebStateBundleCodec.exportBrowserState(
          storage: storage,
          includeSecrets: false,
          includeBoxVfsWorkspace: true,
        );
        final String exportedText = utf8.decode(exported);
        expect(exportedText, contains('# Browser Workspace'));
        expect(exportedText, isNot(contains('# Stale Worker Copy')));
        expect(exportedText, contains('worker_only/data.csv'));
        expect(exportedText, contains('archive/2026/empty'));
        expect(exportedText, isNot(contains('must_not_leak')));
        expect(exportedText, isNot(contains('PRIVATE KEY')));
        expect(exportedText, isNot(contains('PEM DATA')));
        expect(exportedText, isNot(contains('secrets.toml')));

        // ReplaceAll into a workspace that had an unrelated stale file.
        _clearWorkspaceStorage(storage);
        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{'stale.txt': 'remove me'},
            'dirs': <String>['stale_dir'],
          }),
        );
        final StateImportSummary replaceSummary =
            WebStateBundleCodec.importBrowserState(
          bytes: exported,
          policy: StateImportPolicy.replaceAll,
          storage: storage,
        );
        expect(replaceSummary.workspaceFilesRestored, equals(4));
        expect(replaceSummary.scriptsRestored, equals(2));

        final Map<String, dynamic> restoredBrowser = jsonDecode(
          storage.read(kBrowserWorkspaceStorageKey)!,
        ) as Map<String, dynamic>;
        final Map<String, dynamic> restoredFiles =
            restoredBrowser['files'] as Map<String, dynamic>;
        final List<dynamic> restoredDirs =
            restoredBrowser['dirs'] as List<dynamic>;
        expect(restoredFiles.containsKey('stale.txt'), isFalse);
        expect(restoredFiles['README.md'], equals('# Browser Workspace\n'));
        expect(restoredFiles['src/tools/run.py'], equals('print("hello")\n'));
        expect(restoredFiles['worker_only/data.csv'], equals('a,b\n1,2\n'));
        expect(restoredDirs,
            containsAll(<String>['drafts', 'archive/2026/empty']));
        expect(restoredDirs, isNot(contains('stale_dir')));

        // Flat WebGPU worker storage mirror stays synchronized too.
        final Map<String, dynamic> restoredWorker = jsonDecode(
          storage.read(WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey)!,
        ) as Map<String, dynamic>;
        expect(restoredWorker['README.md'], equals('# Browser Workspace\n'));
        expect(restoredWorker.containsKey('stale.txt'), isFalse);
      },
    );

    test(
      'MergeKeepNewer deep-merges nested files and dirs without clobbering existing entries',
      () {
        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{
              'local_only.md': 'keep local',
              'shared.md': 'old local',
            },
            'dirs': <String>['local_empty'],
          }),
        );
        final Uint8List incoming = Uint8List.fromList(
          utf8.encode(
            jsonEncode(<String, Object?>{
              'format': WebStateBundleCodec.bundleFormat,
              'config': const <String, Object?>{},
              'conversation_store': const <String, Object?>{},
              'workspace_files': <String, Object?>{
                'files': <String, String>{
                  'imported.py': 'print(42)',
                  'shared.md': 'new imported',
                },
                'dirs': <String>['imported_empty/nested'],
              },
            }),
          ),
        );

        final StateImportSummary summary =
            WebStateBundleCodec.importBrowserState(
          bytes: incoming,
          policy: StateImportPolicy.mergeKeepNewer,
          storage: storage,
        );
        expect(summary.workspaceFilesRestored, equals(2));
        expect(summary.scriptsRestored, equals(1));

        final Map<String, dynamic> merged = jsonDecode(
          storage.read(kBrowserWorkspaceStorageKey)!,
        ) as Map<String, dynamic>;
        final Map<String, dynamic> files =
            merged['files'] as Map<String, dynamic>;
        final List<dynamic> dirs = merged['dirs'] as List<dynamic>;
        expect(files['local_only.md'], equals('keep local'));
        expect(files['shared.md'], equals('new imported'));
        expect(files['imported.py'], equals('print(42)'));
        expect(
          dirs,
          containsAll(<String>['local_empty', 'imported_empty/nested']),
        );
      },
    );

    test(
      'rejects path traversal and invalid paths fail-closed before mutating any storage key',
      () {
        storage.write(
          WebStateBundleCodec.browserConfigStorageKey,
          '{"toml_text":"[ui]\\ntheme_mode = \\"light\\""}',
        );
        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{'safe.md': 'intact'},
            'dirs': <String>[],
          }),
        );

        for (final String badPath in const <String>[
          '../escape.txt',
          'a/../../escape.txt',
          '/abs/path.txt',
          r'win\backslash.txt',
          'C:drive.txt',
          'bad\u0000name.txt',
          'a//double.txt',
          './dot.txt',
        ]) {
          final Uint8List malicious = Uint8List.fromList(
            utf8.encode(
              jsonEncode(<String, Object?>{
                'format': WebStateBundleCodec.bundleFormat,
                'config': <String, String>{'toml_text': 'POISONED'},
                'workspace_files': <String, Object?>{
                  'files': <String, String>{badPath: 'pwned'},
                  'dirs': <String>[],
                },
              }),
            ),
          );
          expect(
            () => WebStateBundleCodec.importBrowserState(
              bytes: malicious,
              policy: StateImportPolicy.replaceAll,
              storage: storage,
            ),
            throwsA(isA<FormatException>()),
            reason: 'Expected FormatException for `$badPath`',
          );
        }

        // Verify neither config nor workspace was mutated on rejected imports.
        expect(
          storage.read(WebStateBundleCodec.browserConfigStorageKey),
          contains('light'),
        );
        expect(
          storage.read(kBrowserWorkspaceStorageKey),
          contains('intact'),
        );
      },
    );

    test(
      'preserves explicit empty workspace snapshot and surfaces nested empty directories in SandboxMemoryWorkspaceService',
      () async {
        final SandboxMemoryWorkspaceService svc =
            SandboxMemoryWorkspaceService.fromSnapshot(<String, Object?>{
          'files': const <String, String>{},
          'dirs': const <String>['archive/2026/empty'],
        });
        final List<WorkspaceEntry> rootEntries =
            await svc.listDir('sandbox', '');
        expect(rootEntries.map((WorkspaceEntry e) => e.name),
            equals(<String>['archive']));
        expect(rootEntries.single.isDir, isTrue);

        final List<WorkspaceEntry> yearEntries =
            await svc.listDir('sandbox', 'archive');
        expect(yearEntries.map((WorkspaceEntry e) => e.name),
            equals(<String>['2026']));

        final List<WorkspaceEntry> leafEntries =
            await svc.listDir('sandbox', 'archive/2026');
        expect(leafEntries.map((WorkspaceEntry e) => e.name),
            equals(<String>['empty']));
      },
    );

    test(
      'includeBoxVfsWorkspace=false archive does not wipe existing files on MergeKeepNewer and recoverBrowserStorage inspects workspace keys',
      () {
        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{'keep.md': 'stay'},
            'dirs': <String>[],
          }),
        );
        final Uint8List settingsOnly = WebStateBundleCodec.exportBrowserState(
          storage: storage,
          includeBoxVfsWorkspace: false,
        );
        WebStateBundleCodec.importBrowserState(
          bytes: settingsOnly,
          policy: StateImportPolicy.mergeKeepNewer,
          storage: storage,
        );
        expect(storage.read(kBrowserWorkspaceStorageKey), contains('stay'));

        final DeepStorageRecoverySummary recovery =
            WebStateBundleCodec.recoverBrowserStorage(storage: storage);
        expect(
          recovery.inspectedFiles,
          contains(kBrowserWorkspaceStorageKey),
        );
      },
    );
  });

  group('Live UI refresh & WorkspaceBrowser entry points', () {
    testWidgets(
      'importing .flmstate refreshes live workspace provider so subsequent edits do not clobber imported files',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        storage.write(
          kBrowserWorkspaceStorageKey,
          jsonEncode(<String, Object?>{
            'files': <String, String>{'before.md': 'before import'},
            'dirs': <String>[],
          }),
        );
        final Uint8List archive = Uint8List.fromList(
          utf8.encode(
            jsonEncode(<String, Object?>{
              'format': WebStateBundleCodec.bundleFormat,
              'config': const <String, Object?>{},
              'conversation_store': const <String, Object?>{},
              'workspace_files': <String, Object?>{
                'files': <String, String>{
                  'restored_note.md': '# Restored Live'
                },
                'dirs': <String>['restored_folder'],
              },
            }),
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWith(
              (Ref ref) => _serviceFromBrowserStorage(storage),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: StateExportImportModal(
                  preselectedImportBytes: archive,
                  onImport: (List<int> bytes, StateImportPolicy policy) async =>
                      WebStateBundleCodec.importBrowserState(
                    bytes: bytes,
                    policy: policy,
                    storage: storage,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Prime initial projectProvider state with pre-import file.
        await tester.runAsync(
          () => container.read(projectProvider.notifier).refreshRoots(),
        );
        expect(
          container
              .read(projectProvider)
              .currentFiles
              .map((ProjectFileItem f) => f.name),
          contains('before.md'),
        );

        // Switch to Import tab, pick ReplaceAll, and click Import.
        await tester.tap(find.byKey(const Key('tab_import_state')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_import_policy_replace')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('btn_import_flmstate')));
        await tester.pumpAndSettle();

        expect(find.text('Workspace files restored: 1'), findsOneWidget);

        // Live projectProvider must show the imported workspace immediately without reload.
        final Set<String> liveNames = container
            .read(projectProvider)
            .currentFiles
            .map((ProjectFileItem f) => f.name)
            .toSet();
        expect(liveNames,
            containsAll(<String>['restored_note.md', 'restored_folder']));
        expect(liveNames, isNot(contains('before.md')));

        // Subsequent file write MUST persist alongside restored_note.md (never overwrite with stale before.md).
        await tester.runAsync(
          () => container.read(projectProvider.notifier).addFile(
                const ProjectFileItem(
                  path: 'after_edit.md',
                  name: 'after_edit.md',
                  isDirectory: false,
                  sizeBytes: 5,
                  content: 'after',
                ),
              ),
        );
        final String persistedRaw = storage.read(kBrowserWorkspaceStorageKey)!;
        expect(persistedRaw, contains('restored_note.md'));
        expect(persistedRaw, contains('after_edit.md'));
        expect(persistedRaw, isNot(contains('before.md')));
      },
    );

    testWidgets(
      'WorkspaceBrowser + menu and Workspaces selector both open StateExportImportModal',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final SandboxMemoryWorkspaceService svc =
            SandboxMemoryWorkspaceService();
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 1),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(svc),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Open via + menu.
        await tester.tap(
          find.byKey(const Key(WorkspaceDialogsConstants.addMenuButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.exportImportMenuActionKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(StateExportImportModal), findsOneWidget);

        await tester.tap(find.byKey(const Key('btn_close_state_modal')));
        await tester.pumpAndSettle();

        // 2. Open via Workspaces selector modal.
        await tester.tap(find.byKey(WorkspaceBrowserConstants.rootSelectorKey));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(
              WorkspaceDialogsConstants.workspacesSelectorExportImportButtonKey,
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(StateExportImportModal), findsOneWidget);
      },
    );

    test(
      'imports native binary FLMSTATE v1 archive with RLE runs/0xFF escapes and enforces SHA-256, secret, version, and traversal guards',
      () {
        Uint8List rleCompress(Uint8List input) {
          final BytesBuilder out = BytesBuilder(copy: false);
          int i = 0;
          while (i < input.length) {
            final int byte = input[i];
            int run = 1;
            while (
                i + run < input.length && input[i + run] == byte && run < 255) {
              run++;
            }
            if (run >= 4 || byte == 0xFF) {
              out.add(<int>[0xFF, run, byte]);
            } else {
              for (int k = 0; k < run; k++) {
                out.addByte(byte);
              }
            }
            i += run;
          }
          return out.toBytes();
        }

        Uint8List buildNativeFlmStateArchive(
          Map<String, Object?> bundleJson, {
          int version = 1,
        }) {
          final Uint8List plainBytes = Uint8List.fromList(
            utf8.encode(jsonEncode(bundleJson)),
          );
          final Uint8List rlePayload = rleCompress(plainBytes);
          final Uint8List sha =
              ContentAddressing.computeSha256Bytes(rlePayload);
          final ByteData header = ByteData(52);
          const List<int> magic = <int>[
            0x46,
            0x4C,
            0x4D,
            0x53,
            0x54,
            0x41,
            0x54,
            0x45,
          ];
          for (int i = 0; i < magic.length; i++) {
            header.setUint8(i, magic[i]);
          }
          header.setUint32(8, version, Endian.little);
          header.setUint32(12, plainBytes.length, Endian.little);
          header.setUint32(16, 0, Endian.little);
          final Uint8List frame = Uint8List(52 + rlePayload.length);
          frame.setRange(0, 20, header.buffer.asUint8List(0, 20));
          frame.setRange(20, 52, sha);
          frame.setRange(52, frame.length, rlePayload);
          return frame;
        }

        const String validDigest =
            '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';
        Map<String, Object?> baseNativeBundle({
          bool includesSecrets = false,
          Map<String, List<int>>? files,
          List<String>? dirs,
        }) =>
            <String, Object?>{
              'manifest': <String, Object?>{
                'format_version': 1,
                'exported_at_unix_ms': 1765001111000,
                'source_workspace_root': '/home/user/.flm/flm_workspace',
                'includes_secrets': includesSecrets,
                'section_digests': <String, String>{
                  'config': validDigest,
                  'trajectories': validDigest,
                  'timers': validDigest,
                  'tasks': validDigest,
                  'grants': validDigest,
                  'session': validDigest,
                },
              },
              'config': <String, Object?>{
                'sampling': <String, Object?>{'temperature': 0.4},
              },
              'conversations': <Object?>[
                <String, Object?>{
                  'conversation_id': 'conv_native_01',
                  'title': 'Exported Desktop Session',
                  'preset': 'assistant',
                  'created_at': 1765000100,
                  'updated_at': 1765000200,
                  'root': 'm1',
                  'cursor': 'm2',
                  'nodes': <String, Object?>{
                    'm1': <String, Object?>{
                      'id': 'm1',
                      'parent': null,
                      'children': <String>['m2'],
                      'branch_id': 'main',
                      'created_at': 1765000100,
                      'attachments': <Object?>[],
                      'tool_timings': <Object?>[],
                      'message': <String, Object?>{
                        'id': 'm1',
                        'role': 'User',
                        'content': <Object?>[
                          <String, String>{
                            'Text': 'Hello from desktop CLI (AAAA run)',
                          },
                        ],
                        'meta': const <String, Object?>{},
                      },
                    },
                    'm2': <String, Object?>{
                      'id': 'm2',
                      'parent': 'm1',
                      'children': <String>[],
                      'branch_id': 'main',
                      'created_at': 1765000200,
                      'attachments': <Object?>[],
                      'tool_timings': <Object?>[],
                      'message': <String, Object?>{
                        'id': 'm2',
                        'role': 'Assistant',
                        'content': <Object?>[
                          <String, String>{
                            'Text': 'Imported cleanly into browser WebGPU!',
                          },
                        ],
                        'meta': <String, Object?>{'model': 'gemma-4-e4b'},
                      },
                    },
                  },
                },
              ],
              'scheduled_timers': <String, Object?>{
                'tmr_1': <String, Object?>{'timer_id': 'tmr_1'},
              },
              'scheduled_scripts': <String, Object?>{
                'tsk_1': <String, Object?>{'task_id': 'tsk_1'},
              },
              'permission_grants': <Object?>[
                <String, Object?>{'grant_id': 'g_1'},
              ],
              'session_state': const <String, Object?>{},
              'box_vfs_files': files ??
                  <String, List<int>>{
                    'README.md':
                        utf8.encode('# Native Rust Bundle ==== Ready\n'),
                    'scripts/agent_cron.py':
                        utf8.encode('print("recurring ok")\n'),
                    'assets/raw.bin': const <int>[0x89, 0x50, 0xFF, 0x00, 0xFE],
                  },
              'box_vfs_dirs': dirs ?? <String>['drafts', 'nested/empty_dir'],
            };

        final Uint8List validBinary = buildNativeFlmStateArchive(
          baseNativeBundle(),
        );

        final StateImportSummary summary =
            WebStateBundleCodec.importBrowserState(
          bytes: validBinary,
          policy: StateImportPolicy.replaceAll,
          storage: storage,
        );
        expect(summary.conversationsImported, equals(1));
        expect(summary.workspaceFilesRestored, equals(3));
        expect(summary.scriptsRestored, equals(2));
        expect(summary.timersRearmed, equals(1));
        expect(summary.permissionGrantsLoaded, equals(1));

        final Map<String, dynamic> wsDecoded = jsonDecode(
          storage.read(kBrowserWorkspaceStorageKey)!,
        ) as Map<String, dynamic>;
        final Map<String, dynamic> wsFiles =
            wsDecoded['files'] as Map<String, dynamic>;
        expect(
            wsFiles['README.md'], equals('# Native Rust Bundle ==== Ready\n'));
        expect(wsFiles['scripts/agent_cron.py'],
            equals('print("recurring ok")\n'));
        expect(
          base64Decode(wsFiles['assets/raw.bin'] as String),
          equals(<int>[0x89, 0x50, 0xFF, 0x00, 0xFE]),
        );
        expect(
          wsDecoded['dirs'] as List<dynamic>,
          containsAll(<String>['drafts', 'nested/empty_dir']),
        );

        final Map<String, dynamic> convStore = jsonDecode(
          storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey)!,
        ) as Map<String, dynamic>;
        expect((convStore['conversations'] as List<dynamic>), hasLength(1));
        expect(
          ((convStore['trajectories'] as Map<String, dynamic>)['conv_native_01']
              as List<dynamic>),
          hasLength(2),
        );

        // 1-bit SHA-256 tamper MUST fail closed without overwriting restored storage.
        final Uint8List tampered = Uint8List.fromList(validBinary);
        tampered[tampered.length - 1] ^= 0x01;
        expect(
          () => WebStateBundleCodec.importBrowserState(
            bytes: tampered,
            policy: StateImportPolicy.replaceAll,
            storage: storage,
          ),
          throwsA(isA<FormatException>()),
        );

        // Encrypted v2/v3, includes_secrets=true, and ../escape.py MUST all fail closed.
        expect(
          () => WebStateBundleCodec.importBrowserState(
            bytes: buildNativeFlmStateArchive(baseNativeBundle(), version: 2),
            policy: StateImportPolicy.replaceAll,
            storage: storage,
          ),
          throwsA(isA<FormatException>()),
        );
        expect(
          () => WebStateBundleCodec.importBrowserState(
            bytes: buildNativeFlmStateArchive(
              baseNativeBundle(includesSecrets: true),
            ),
            policy: StateImportPolicy.replaceAll,
            storage: storage,
          ),
          throwsA(isA<FormatException>()),
        );
        expect(
          () => WebStateBundleCodec.importBrowserState(
            bytes: buildNativeFlmStateArchive(
              baseNativeBundle(
                files: <String, List<int>>{'../escape.py': utf8.encode('bad')},
              ),
            ),
            policy: StateImportPolicy.replaceAll,
            storage: storage,
          ),
          throwsA(isA<FormatException>()),
        );
      },
    );
  });
}
