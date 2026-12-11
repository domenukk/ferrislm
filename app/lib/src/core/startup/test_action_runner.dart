import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/chat/providers/chat_provider.dart';
import '../../features/composer/chat_composer.dart'
    show ComposerRoutingPolicy, composerRoutingOverrideProvider;
import '../../features/composer/providers/composer_provider.dart';
import '../../features/model/providers/model_manager_provider.dart';
import '../../features/nerd_stats/state/nerd_stats_providers.dart';
import '../../features/studio/models/artifact.dart';
import '../../features/studio/models/studio_tab.dart';
import '../../features/studio/providers/studio_provider.dart';
import '../../rust/api/terminal.dart' as frb_terminal;
import '../../rust/api/workspace.dart' as frb_ws;
import '../../rust/api/workspace_inspect.dart' as frb_ws_inspect;
import '../router/app_router.dart';

const String _kFileTestAction = 'test_action.json';
const String _kFileFlmTestTrigger = 'flm_test_trigger.json';
const String _kProcessingSuffix = '.processing';
const String _kFileTestActionReceipt = 'test_action_receipt.json';
const String _kKeyAction = 'action';
const String _kKeyModelId = 'model_id';
const String _kActionOpenModels = 'open_models';
const String _kActionOpenChat = 'open_chat';
const String _kActionDeleteModel = 'delete_model';
const String _kActionSelectModel = 'select_model';
const String _kActionOpenFiles = 'open_files';
const String _kActionOpenSettings = 'open_settings';
const String _kActionOpenStudio = 'open_studio';
const String _kActionBuildWebpage = 'build_webpage';
const String _kActionStudioSource = 'studio_source_tab';
const String _kActionStudioFiles = 'studio_files_tab';
const String _kActionStudioActivity = 'studio_activity_tab';
const String _kActionCloseStudio = 'close_studio';
const String _kActionInspectRouting = 'inspect_routing';

const String _kWebDirName = 'web_dashboard';
const String _kIndexHtmlPath = 'web_dashboard/index.html';
const String _kStylesCssPath = 'web_dashboard/styles.css';
const String _kAppJsPath = 'web_dashboard/app.js';
const String _kArtifactId = 'solar-grid-dashboard';
const String _kArtifactTitle = 'Solar Grid Telemetry Dashboard';
const String _kBashKind = 'bash';
const String _kVerifyCmd = 'ls -la web_dashboard\n';

const String _kStylesCssContent = '''
body {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
  background: #0f172a;
  color: #f8fafc;
  margin: 0;
  padding: 20px;
}
.card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 16px;
  margin-bottom: 14px;
}
.metric {
  font-size: 28px;
  font-weight: 700;
  color: #38bdf8;
}
button {
  background: #f97316;
  color: #ffffff;
  border: none;
  border-radius: 8px;
  padding: 10px 16px;
  font-weight: 600;
}
''';

const String _kAppJsContent = '''
function boostGrid() {
  const el = document.getElementById('solar-output');
  if (el) {
    el.textContent = '14.8 kW (Peak Boost Active)';
  }
}
''';

const String _kIndexHtmlContent = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Solar Grid Telemetry Dashboard</title>
  <style>
$_kStylesCssContent
  </style>
</head>
<body>
  <h1>Solar Grid Telemetry Dashboard</h1>
  <p>Autonomous Edge Microgrid Controller • Live iOS Agentic Build</p>
  <div class="card">
    <h2>Photovoltaic Array Output</h2>
    <div id="solar-output" class="metric">12.4 kW</div>
    <p>Battery SoC: 94% • Inverter Efficiency: 98.2%</p>
  </div>
  <div class="card">
    <h2>Active Load Balancing</h2>
    <p>Grid Frequency: 60.00 Hz • Islanding Ready</p>
    <button onclick="boostGrid()">Engage Peak Boost</button>
  </div>
  <script>
$_kAppJsContent
  </script>
</body>
</html>
''';

/// Executes scripted E2E harness actions from `test_action.json` or `flm_test_trigger.json` in [storeDir].
class FlmTestActionRunner {
  const FlmTestActionRunner._();

  static bool _inFlight = false;

  /// Atomically renames [triggerFile] to `<path>.processing`, reads its trimmed
  /// UTF-8 contents, and deletes the `.processing` file in `finally` so rapid
  /// timer ticks or concurrent callers can never execute the same trigger twice (`L171.B.2`).
  static String? consumeTriggerFileAtomically(File triggerFile) {
    if (!triggerFile.existsSync()) {
      return null;
    }
    final String processingPath = '${triggerFile.path}$_kProcessingSuffix';
    final File processingFile;
    try {
      processingFile = triggerFile.renameSync(processingPath);
    } on FileSystemException {
      return null;
    }
    try {
      return processingFile.readAsStringSync().trim();
    } finally {
      if (processingFile.existsSync()) {
        try {
          processingFile.deleteSync();
        } on FileSystemException catch (err) {
          debugPrint(
            '[FLM_TEST_HARNESS] Failed deleting $processingPath: $err',
          );
        }
      }
    }
  }

  /// Starts a periodic trigger-file watcher that immediately performs an initial
  /// check and then polls at [interval] (`L171.B.2`).
  static Timer startTriggerFileWatcher({
    required Duration interval,
    required void Function() onTick,
  }) {
    onTick();
    return Timer.periodic(interval, (_) => onTick());
  }

  /// Atomically consumes `flm_test_trigger.json` or `test_action.json` in [storeDir]
  /// by renaming to `.processing` before reading/parsing (`L171.B.2`).
  static Future<bool> checkTriggerFile({
    required String storeDir,
    WidgetRef? ref,
    FutureOr<void> Function(Map<String, Object?> payload)? onTrigger,
  }) async {
    if (_inFlight || storeDir.isEmpty) {
      return false;
    }
    final String? rawJson =
        consumeTriggerFileAtomically(File('$storeDir/$_kFileFlmTestTrigger')) ??
            consumeTriggerFileAtomically(File('$storeDir/$_kFileTestAction'));
    if (rawJson == null || rawJson.isEmpty) {
      return false;
    }

    _inFlight = true;
    try {
      final Map<String, Object?> payload =
          jsonDecode(rawJson) as Map<String, Object?>;
      if (onTrigger != null) {
        await onTrigger(payload);
      }
      if (ref != null) {
        await _dispatchActionPayload(
          storeDir: storeDir,
          ref: ref,
          payload: payload,
        );
      }
      return true;
    } catch (err, stackTrace) {
      debugPrint(
        '[FLM_TEST_HARNESS] Failed executing trigger JSON: $err\n$stackTrace',
      );
      _writeReceipt(storeDir, <String, Object?>{
        'ok': false,
        'error': err.toString(),
      });
      return false;
    } finally {
      _inFlight = false;
    }
  }

  /// Checks for `$storeDir/test_action.json` or `$storeDir/flm_test_trigger.json` and dispatches any requested action.
  static Future<void> checkAndRun({
    required String storeDir,
    required WidgetRef ref,
  }) async {
    await checkTriggerFile(storeDir: storeDir, ref: ref);
  }

  static Future<void> _dispatchActionPayload({
    required String storeDir,
    required WidgetRef ref,
    required Map<String, Object?> payload,
  }) async {
    final String action = (payload[_kKeyAction] as String? ?? '').trim();
    debugPrint('[FLM_TEST_HARNESS] Executing test_action: $action');

    switch (action) {
      case _kActionOpenModels:
        ref.read(routerProvider.notifier).openModels();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'route': 'models',
        });
      case _kActionOpenChat:
        ref.read(studioProvider.notifier).closeStudio();
        ref.read(composerProvider.notifier).clear();
        ref.read(chatProvider.notifier).resetActiveConversation();
        ref.read(routerProvider.notifier).openChat(clearHistory: true);
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'route': 'chat',
        });
      case _kActionDeleteModel:
        final String modelId = (payload[_kKeyModelId] as String? ?? '').trim();
        if (modelId.isNotEmpty) {
          for (final String id in modelId.split(',')) {
            final String trimmed = id.trim();
            if (trimmed.isNotEmpty) {
              await ref
                  .read(modelManagerProvider.notifier)
                  .deleteModel(trimmed);
            }
          }
        }
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'model_id': modelId,
        });
      case _kActionSelectModel:
        final String modelId = (payload[_kKeyModelId] as String? ?? '').trim();
        if (modelId.isNotEmpty) {
          ref.read(modelManagerProvider.notifier).selectActiveModel(modelId);
          ref.read(composerRoutingOverrideProvider.notifier).setPolicy(
                ComposerRoutingPolicy.pin,
                pinnedModelId: modelId,
              );
        }
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'model_id': modelId,
        });
      case _kActionOpenFiles:
        ref.read(routerProvider.notifier).openFiles();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'route': 'files',
        });
      case _kActionOpenSettings:
        ref.read(routerProvider.notifier).openSettings();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'route': 'settings',
        });
      case _kActionOpenStudio:
        ref.read(routerProvider.notifier).openStudio();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'route': 'studio',
        });
      case _kActionBuildWebpage:
        await _executeBuildWebpage(storeDir: storeDir, ref: ref);
      case _kActionStudioSource:
        ref.read(studioProvider.notifier).selectTab(StudioTab.source);
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'tab': 'source',
        });
      case _kActionStudioFiles:
        ref.read(studioProvider.notifier).selectTab(StudioTab.files);
        await ref.read(studioProvider.notifier).refreshWorkspaceSnapshot();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'tab': 'files',
        });
      case _kActionStudioActivity:
        ref.read(studioProvider.notifier).selectTab(StudioTab.activityConsole);
        await ref.read(studioProvider.notifier).refreshWorkspaceSnapshot();
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'tab': 'activityConsole',
        });
      case _kActionCloseStudio:
        ref.read(studioProvider.notifier).closeStudio();
        ref.read(nerdStatsEnabledProvider.notifier).state = true;
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
        });
      case _kActionInspectRouting:
        final mm = ref.read(modelManagerProvider);
        final mmNotifier = ref.read(modelManagerProvider.notifier);
        final trace = ref.read(composerRoutingOverrideProvider).latestTrace;
        _writeReceipt(storeDir, <String, Object?>{
          'ok': true,
          'action': action,
          'active_model_id': mm.activeModelId,
          'mounted_model_id': mmNotifier.mountedModelId,
          'models': <Map<String, Object?>>[
            for (final m in mm.models)
              <String, Object?>{
                'id': m.id,
                'ready': m.isReady,
                'size_bytes': m.sizeBytes,
                'fit': () {
                  try {
                    return mm.fitnessForModel(m).verdict.wireKey;
                  } on Object catch (err) {
                    return 'error: $err';
                  }
                }(),
              },
          ],
          'latest_trace': trace == null
              ? null
              : <String, Object?>{
                  'initial_tier': trace.initialTier,
                  'final_tier': trace.finalTier,
                  'final_model_id': trace.finalModelId,
                  'badge': trace.summaryBadge,
                },
        });
      default:
        _writeReceipt(storeDir, <String, Object?>{
          'ok': false,
          'action': action,
          'error': 'Unknown action: $action',
        });
    }
  }

  static Future<void> _executeBuildWebpage({
    required String storeDir,
    required WidgetRef ref,
  }) async {
    final List<frb_ws.WorkspaceRoot> roots = await frb_ws.workspaceRoots();
    if (roots.isEmpty) {
      throw StateError('No workspace roots available from Rust FFI');
    }
    final String rootId = roots.first.id;
    try {
      await frb_ws.workspaceMkdir(rootId: rootId, relPath: _kWebDirName);
    } on Object catch (err) {
      debugPrint('[FLM_TEST_HARNESS] mkdir note: $err');
    }

    final frb_ws.WorkspaceEntry htmlEntry = await frb_ws.workspaceWriteFile(
      rootId: rootId,
      relPath: _kIndexHtmlPath,
      text: _kIndexHtmlContent,
    );
    final frb_ws.WorkspaceEntry cssEntry = await frb_ws.workspaceWriteFile(
      rootId: rootId,
      relPath: _kStylesCssPath,
      text: _kStylesCssContent,
    );
    final frb_ws.WorkspaceEntry jsEntry = await frb_ws.workspaceWriteFile(
      rootId: rootId,
      relPath: _kAppJsPath,
      text: _kAppJsContent,
    );

    final List<frb_ws.WorkspaceEntry> listed = await frb_ws.workspaceListDir(
      rootId: rootId,
      relPath: _kWebDirName,
    );
    final frb_ws.WorkspaceFileContent readBack = await frb_ws.workspaceReadFile(
      rootId: rootId,
      relPath: _kIndexHtmlPath,
    );

    String terminalId = '';
    try {
      terminalId = await frb_terminal.terminalOpen(kind: _kBashKind);
      await frb_terminal.terminalWrite(id: terminalId, input: _kVerifyCmd);
    } on Object catch (err) {
      debugPrint('[FLM_TEST_HARNESS] terminal execution note: $err');
    }

    final frb_ws_inspect.StudioSnapshot? studioSnap =
        await ref.read(studioProvider.notifier).refreshWorkspaceSnapshot();

    final ArtifactRecord webAppArtifact = ArtifactRecord.initial(
      id: _kArtifactId,
      projectId: 'ios-agentic-web',
      kind: ArtifactKind.interactiveWebApp,
      title: _kArtifactTitle,
      content: _kIndexHtmlContent,
    );
    ref.read(studioProvider.notifier).openArtifact(
          webAppArtifact,
          snapPoint: 0.92,
          tab: StudioTab.preview,
        );
    ref.read(routerProvider.notifier).openStudio();

    _writeReceipt(storeDir, <String, Object?>{
      'ok': true,
      'action': _kActionBuildWebpage,
      'workspace_root_id': rootId,
      'workspace_root_path': roots.first.pathOrUri,
      'files_written': <String, int>{
        htmlEntry.relPath: htmlEntry.sizeBytes.toInt(),
        cssEntry.relPath: cssEntry.sizeBytes.toInt(),
        jsEntry.relPath: jsEntry.sizeBytes.toInt(),
      },
      'directory_entries':
          listed.map((frb_ws.WorkspaceEntry e) => e.relPath).toList(),
      'index_html_verified':
          readBack.text?.contains('Solar Grid Telemetry Dashboard') ?? false,
      'terminal_session_id': terminalId,
      'studio_workspace_root': studioSnap?.workspaceRoot ?? '',
      'artifact_id': webAppArtifact.id,
      'artifact_kind': webAppArtifact.kind.name,
    });
  }

  static void _writeReceipt(String storeDir, Map<String, Object?> data) {
    try {
      final File receiptFile = File('$storeDir/$_kFileTestActionReceipt');
      receiptFile.writeAsStringSync(
        const JsonEncoder.withIndent('  ').convert(data),
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[FLM_TEST_HARNESS] Failed writing receipt: $err\n$stackTrace',
      );
    }
  }
}
