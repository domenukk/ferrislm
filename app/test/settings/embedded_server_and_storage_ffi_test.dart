import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/presentation/storage_analyzer_workbench.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:ferrislm_app/src/rust/api/storage.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _EmbeddedServerFfiHarness {
  final List<String> pairedNodes = <String>[
    'node_tablet (https://192.168.1.19:8080/mcp) [HostDeviceBridge safe-only]',
  ];
  EmbeddedServerMobilePolicyDto currentPolicy =
      const EmbeddedServerMobilePolicyDto(
    onlyWhileCharging: false,
    foregroundServiceLocks: true,
    enableLanMdnsDiscovery: true,
    minBatteryPercent: 15,
    pauseOnThermalSerious: true,
  );
  MobileDeviceTelemetryDto currentTelemetry = const MobileDeviceTelemetryDto(
    batteryPercent: 22,
    isCharging: true,
    thermalStatusLevel: 0,
  );
  int generateUriCalls = 0;
  int pairNodeCalls = 0;
  int listNodesCalls = 0;
  int removeNodeCalls = 0;
  int setPolicyCalls = 0;
  int updateTelemetryCalls = 0;
  int getDecisionCalls = 0;

  late final EmbeddedServerFfiBindings bindings = EmbeddedServerFfiBindings(
    generateMeshPairingUri: _generateMeshPairingUri,
    pairMeshNodeUri: _pairMeshNodeUri,
    listPairedMeshNodes: _listPairedMeshNodes,
    removePairedMeshNode: _removePairedMeshNode,
    setEmbeddedServerMobilePolicy: _setEmbeddedServerMobilePolicy,
    updateEmbeddedServerMobileTelemetry: _updateEmbeddedServerMobileTelemetry,
    getEmbeddedServerMobileAdmissionDecision:
        _getEmbeddedServerMobileAdmissionDecision,
  );

  String _generateMeshPairingUri({
    required String endpoint,
    required String token,
    required String nodeSlug,
    String? certFingerprintSha256,
  }) {
    generateUriCalls++;
    return 'flm-node://pair?endpoint=$endpoint&token=$token&name=$nodeSlug';
  }

  Future<String> _pairMeshNodeUri({required String uri}) async {
    pairNodeCalls++;
    final Uri? parsed = Uri.tryParse(uri);
    final String? endpoint = parsed?.queryParameters['endpoint'];
    final String? token = parsed?.queryParameters['token'];
    final String? slug = parsed?.queryParameters['name'];
    if (!uri.startsWith('flm-node://pair?') ||
        endpoint == null ||
        endpoint.isEmpty ||
        token == null ||
        token.isEmpty ||
        slug == null ||
        slug.isEmpty) {
      throw StateError(
        'Invalid flm-node://pair URI: requires endpoint, token, and name',
      );
    }
    final String summary =
        'node_$slug ($endpoint) [HostDeviceBridge safe-only]';
    pairedNodes
      ..removeWhere((String item) => item.startsWith('node_$slug '))
      ..add(summary);
    return summary;
  }

  Future<List<String>> _listPairedMeshNodes() async {
    listNodesCalls++;
    return List<String>.unmodifiable(pairedNodes);
  }

  Future<bool> _removePairedMeshNode({required String nodeSlugOrId}) async {
    removeNodeCalls++;
    final String id =
        nodeSlugOrId.startsWith('node_') ? nodeSlugOrId : 'node_$nodeSlugOrId';
    final int before = pairedNodes.length;
    pairedNodes.removeWhere((String item) => item.startsWith('$id '));
    return pairedNodes.length < before;
  }

  Future<EmbeddedServerMobilePolicyDto> _setEmbeddedServerMobilePolicy({
    required EmbeddedServerMobilePolicyDto policy,
  }) async {
    setPolicyCalls++;
    currentPolicy = policy;
    return currentPolicy;
  }

  Future<MobileAdmissionDecision> _updateEmbeddedServerMobileTelemetry({
    required MobileDeviceTelemetryDto telemetry,
  }) async {
    updateTelemetryCalls++;
    currentTelemetry = telemetry;
    return evaluateMobileAdmissionDecision(currentPolicy, currentTelemetry);
  }

  Future<MobileAdmissionDecision>
      _getEmbeddedServerMobileAdmissionDecision() async {
    getDecisionCalls++;
    return evaluateMobileAdmissionDecision(currentPolicy, currentTelemetry);
  }
}

class _StorageAnalyzerFfiHarness {
  int scanCalls = 0;
  int cleanCalls = 0;
  int pruneOrphansCalls = 0;
  int prunePrefixCalls = 0;
  int compactJjCalls = 0;
  final List<StorageItemEntryDto> items = <StorageItemEntryDto>[
    const StorageItemEntryDto(
      id: 'model:qwen3.5-2b-ffi',
      label: 'Qwen3.5-2B-MLX-4bit-Q4_0.flm',
      category: FfiStorageCategory.models,
      bytes: 241 * 1024 * 1024,
      path: 'models/Qwen3.5-2B-MLX-4bit-Q4_0.flm',
      reclaimable: true,
      compressible: false,
      detail: 'Rust FFI inspected model checkpoint (exact bytes)',
    ),
    const StorageItemEntryDto(
      id: 'jj:workspace_ffi_store',
      label: 'Workspace Jujutsu Store (.jj/repo/store)',
      category: FfiStorageCategory.jujutsuHistory,
      bytes: 48 * 1024 * 1024,
      path: '.jj/repo/store',
      reclaimable: false,
      compressible: true,
      detail: 'Rust FFI inspected Jujutsu op_store & commit pack',
    ),
    const StorageItemEntryDto(
      id: 'blob:orphan_ffi_attachment',
      label: 'orphan_frame_capture_ffi.png',
      category: FfiStorageCategory.orphanedBlobs,
      bytes: 12 * 1024 * 1024,
      path: 'blobs/orphan_frame_capture_ffi.png',
      reclaimable: true,
      compressible: false,
      detail: 'Rust FFI inspected orphaned attachment blob',
    ),
  ];

  late final StorageAnalyzerFfiBindings bindings = StorageAnalyzerFfiBindings(
    scanStorage: _scanStorage,
    cleanStorageItems: _cleanStorageItems,
    pruneOrphanedStorage: _pruneOrphanedStorage,
    pruneColdPrefixCaches: _pruneColdPrefixCaches,
    compactJujutsuStores: _compactJujutsuStores,
  );

  Future<StorageBreakdownReportDto> _scanStorage({
    required List<String> workspaceRoots,
    int? freeDiskBytes,
  }) async {
    scanCalls++;
    int total = 0;
    int reclaimable = 0;
    for (final StorageItemEntryDto item in items) {
      total += item.bytes;
      reclaimable += item.reclaimableBytes;
    }
    return StorageBreakdownReportDto(
      totalBytes: total,
      freeBytes: freeDiskBytes ?? (32 * 1024 * 1024 * 1024),
      reclaimableBytes: reclaimable,
      categories: const <StorageCategoryBreakdownDto>[],
      items: List<StorageItemEntryDto>.unmodifiable(items),
    );
  }

  Future<StorageCleanupReceiptDto> _cleanStorageItems({
    required List<StorageCleanupActionDto> actions,
  }) async {
    cleanCalls++;
    return StorageCleanupReceiptDto(
      reclaimedBytes: 20 * 1024 * 1024,
      compressedTrajectories: actions.length,
      summary: 'Cleaned ${actions.length} items via FFI',
    );
  }

  Future<StorageCleanupReceiptDto> _pruneOrphanedStorage({
    required List<String> workspaceRoots,
  }) async {
    pruneOrphansCalls++;
    return const StorageCleanupReceiptDto(
      reclaimedBytes: 12 * 1024 * 1024,
      deletedBlobs: 1,
      summary: 'Pruned 1 orphaned blob via FFI',
    );
  }

  Future<StorageCleanupReceiptDto> _pruneColdPrefixCaches({
    required List<String> workspaceRoots,
  }) async {
    prunePrefixCalls++;
    return const StorageCleanupReceiptDto(
      reclaimedBytes: 8 * 1024 * 1024,
      deletedPrefixCaches: 1,
      summary: 'Pruned cold prefix caches via FFI',
    );
  }

  Future<StorageCleanupReceiptDto> _compactJujutsuStores({
    required List<String> workspaceRoots,
  }) async {
    compactJjCalls++;
    return const StorageCleanupReceiptDto(
      reclaimedBytes: 20 * 1024 * 1024,
      compactedJjRepos: 1,
      summary: 'Compacted 1 Jujutsu store via FFI',
    );
  }
}

void main() {
  group(
      'L139.A.4 EmbeddedServerCard & StorageAnalyzerWorkbench Rust FFI Wiring',
      () {
    late _EmbeddedServerFfiHarness serverHarness;
    late _StorageAnalyzerFfiHarness storageHarness;

    setUp(() {
      serverHarness = _EmbeddedServerFfiHarness();
      storageHarness = _StorageAnalyzerFfiHarness();
      EmbeddedServerFfiBindings.active = serverHarness.bindings;
      StorageAnalyzerFfiBindings.active = storageHarness.bindings;
    });

    tearDown(() {
      EmbeddedServerFfiBindings.active = null;
      StorageAnalyzerFfiBindings.active = null;
    });

    testWidgets(
      'EmbeddedServerCard delegates mesh pairing and mobile policy/telemetry/admission to Rust FFI',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 960));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const Scaffold(
                body: SingleChildScrollView(
                  child: EmbeddedServerCard(
                    initialTelemetry: MobileDeviceTelemetryDto(
                      batteryPercent: 22,
                      isCharging: true,
                      thermalStatusLevel: 0,
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final String generatedPairingUri = generateClusterPairingUri(
          endpoint: 'http://127.0.0.1:8000/mcp',
          token: 'flm_sk_test',
          nodeSlug: 'mobile',
        );
        expect(generatedPairingUri, contains('flm-node://pair?'));
        expect(serverHarness.generateUriCalls, greaterThanOrEqualTo(1));
        expect(serverHarness.listNodesCalls, greaterThanOrEqualTo(1));
        expect(serverHarness.setPolicyCalls, greaterThanOrEqualTo(1));
        expect(serverHarness.updateTelemetryCalls, greaterThanOrEqualTo(1));
        expect(serverHarness.getDecisionCalls, greaterThanOrEqualTo(1));
        expect(
          find.textContaining('node_tablet (https://192.168.1.19:8080/mcp)'),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('mobile_policy_admission_badge')),
          findsOneWidget,
        );
        expect(find.text('ADMITTED'), findsOneWidget);

        // Pair a new mesh node via pairMeshNodeUri
        await tester.enterText(
          find.byKey(const Key('mesh_pairing_uri_input')),
          'flm-node://pair?endpoint=https://192.168.1.42:8080/mcp&token=flm_sk_peer&name=pixel9',
        );
        await tester.tap(find.byKey(const Key('pair_mesh_node_button')));
        await tester.pumpAndSettle();

        expect(serverHarness.pairNodeCalls, 1);
        expect(
          find.textContaining('node_pixel9 (https://192.168.1.42:8080/mcp)'),
          findsOneWidget,
        );

        // Unpair node_tablet via removePairedMeshNode
        expect(find.text('Paired Devices'), findsOneWidget);
        expect(find.text('Create Key'), findsOneWidget);
        await tester.tap(find.byTooltip('Unpair device').first);
        await tester.pumpAndSettle();
        expect(serverHarness.removeNodeCalls, 1);

        // Raise battery floor slider above 22% to trigger Paused reason
        final Slider slider = tester.widget<Slider>(
          find.byKey(const Key('mobile_policy_min_battery_slider')),
        );
        slider.onChanged?.call(35.0);
        await tester.pumpAndSettle();

        expect(serverHarness.currentPolicy.pauseBelowBatteryPct, 35);
        expect(
          find.textContaining('Paused: battery 22% is below threshold 35%'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'StorageAnalyzerWorkbench delegates scanStorage and cleanup actions to Rust FFI',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const Scaffold(
                body: SizedBox(
                  width: 1200,
                  height: 850,
                  child: StorageAnalyzerWorkbench(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify scanStorage loaded exact Rust FFI items instead of 512 MiB / 256 B estimates
        expect(storageHarness.scanCalls, greaterThanOrEqualTo(1));
        expect(
          find.text('Qwen3.5-2B-MLX-4bit-Q4_0.flm'),
          findsOneWidget,
        );
        expect(find.text('241.0 MB'), findsWidgets);
        expect(
          find.text('Workspace Jujutsu Store (.jj/repo/store)'),
          findsOneWidget,
        );

        // Trigger GC JJ Repos & Op-Log -> compactJujutsuStores()
        await tester.tap(find.byKey(const Key('storage_gc_jj_repos_button')));
        await tester.pumpAndSettle();
        expect(storageHarness.compactJjCalls, greaterThanOrEqualTo(1));
        expect(
          find.byKey(const Key('storage_analyzer_status_banner')),
          findsOneWidget,
        );

        // Trigger Smart Clean -> pruneOrphanedStorage() + pruneColdPrefixCaches() + compactJujutsuStores()
        await tester.tap(find.byKey(const Key('storage_smart_clean_button')));
        await tester.pumpAndSettle();
        expect(storageHarness.pruneOrphansCalls, 1);
        expect(storageHarness.prunePrefixCalls, 1);
        expect(storageHarness.compactJjCalls, greaterThanOrEqualTo(2));
        expect(
          find.textContaining('Smart Clean completed'),
          findsOneWidget,
        );
      },
    );
  });
}
