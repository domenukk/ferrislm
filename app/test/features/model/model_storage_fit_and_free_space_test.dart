import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/disk_budget_widget.dart';
import 'package:ferrislm_app/src/features/model/presentation/hf_browser_download_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/free_space_sheet.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/hub_model_card.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

const int _kMib = 1024 * 1024;
const int _kGib = 1024 * 1024 * 1024;

ModelItem _localModel({
  required String id,
  required String name,
  required int sizeBytes,
  ModelStatus status = ModelStatus.ready,
}) =>
    ModelItem(
      id: id,
      name: name,
      description: name,
      sizeBytes: sizeBytes,
      status: status,
      installState: status == ModelStatus.ready
          ? ModelInstallState.ready
          : ModelInstallState.notInstalled,
      capabilities: const ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsTools: false,
      ),
    );

class _FakeModelManagerNotifier extends ModelManagerNotifier {
  final List<String> deletedIds = <String>[];
  int refreshStorageCalls = 0;

  _FakeModelManagerNotifier(ModelManagerState initial)
      : super(MockBackendService()) {
    state = initial;
  }

  @override
  Future<void> refreshCatalogue() async {}

  @override
  Future<void> deleteModel(String modelId) async {
    deletedIds.add(modelId);
    final int removedBytes = state.models
        .where((ModelItem m) => m.id == modelId)
        .fold<int>(0, (int s, ModelItem m) => s + m.sizeBytes);
    state = state.copyWith(
      models: state.models
          .where((ModelItem m) => m.id != modelId)
          .toList(growable: false),
      usedDiskBytes: (state.usedDiskBytes - removedBytes).clamp(0, 1 << 60),
      availableDiskBytes: state.availableDiskBytes + removedBytes,
    );
  }

  @override
  Future<void> refreshStorageStats() async {
    refreshStorageCalls += 1;
  }
}

void main() {
  group('ModelStorageFit & FormattingUtils', () {
    test('requiredWithHeadroom matches flm_get 1.05x ceiling without overflow',
        () {
      expect(ModelStorageFit.requiredWithHeadroom(0), 0);
      expect(ModelStorageFit.requiredWithHeadroom(100), 105);
      expect(ModelStorageFit.requiredWithHeadroom(101), 107);
      expect(ModelStorageFit.requiredWithHeadroom(880000000), 924000000);
      expect(FormattingUtils.formatBytes(2 * 1024 * _kGib), '2.00 TB');
    });

    test('formats legacy raw-byte quota errors into GB and shortfall', () {
      const String raw =
          'Storage quota exceeded: required 6979321856 bytes, available 4294967296 bytes';
      final String formatted =
          HfBrowserDownloadCard.sanitizeBrowserStorageLabel(raw);
      expect(
        formatted,
        'Not enough storage: needs 6.50 GB, 4.00 GB free (free 2.50 GB more)',
      );
      expect(formatted, isNot(contains('6979321856')));
      expect(ModelStorageFit.isQuotaErrorMessage(formatted), isTrue);
    });

    test(
        'classifies reclaimable vs exceedsQuota and sorts candidates largest first preferring inactive',
        () {
      final List<ModelItem> installed = <ModelItem>[
        _localModel(id: 'small', name: 'Small 0.8B', sizeBytes: 600 * _kMib),
        _localModel(id: 'active-big', name: 'Active 8B', sizeBytes: 5 * _kGib),
        _localModel(
          id: 'inactive-med',
          name: 'Inactive 4B',
          sizeBytes: 3 * _kGib,
        ),
      ];

      // Needs ceil(4 * 1.05) = 4.20 GiB; 2.00 GiB free -> short 2.20 GiB.
      // Inactive 4B (3 GiB) alone covers 2.20 GiB without touching Active 8B!
      final ModelStorageFit reclaimable = ModelStorageFit.evaluate(
        modelBytes: 4 * _kGib,
        freeDiskBytes: 2 * _kGib,
        totalBudgetBytes: 12 * _kGib,
        installedModels: installed,
        activeModelId: 'active-big',
      );
      expect(reclaimable.status, ModelStorageFitStatus.insufficientReclaimable);
      expect(
        reclaimable.pruneCandidates.map((ModelItem m) => m.id).toList(),
        <String>['active-big', 'inactive-med', 'small'],
      );
      expect(reclaimable.suggestedPruneIds, <String>{'inactive-med'});
      expect(reclaimable.compactActionLabel, 'Free 2.2 GB');
      expect(reclaimable.tooltip, contains('4.20 GB'));
      expect(reclaimable.tooltip, contains('2.00 GB free'));

      // Needs 21 GiB; max possible is 2 + 8.59 = 10.59 GiB -> exceeds quota!
      final ModelStorageFit tooBig = ModelStorageFit.evaluate(
        modelBytes: 20 * _kGib,
        freeDiskBytes: 2 * _kGib,
        totalBudgetBytes: 12 * _kGib,
        installedModels: installed,
        activeModelId: 'active-big',
      );
      expect(tooBig.status, ModelStorageFitStatus.insufficientExceedsQuota);
      expect(tooBig.compactActionLabel, 'Too large');
      expect(tooBig.tooltip, contains('21.00 GB'));
      expect(tooBig.tooltip, contains('max'));
    });

    test('returns unknown when disk size or free space is unknown', () {
      final ModelStorageFit unknown = ModelStorageFit.evaluate(
        modelBytes: 4 * _kGib,
        freeDiskBytes: null,
        totalBudgetBytes: 0,
        installedModels: const <ModelItem>[],
      );
      expect(unknown.status, ModelStorageFitStatus.unknown);
      expect(unknown.isInsufficient, isFalse);
    });
  });

  group('HubModelCard, DiskBudgetWidget, and FreeSpaceSheet widgets', () {
    testWidgets(
        'HubModelCard hides download icon for Too large and shows Free X GB when reclaimable',
        (WidgetTester tester) async {
      bool freeTapped = false;
      bool downloadTapped = false;
      final HubModelSummaryDto summary = HubModelSummaryDto(
        repoId: 'org/Large-Model-9B',
        modelName: 'Large-Model-9B',
        author: 'org',
        formattedParams: '9B',
        estimatedDiskBytes: 6 * _kGib,
        downloads: 1200,
        likes: 50,
        compatibilityKind: FlmCompatibilityKindDto.supported,
        compatibilityBadge: 'Compatible',
        compatibilityDetail: '',
        quantizationHint: '4-bit',
        tags: const <String>[],
        isPinnedOfficial: false,
        trendingScore: 10.0,
        deviceFitBadge: '',
      );

      final ModelStorageFit reclaimableFit = ModelStorageFit.evaluate(
        modelBytes: 6 * _kGib,
        freeDiskBytes: 2 * _kGib,
        totalBudgetBytes: 10 * _kGib,
        installedModels: <ModelItem>[
          _localModel(id: 'old-8b', name: 'Old 8B', sizeBytes: 5 * _kGib),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HubModelCard(
              item: summary,
              storageFit: reclaimableFit,
              onFreeSpacePressed: () => freeTapped = true,
              onActionPressed: () => downloadTapped = true,
            ),
          ),
        ),
      );

      expect(find.text(reclaimableFit.compactActionLabel), findsOneWidget);
      await tester
          .tap(find.byKey(const Key('hub_model_download_org/Large-Model-9B')));
      expect(freeTapped, isTrue);
      expect(downloadTapped, isFalse);

      final ModelStorageFit exceedsFit = ModelStorageFit.evaluate(
        modelBytes: 60 * _kGib,
        freeDiskBytes: 2 * _kGib,
        totalBudgetBytes: 10 * _kGib,
        installedModels: <ModelItem>[
          _localModel(id: 'old-8b', name: 'Old 8B', sizeBytes: 5 * _kGib),
        ],
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HubModelCard(
              item: summary,
              storageFit: exceedsFit,
              onActionPressed: () => downloadTapped = true,
            ),
          ),
        ),
      );

      expect(find.text('Too large'), findsOneWidget);
      final FilledButton disabledBtn = tester.widget<FilledButton>(
        find.byKey(const Key('hub_model_download_org/Large-Model-9B')),
      );
      expect(disabledBtn.onPressed, isNull);
    });

    testWidgets(
        'FreeSpaceSheet preselects largest inactive model, deletes it, refreshes quota, and triggers download',
        (WidgetTester tester) async {
      final List<ModelItem> models = <ModelItem>[
        _localModel(id: 'm-small', name: 'Tiny 0.8B', sizeBytes: 500 * _kMib),
        _localModel(id: 'm-large', name: 'Heavy 8B', sizeBytes: 5 * _kGib),
        _localModel(id: 'm-active', name: 'Active 4B', sizeBytes: 3 * _kGib),
      ];
      final _FakeModelManagerNotifier fakeNotifier = _FakeModelManagerNotifier(
        ModelManagerState(
          models: models,
          activeModelId: 'm-active',
          usedDiskBytes: 8 * _kGib + 500 * _kMib,
          availableDiskBytes: 1 * _kGib,
          totalBudgetBytes: 10 * _kGib,
        ),
      );
      final ModelStorageFit fit =
          fakeNotifier.state.storageFitForBytes(4 * _kGib);
      bool downloadStarted = false;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            modelManagerProvider.overrideWith((_) => fakeNotifier),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext ctx) => Column(
                  children: <Widget>[
                    DiskBudgetWidget(
                      usedBytes: 8 * _kGib,
                      totalBudgetBytes: 10 * _kGib,
                      freeBytes: 1 * _kGib,
                      onManageStorage: () => FreeSpaceSheet.showForFit(
                        ctx,
                        modelName: 'Qwen3.5-4B',
                        fit: fit,
                        onSpaceFreedAndDownload: () => downloadStarted = true,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.byKey(FreeSpaceSheetKeys.diskBudgetAction));
      await tester.pumpAndSettle();

      expect(find.byKey(FreeSpaceSheetKeys.sheet), findsOneWidget);
      expect(find.text('Remove & Download'), findsOneWidget);

      // Verify largest-first ordering (Heavy 8B above Active 4B above Tiny 0.8B).
      final double yLarge =
          tester.getTopLeft(find.byKey(const Key('free_space_row_m-large'))).dy;
      final double yActive = tester
          .getTopLeft(find.byKey(const Key('free_space_row_m-active')))
          .dy;
      final double ySmall =
          tester.getTopLeft(find.byKey(const Key('free_space_row_m-small'))).dy;
      expect(yLarge, lessThan(yActive));
      expect(yActive, lessThan(ySmall));

      await tester.tap(find.byKey(FreeSpaceSheetKeys.confirmButton));
      await tester.pumpAndSettle();

      expect(fakeNotifier.deletedIds, <String>['m-large']);
      expect(fakeNotifier.refreshStorageCalls, greaterThanOrEqualTo(1));
      expect(downloadStarted, isTrue);
    });

    testWidgets(
      'FreeSpaceSheet caps desktop width and dismisses on downward drag',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final _FakeModelManagerNotifier fakeNotifier =
            _FakeModelManagerNotifier(
          ModelManagerState(
            models: <ModelItem>[
              _localModel(id: 'm-1', name: 'Qwen 0.8B', sizeBytes: 615400000),
            ],
            usedDiskBytes: 615400000,
            availableDiskBytes: 10 * _kGib,
            totalBudgetBytes: 10 * _kGib,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              modelManagerProvider.overrideWith((_) => fakeNotifier),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext ctx) => ElevatedButton(
                    key: const Key('open_free_space_btn'),
                    onPressed: () => FreeSpaceSheet.show(ctx),
                    child: const Text('Open'),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_free_space_btn')));
        await tester.pumpAndSettle();

        expect(
          tester.getSize(find.byKey(FreeSpaceSheetKeys.sheet)).width,
          lessThanOrEqualTo(560.0),
        );
        expect(find.byKey(FreeSpaceSheetKeys.dragHandle), findsOneWidget);

        await tester.drag(
          find.byKey(FreeSpaceSheetKeys.dragHandle),
          const Offset(0.0, 180.0),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(FreeSpaceSheetKeys.sheet), findsNothing);
      },
    );
  });
}
