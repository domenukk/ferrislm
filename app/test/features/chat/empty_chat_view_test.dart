import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_protocol.dart';
import 'package:ferrislm_app/src/core/services/worker_protocol_generated.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/widgets/brand_icon.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

void main() {
  group('EmptyChatView Widget Tests', () {
    testWidgets(
        'renders calm Ferris brand hero and FerrisLM title without extra setup chrome when a model is active',
        (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: const MaterialApp(home: Scaffold(body: EmptyChatView())),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(BrandIcon), findsOneWidget);
      expect(find.text(StringConstants.appTitle), findsOneWidget);
      expect(
        find.byKey(const Key('empty_chat_open_models_button')),
        findsNothing,
      );
      expect(
        find.byKey(const Key('empty_chat_model_setup_card')),
        findsNothing,
      );
    });

    testWidgets(
      'shows recommended qwen3-4b setup action when no model is installed',
      (tester) async {
        final uninstalledEntry = ModelCatalogueEntry(
          id: EmptyChatView.recommendedModelId,
          displayName: 'Qwen 3.5 4B',
          hubRepo: 'mlx-community/Qwen3-4B-4bit',
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          appRamOverheadBytes: BigInt.zero,
          architecture: 'qwen3',
          numHiddenLayers: null,
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(
                  catalogue: <ModelCatalogueEntry>[uninstalledEntry],
                ),
              ),
            ],
            child: const MaterialApp(home: Scaffold(body: EmptyChatView())),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_model_setup_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key(
                'empty_chat_download_model_${EmptyChatView.recommendedModelId}'),
          ),
          findsOneWidget,
        );
        expect(find.text('Download Qwen 3.5 4B'), findsOneWidget);
        expect(
          find.text('Download ${EmptyChatView.recommendedModelId}'),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_open_models_button')),
          findsOneWidget,
        );
        expect(find.text(EmptyChatView.welcomeSetupSubtitle), findsOneWidget);
        expect(
          find.byKey(const Key(EmptyChatView.openHfHubButtonKey)),
          findsOneWidget,
        );
        expect(find.text(EmptyChatView.browseHuggingFaceLabel), findsOneWidget);
        final BrandIcon welcomeHero =
            tester.widget<BrandIcon>(find.byType(BrandIcon));
        expect(welcomeHero.moodOverride, equals(FerrisMood.typing));

        // Tapping Browse Hugging Face opens Models route directly on the Hub Explorer tab.
        await tester
            .tap(find.byKey(const Key(EmptyChatView.openHfHubButtonKey)));
        await tester.pumpAndSettle();
        final Element element = tester.element(find.byType(EmptyChatView));
        final RouterState routerState =
            ProviderScope.containerOf(element).read(routerProvider);
        expect(routerState.currentRoute, equals(AppRoute.models));
        expect(routerState.initialModelsHubTab, isTrue);
      },
    );

    test(
      'WebGpuWorkerProtocol evicts < 1 MiB poisoned non-test OPFS models while preserving test-org fixtures',
      () {
        const WorkerOpfsCachedModelEntry poisonedQwen =
            WorkerOpfsCachedModelEntry(
          repoId: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
          totalBytes: 61312,
          verifiedFiles: 3,
        );
        const WorkerOpfsCachedModelEntry realQwen = WorkerOpfsCachedModelEntry(
          repoId: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
          totalBytes: 625000000,
          verifiedFiles: 7,
        );
        const WorkerOpfsCachedModelEntry testOrgFixture =
            WorkerOpfsCachedModelEntry(
          repoId: 'test-org/tiny-flm',
          totalBytes: 61312,
          verifiedFiles: 3,
        );

        expect(
          WebGpuWorkerProtocol.isPoisonedTinyProductionOpfsEntry(poisonedQwen),
          isTrue,
        );
        expect(
          WebGpuWorkerProtocol.isPoisonedTinyProductionOpfsEntry(realQwen),
          isFalse,
        );
        expect(
          WebGpuWorkerProtocol.isPoisonedTinyProductionOpfsEntry(
              testOrgFixture),
          isFalse,
        );

        final List<String> detectedPoisoned = <String>[];
        String? selectedDefault;
        final List<ModelCatalogueEntry> entries =
            WebGpuWorkerProtocol.parseCachedModelsResponse(
          response: const WorkerResponseCachedModelsList(
            requestId: 1,
            models: <WorkerOpfsCachedModelEntry>[poisonedQwen],
          ),
          requestId: 1,
          onSelectDefaultModel: (String id) => selectedDefault = id,
          onPoisonedEntryDetected: detectedPoisoned.add,
        );

        expect(
          detectedPoisoned,
          equals(<String>['mlx-community/Qwen3.5-0.8B-MLX-4bit']),
        );
        expect(selectedDefault, isNull);
        expect(
          entries.where((ModelCatalogueEntry e) =>
              e.installState == ModelInstallState.ready),
          isEmpty,
        );
      },
    );

    testWidgets('brand hero renders without an opaque accent backplate', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: const MaterialApp(home: Scaffold(body: EmptyChatView())),
        ),
      );
      await tester.pumpAndSettle();

      final hero = tester.widget<BrandIcon>(find.byType(BrandIcon));
      expect(hero.size, equals(EmptyChatView.heroIconSize));
      expect(hero.showGlow, isTrue);

      // The mascot mark must never be painted onto a solid accent-colored box.
      final backplates = find.ancestor(
        of: find.byType(BrandIcon),
        matching: find.byWidgetPredicate((widget) {
          if (widget is! Container) return false;
          final decoration = widget.decoration;
          return decoration is BoxDecoration && decoration.color != null;
        }),
      );
      expect(backplates, findsNothing);
    });
  });
}
