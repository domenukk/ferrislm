import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import '../../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/allowed_models_card.dart';

void main() {
  Future<ProviderContainer> pumpCard(
    WidgetTester tester, {
    required Set<String> allowed,
    required void Function(String modelId, bool allowed) onToggle,
  }) async {
    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService.instant()),
      ],
    );
    addTearDown(container.dispose);
    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: AllowedModelsCard(
                isModelAllowed: allowed.contains,
                onToggleModel: onToggle,
              ),
            ),
          ),
        ),
      ),
    );
    return container;
  }

  group('AllowedModelsCard', () {
    testWidgets('shows a progress indicator until the catalogue is loaded', (
      tester,
    ) async {
      await pumpCard(tester, allowed: <String>{}, onToggle: (_, __) {});

      expect(
        find.byKey(const Key('allowed_models_catalogue_loading')),
        findsOneWidget,
      );

      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('allowed_models_catalogue_loading')),
        findsNothing,
      );
    });

    testWidgets('lists the backend catalogue with the allowlist checked', (
      tester,
    ) async {
      final ProviderContainer container = await pumpCard(
        tester,
        allowed: <String>{MockModelCatalogue.installedTextOnlyId},
        onToggle: (_, __) {},
      );
      await tester.pumpAndSettle();

      final List<String> catalogueIds = container
          .read(modelManagerProvider)
          .models
          .where(
            (model) => AllowedModelsCard.isSupportedOnCurrentPlatform(
              model,
              isWeb: false,
              platform: ThemeData().platform,
            ),
          )
          .map((model) => model.id)
          .toList(growable: false);
      expect(catalogueIds, isNotEmpty);
      for (final String id in catalogueIds) {
        final Finder tile = find.byKey(Key('allowed_model_toggle_$id'));
        expect(tile, findsOneWidget);
        expect(
          tester.widget<CheckboxListTile>(tile).value,
          id == MockModelCatalogue.installedTextOnlyId,
        );
      }
      expect(find.byType(CheckboxListTile), findsNWidgets(catalogueIds.length));
    });

    testWidgets('toggling a row reports the catalogue id and new value', (
      tester,
    ) async {
      final List<(String, bool)> toggles = <(String, bool)>[];
      await pumpCard(
        tester,
        allowed: <String>{MockModelCatalogue.installedTextOnlyId},
        onToggle: (String id, bool allowed) => toggles.add((id, allowed)),
      );
      await tester.pumpAndSettle();

      await tester.tap(
        find.byKey(
          const Key(
            'allowed_model_toggle_${MockModelCatalogue.installedMultimodalId}',
          ),
        ),
      );
      await tester.tap(
        find.byKey(
          const Key(
            'allowed_model_toggle_${MockModelCatalogue.installedTextOnlyId}',
          ),
        ),
      );

      expect(toggles, <(String, bool)>[
        (MockModelCatalogue.installedMultimodalId, true),
        (MockModelCatalogue.installedTextOnlyId, false),
      ]);
    });
  });
}
