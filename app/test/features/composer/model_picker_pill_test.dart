import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/model_picker_pill.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FixedModelManagerNotifier extends ModelManagerNotifier {
  _FixedModelManagerNotifier(super.service, ModelManagerState initial) {
    state = initial;
  }

  @override
  Future<void> refreshCatalogue() async {}
}

const ModelModalityCapabilities _textOnly = ModelModalityCapabilities(
  supportsVision: false,
  supportsAudio: false,
  supportsTools: false,
  supportsThinking: false,
);

const ModelItem _downloaded = ModelItem(
  id: 'edge0-8b',
  name: 'edge0-8b',
  description: 'Edge0/Edge0-8B-A1B-preview',
  sizeBytes: 4360000000,
  status: ModelStatus.ready,
  capabilities: _textOnly,
);

const ModelItem _active = ModelItem(
  id: 'Qwen3.5-0.8B-MLX-4bit',
  name: 'Qwen3.5-0.8B-MLX-4bit',
  description: 'Qwen3.5',
  sizeBytes: 258600000,
  status: ModelStatus.ready,
  capabilities: _textOnly,
);

const ModelItem _notDownloaded = ModelItem(
  id: 'edge0-35b',
  name: 'edge0-35b',
  description: 'Edge0/Edge0-35B-A3B-preview',
  sizeBytes: 20000000000,
  status: ModelStatus.ready,
  installState: ModelInstallState.notInstalled,
  capabilities: _textOnly,
);

Future<ProviderContainer> _pumpPicker(WidgetTester tester) async {
  final MockBackendService backend = MockBackendService();
  final ProviderContainer container = ProviderContainer(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(backend),
      modelManagerProvider.overrideWith(
        (Ref ref) => _FixedModelManagerNotifier(
          backend,
          ModelManagerState(
            models: const <ModelItem>[_active, _downloaded, _notDownloaded],
            activeModelId: _active.id,
            catalogueState: ModelCatalogueLoadState.loaded,
          ),
        ),
      ),
    ],
  );
  addTearDown(container.dispose);
  await tester.pumpWidget(
    UncontrolledProviderScope(
      container: container,
      child: const MaterialApp(
        home: Scaffold(body: Center(child: ModelPickerPill())),
      ),
    ),
  );
  await tester.pumpAndSettle();
  return container;
}

Future<void> _openMenu(WidgetTester tester) async {
  await tester.tap(
    find.byKey(const ValueKey<String>('composer_model_picker_pill')),
  );
  await tester.pumpAndSettle();
}

void main() {
  group('ModelPickerPill', () {
    testWidgets('pill shows Auto when no model is pinned',
        (WidgetTester tester) async {
      await _pumpPicker(tester);
      expect(find.text('Auto'), findsOneWidget);
    });

    testWidgets(
      'menu lists only downloaded models, never unconfigured tiers',
      (WidgetTester tester) async {
        final ProviderContainer container = await _pumpPicker(tester);
        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .setActiveTierModel(ModelTierSlotOption.tiny, _active.id);
        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .setActiveTierModel(ModelTierSlotOption.medium, _downloaded.id);
        await tester.pump();
        await _openMenu(tester);

        expect(find.byKey(const Key('composer_auto_option')), findsOneWidget);
        expect(
          find.byKey(const Key('composer_model_option_edge0-8b')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('composer_model_option_Qwen3.5-0.8B-MLX-4bit')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('composer_model_option_edge0-35b')),
          findsNothing,
        );
        expect(find.textContaining('Not configured'), findsNothing);
        expect(find.textContaining('GB · Medium tier'), findsOneWidget);
        expect(
          find.textContaining(ModelTierSlotOption.medium.bestFor),
          findsOneWidget,
        );
        expect(
          find.textContaining(ModelTierSlotOption.tiny.bestFor),
          findsOneWidget,
        );
        expect(find.byKey(const Key('composer_model_manager_entry')),
            findsOneWidget);
      },
    );

    testWidgets(
      'ActiveTierAssignmentBar surfaces shared Rust tier guidance in slot menus',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: Center(child: ActiveTierAssignmentBar())),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester
            .tap(find.byKey(const Key('active_tier_slot_selector_small')));
        await tester.pumpAndSettle();
        expect(find.text(ModelTierSlotOption.small.label), findsOneWidget);
        expect(find.text(ModelTierSlotOption.small.bestFor), findsOneWidget);
      },
    );

    testWidgets('selecting a model pins it, Auto clears the pin',
        (WidgetTester tester) async {
      final ProviderContainer container = await _pumpPicker(tester);

      await _openMenu(tester);
      await tester.tap(find.byKey(const Key('composer_model_option_edge0-8b')));
      await tester.pumpAndSettle();
      expect(
          container.read(composerProvider).selectedModelOverride, 'edge0-8b');
      expect(find.text('edge0-8b'), findsOneWidget);

      await _openMenu(tester);
      await tester.tap(find.byKey(const Key('composer_auto_option')));
      await tester.pumpAndSettle();
      expect(container.read(composerProvider).selectedModelOverride, isNull);
    });
  });
}
