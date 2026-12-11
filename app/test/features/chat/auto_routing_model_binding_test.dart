// Verifies `Auto` model routing in [ChatTurnDispatchCoordinator.resolveModelBinding]:
// small model for quick prompts, larger model for heavy prompts, stickiness to a
// larger model that is already loaded, and explicit pins bypassing routing.
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_dispatch_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

const String _smallId = 'Qwen3.5-0.8B-MLX-4bit';
const String _largeId = 'Qwen3.5-4B-MLX-4bit';

const ModelModalityCapabilities _caps = ModelModalityCapabilities(
  supportsVision: false,
  supportsAudio: false,
  supportsThinking: true,
  supportsTools: true,
);

ModelItem _model(String id, int sizeBytes) => ModelItem(
      id: id,
      name: id,
      description: id,
      sizeBytes: sizeBytes,
      capabilities: _caps,
      status: ModelStatus.ready,
      installState: ModelInstallState.ready,
    );

class _FixedModelManagerNotifier extends ModelManagerNotifier {
  _FixedModelManagerNotifier(super.backend, ModelManagerState fixed,
      {this.loadedId, this.mountSucceeds = true}) {
    state = fixed;
  }

  String? loadedId;
  bool mountSucceeds;
  final List<String> mountCalls = <String>[];

  @override
  Future<void> refreshCatalogue() async {}

  @override
  String? get mountedModelId => loadedId;

  @override
  Future<bool> ensureModelMounted(String modelId,
      {Duration timeout = const Duration(minutes: 3)}) async {
    mountCalls.add(modelId);
    final bool ok = mountSucceeds || modelId == loadedId;
    if (ok) {
      loadedId = modelId;
      state = state.copyWith(activeModelId: modelId);
    } else {
      loadedId = null;
    }
    // A failed target load must not block restoring the previous model.
    mountSucceeds = mountSucceeds || !ok;
    return ok;
  }
}

final _refProvider = Provider<Ref>((ref) => ref);

ProviderContainer _container({
  required List<ModelItem> models,
  required String activeModelId,
  Map<String, ModelFitnessDto> fitness = const <String, ModelFitnessDto>{},
  String? mounted,
  bool mountSucceeds = true,
}) {
  final backend = MockBackendService();
  final container = ProviderContainer(
    overrides: [
      backendServiceProvider.overrideWithValue(backend),
      modelManagerProvider.overrideWith(
        (ref) => _FixedModelManagerNotifier(
          backend,
          ModelManagerState(
            models: models,
            activeModelId: activeModelId,
            catalogueState: ModelCatalogueLoadState.loaded,
            modelFitnessById: fitness,
          ),
          loadedId: mounted ?? activeModelId,
          mountSucceeds: mountSucceeds,
        ),
      ),
    ],
  );
  addTearDown(container.dispose);
  return container;
}

ModelFitnessDto _verdict(String id, ModelFitVerdict v) => ModelFitnessDto(
      modelId: id,
      verdict: v,
      badgeLabel: v.badgeLabel,
      plannedContextLen: 4096,
      plannedPrefillChunk: 512,
      residentWeightBytes: 0,
      kvCacheBytes: 0,
      totalPlannedBytes: 0,
      availableBudgetBytes: 0,
      shortfallBytes: 0,
    );

const String _quickPrompt = 'Hi there!';
const String _mediumPrompt =
    'Can you explain in two short sentences why the sky looks blue during '
    'the day but red at sunset?';
final String _heavyPrompt =
    'Write a detailed, step-by-step technical design for a distributed '
            'key-value store with leader election, log replication, snapshotting, '
            'membership changes and linearizable reads. ' *
        3;

const AttachmentItem _image = AttachmentItem(
  id: 'att_1',
  name: 'diagram.png',
  mimeType: 'image/png',
  sizeBytes: 2048,
  contentHash: 'hash_att_1',
);

void main() {
  final models = <ModelItem>[
    _model(_largeId, 2600000000),
    _model(_smallId, 625000000),
  ];

  group('Auto routing with small model loaded', () {
    late ProviderContainer c;
    late Ref ref;
    setUp(() {
      c = _container(models: models, activeModelId: _smallId);
      ref = c.read(_refProvider);
    });

    test('quick prompt stays on the small model', () {
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _quickPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _smallId);
      expect(b.reason, startsWith('Auto'));
    });

    test('medium prompt uses the currently selected (small) model', () {
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _mediumPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _smallId);
    });

    test('heavy prompt escalates to the larger model', () {
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _largeId);
      expect(b.reason, contains('Deep'));
    });

    test('attachment escalates to the larger model', () {
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _quickPrompt,
        attachments: const <AttachmentItem>[_image],
      );
      expect(b.modelId, _largeId);
    });

    test('explicit pin bypasses routing', () {
      c
          .read(composerProvider.notifier)
          .setModelOverride(_smallId, persist: false);
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _smallId);
      expect(b.reason, 'Pinned');
    });
  });

  group('Auto routing with larger model already loaded', () {
    late Ref ref;
    setUp(() {
      final c = _container(models: models, activeModelId: _largeId);
      ref = c.read(_refProvider);
    });

    for (final (String label, String prompt) in <(String, String)>[
      ('quick', _quickPrompt),
      ('medium', _mediumPrompt),
    ]) {
      test('$label prompt reuses the loaded larger model (no swap)', () {
        final b = ChatTurnDispatchCoordinator.resolveModelBinding(
          ref: ref,
          prompt: prompt,
          attachments: const <AttachmentItem>[],
        );
        expect(b.modelId, _largeId);
      });
    }

    test('heavy prompt stays on the loaded larger model', () {
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _largeId);
    });
  });

  group('Auto routing respects device memory', () {
    test('heavy prompt never escalates to a model that does not fit', () {
      final c = _container(
        models: models,
        activeModelId: _smallId,
        fitness: <String, ModelFitnessDto>{
          _smallId: _verdict(_smallId, ModelFitVerdict.fit),
          _largeId: _verdict(_largeId, ModelFitVerdict.oom),
        },
      );
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: c.read(_refProvider),
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _smallId);
    });

    test('tight-fit larger model is still eligible', () {
      final c = _container(
        models: models,
        activeModelId: _smallId,
        fitness: <String, ModelFitnessDto>{
          _smallId: _verdict(_smallId, ModelFitVerdict.fit),
          _largeId: _verdict(_largeId, ModelFitVerdict.tight),
        },
      );
      final b = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: c.read(_refProvider),
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      expect(b.modelId, _largeId);
    });
  });

  group('Routed model is actually loaded before the turn is sent', () {
    _FixedModelManagerNotifier mgr(ProviderContainer c) =>
        c.read(modelManagerProvider.notifier) as _FixedModelManagerNotifier;

    test('escalation loads the larger model, then later quick prompts stay',
        () async {
      final c = _container(models: models, activeModelId: _smallId);
      final ref = c.read(_refProvider);
      final routed = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _heavyPrompt,
        attachments: const <AttachmentItem>[],
      );
      final eff = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: ref,
        binding: routed,
        anotherTurnStreaming: false,
      );
      expect(eff.modelId, _largeId);
      expect(mgr(c).mountCalls, <String>[_largeId]);
      expect(mgr(c).mountedModelId, _largeId);

      // Larger model is now loaded: a quick follow-up must not swap back.
      final quick = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: ref,
        prompt: _quickPrompt,
        attachments: const <AttachmentItem>[],
      );
      final eff2 = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: ref,
        binding: quick,
        anotherTurnStreaming: false,
      );
      expect(eff2.modelId, _largeId);
      expect(mgr(c).mountCalls, <String>[_largeId], reason: 'no second swap');
    });

    test('already-loaded model is not reloaded', () async {
      final c = _container(models: models, activeModelId: _smallId);
      final eff = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: c.read(_refProvider),
        binding: (modelId: _smallId, reason: 'Auto · Fast'),
        anotherTurnStreaming: false,
      );
      expect(eff.modelId, _smallId);
      expect(mgr(c).mountCalls, isEmpty);
    });

    test('does not swap models while another chat is streaming', () async {
      final c = _container(models: models, activeModelId: _smallId);
      final eff = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: c.read(_refProvider),
        binding: (modelId: _largeId, reason: 'Auto · Deep'),
        anotherTurnStreaming: true,
      );
      expect(eff.modelId, _smallId);
      expect(eff.reason, contains('kept loaded'));
      expect(mgr(c).mountCalls, isEmpty);
    });

    test('failed load falls back to the previously loaded model', () async {
      final c = _container(
        models: models,
        activeModelId: _smallId,
        mountSucceeds: false,
      );
      final eff = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: c.read(_refProvider),
        binding: (modelId: _largeId, reason: 'Auto · Deep'),
        anotherTurnStreaming: false,
      );
      expect(eff.modelId, _smallId);
      expect(eff.reason, contains('load failed'));
      expect(mgr(c).mountCalls, <String>[_largeId, _smallId]);
      expect(mgr(c).mountedModelId, _smallId);
    });

    test('cloud models need no local load', () async {
      final c = _container(models: models, activeModelId: _smallId);
      final eff = await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
        ref: c.read(_refProvider),
        binding: (modelId: 'cloud:gemini-3.8-flash', reason: 'Auto · Cloud'),
        anotherTurnStreaming: false,
      );
      expect(eff.modelId, 'cloud:gemini-3.8-flash');
      expect(mgr(c).mountCalls, isEmpty);
    });
  });

  group('Auto routing with a single installed model', () {
    test('every prompt goes to the only model', () {
      final c = _container(
        models: <ModelItem>[_model(_smallId, 625000000)],
        activeModelId: _smallId,
      );
      final ref = c.read(_refProvider);
      for (final p in <String>[_quickPrompt, _mediumPrompt, _heavyPrompt]) {
        final b = ChatTurnDispatchCoordinator.resolveModelBinding(
          ref: ref,
          prompt: p,
          attachments: const <AttachmentItem>[],
        );
        expect(b.modelId, _smallId, reason: p);
      }
    });
  });
}
