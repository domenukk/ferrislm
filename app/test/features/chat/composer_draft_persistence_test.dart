import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';

void main() {
  test(
      'L80.F.3 forwards draft updates through setComposerDraft and restores from backend after restart',
      () {
    String persistedBackendDraft = '';
    final List<String> persistedHistory = <String>[];

    // 1. Session 1 before process death: user types a draft, triggering setComposerDraft.
    final container1 = ProviderContainer(
      overrides: <Override>[
        composerProvider.overrideWith((ref) {
          return ComposerNotifier(
            activeConversationId: 'conv_test_1',
            onPersistDraft: (
              String? convId,
              String draftText, [
              List<String> historyEntries = const <String>[],
            ]) {
              expect(convId, equals('conv_test_1'));
              persistedBackendDraft = draftText;
            },
          );
        }),
      ],
    );
    addTearDown(container1.dispose);

    final notifier1 = container1.read(composerProvider.notifier);
    notifier1.updateText('Explain Q4_K_M dequantization');
    notifier1.recordSubmission('Explain Q4_K_M dequantization');
    persistedHistory.addAll(container1.read(composerProvider).historyEntries);
    notifier1.updateText(
      'Please optimize the WGSL subgroup matrix multiply for ',
    );

    expect(
      persistedBackendDraft,
      equals('Please optimize the WGSL subgroup matrix multiply for '),
    );

    // 2. Simulate process death & cold restart in a brand-new ProviderContainer reading from backend.
    final container2 = ProviderContainer();
    addTearDown(container2.dispose);

    final notifier2 = container2.read(composerProvider.notifier);
    expect(container2.read(composerProvider).text, isEmpty);

    notifier2.applyBackendDraft(
      composerDraft: persistedBackendDraft,
      promptHistory: persistedHistory,
    );

    final restored = container2.read(composerProvider);
    expect(
      restored.text,
      equals('Please optimize the WGSL subgroup matrix multiply for '),
    );
    expect(
      restored.savedDraft,
      equals('Please optimize the WGSL subgroup matrix multiply for '),
    );
    expect(
      restored.historyEntries,
      equals(<String>['Explain Q4_K_M dequantization']),
    );
    expect(restored.canSubmit, isTrue);
  });
}
