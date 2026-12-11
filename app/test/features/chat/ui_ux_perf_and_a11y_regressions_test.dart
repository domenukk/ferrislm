import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/model_fit_face_badge.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_model_badge.dart';
import 'package:ferrislm_app/src/features/chat/providers/scroll_anchor_provider.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart'
    show ComposerRoutingOverrideState;
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/composer_key_navigation_pills.dart';
import 'package:ferrislm_app/src/features/composer/presentation/composer_overlay_cards.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/session_mode_chip.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_state.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/semantics.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ScrollAnchorState value equality and no-op guards', () {
    test('ScrollAnchorState implements value equality and hashCode', () {
      const a = ScrollAnchorState(isScrolledUp: false, autoScrollEnabled: true);
      const b = ScrollAnchorState(isScrolledUp: false, autoScrollEnabled: true);
      const c = ScrollAnchorState(isScrolledUp: true, autoScrollEnabled: false);

      expect(a, equals(b));
      expect(a.hashCode, equals(b.hashCode));
      expect(a, isNot(equals(c)));
    });

    test(
        'disableAutoScroll disables autoScroll and resetToBottom no-ops when at bottom',
        () {
      final notifier = ScrollAnchorNotifier();
      int notifications = 0;
      notifier.addListener((_) => notifications++);

      final int initialCalls = notifications;

      notifier.resetToBottom();
      expect(notifications, equals(initialCalls));

      notifier.disableAutoScroll();
      expect(notifier.state.autoScrollEnabled, isFalse);
      expect(notifications, equals(initialCalls + 1));

      notifier.disableAutoScroll();
      expect(notifications, equals(initialCalls + 1));

      notifier.resetToBottom();
      expect(notifier.state.autoScrollEnabled, isTrue);
      expect(notifier.state.isScrolledUp, isFalse);
      expect(notifications, equals(initialCalls + 2));

      notifier.dispose();
    });
  });

  group('Apple Intelligence and OS system model UX', () {
    testWidgets('MessageModelBadge formats Apple Intelligence cleanly',
        (WidgetTester tester) async {
      for (final String id in const <String>[
        'os/apple-foundation-models',
        'os/apple-foundation-models-macos',
      ]) {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.light(),
            home: Scaffold(
              body: MessageModelBadge(
                binding: MessageModelBinding(
                  modelId: id,
                  backend: 'os_system',
                  reason: 'user_pinned',
                  resolvedAtMs: 1,
                ),
              ),
            ),
          ),
        );
        expect(find.text('Apple Intelligence'), findsOneWidget);
      }
    });

    test(
        'hasReadyInferenceModel recognizes configured OS system model without breaking first-run onboarding',
        () {
      const appleModel = ModelItem(
        id: 'os/apple-foundation-models',
        name: 'Apple Intelligence',
        description: 'Built-in Apple Foundation Model',
        sizeBytes: 0,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: false,
          supportsTools: true,
        ),
        status: ModelStatus.ready,
        runtimeFamily: ModelRuntimeFamilyKind.osSystem,
      );
      const modelState = ModelManagerState(models: <ModelItem>[appleModel]);
      const freshSettings = SettingsState(hasCompletedOnboarding: false);
      const onboardedSettings = SettingsState(hasCompletedOnboarding: true);
      const routingState = ComposerRoutingOverrideState();
      const enabledTierState = UnifiedTierCatalogueState(
        activeTierRoster: <ModelTierSlotOption, String?>{},
        cloudCatalogueModels: <String, String>{},
        subagentTierMatrix: <String, ModelTierSlotOption>{},
        osSystemModelsEnabled: <String, bool>{
          'os/apple-foundation-models': true,
        },
      );

      // Fresh install without pinned override preserves first-run onboarding.
      expect(
        hasReadyInferenceModel(
          modelState: modelState,
          settings: freshSettings,
          routingState: routingState,
          tierState: enabledTierState,
        ),
        isFalse,
      );

      // Explicitly pinning Apple Intelligence is immediately ready.
      expect(
        hasReadyInferenceModel(
          modelState: modelState,
          settings: freshSettings,
          routingState: routingState,
          selectedModelOverride: 'os/apple-foundation-models',
          tierState: enabledTierState,
        ),
        isTrue,
      );

      // After onboarding, enabled ready Apple Intelligence works in Auto mode.
      expect(
        hasReadyInferenceModel(
          modelState: modelState,
          settings: onboardedSettings,
          routingState: routingState,
          tierState: enabledTierState,
        ),
        isTrue,
      );

      // When toggled off, it is not considered ready in Auto mode.
      expect(
        hasReadyInferenceModel(
          modelState: modelState,
          settings: onboardedSettings,
          routingState: routingState,
          tierState: const UnifiedTierCatalogueState(
            activeTierRoster: <ModelTierSlotOption, String?>{},
            cloudCatalogueModels: <String, String>{},
            subagentTierMatrix: <String, ModelTierSlotOption>{},
            osSystemModelsEnabled: <String, bool>{
              'os/apple-foundation-models': false,
            },
          ),
        ),
        isFalse,
      );
    });
  });

  group('Visual layout & accessibility regressions', () {
    testWidgets(
      'DownloadProgressCard omits empty top title row when title is null',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: DownloadProgressCard(
                progress: DownloadProgress_Downloading(
                  doneBytes: BigInt.from(2400000000),
                  totalBytes: BigInt.from(6800000000),
                  bytesPerS: 45000000,
                  etaSecs: BigInt.from(97),
                ),
                onPause: () {},
                onCancel: () {},
              ),
            ),
          ),
        );

        final Size cardSize = tester.getSize(find.byType(DownloadProgressCard));
        expect(cardSize.height, lessThan(100.0));
        expect(find.byTooltip('Pause'), findsOneWidget);
        expect(find.byTooltip('Cancel'), findsOneWidget);
      },
    );

    testWidgets(
      'InferenceWaitingIndicator exposes liveRegion and survives stage transitions',
      (WidgetTester tester) async {
        final SemanticsHandle handle = tester.ensureSemantics();
        try {
          await tester.pumpWidget(
            MaterialApp(
              theme: AppTheme.light(),
              home: const Scaffold(
                body: InferenceWaitingIndicator(
                  livePhase: LiveRuntimePhaseSnapshot(
                    kind: LiveRuntimePhaseKind.prefillingKvCache,
                    badgeLabel: 'Reading prompt',
                    statusLine: 'Reading prompt…',
                    modelId: 'edge0-8b',
                    runtimeFamily: 'local_weights',
                  ),
                ),
              ),
            ),
          );

          final SemanticsNode node = tester.getSemantics(
            find.byType(InferenceWaitingIndicator),
          );
          expect(node.hasFlag(SemanticsFlag.isLiveRegion), isTrue);

          await tester.pumpWidget(
            MaterialApp(
              theme: AppTheme.light(),
              home: const Scaffold(
                body: InferenceWaitingIndicator(
                  activeToolName: 'shell_exec',
                  livePhase: LiveRuntimePhaseSnapshot(
                    kind: LiveRuntimePhaseKind.executingTool,
                    badgeLabel: 'Running tool',
                    statusLine: 'Running shell_exec…',
                    modelId: 'edge0-8b',
                    runtimeFamily: 'local_weights',
                  ),
                ),
              ),
            ),
          );
          expect(tester.takeException(), isNull);
        } finally {
          handle.dispose();
        }
      },
    );

    testWidgets(
      'ComposerErrorBanner, InlineShellPill, ContextBudgetBar, and ModelFitPillBadge pass light-mode contrast guidelines',
      (WidgetTester tester) async {
        final SemanticsHandle handle = tester.ensureSemantics();
        try {
          await tester.pumpWidget(
            MaterialApp(
              theme: AppTheme.light(),
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      ComposerErrorBanner(
                        errorMessage: 'Network timeout while fetching context.',
                        onClear: () {},
                      ),
                      ComposerInlineShellPill(onExitShellMode: () {}),
                      const ModelFitPillBadge(tier: ModelFitFaceTier.fit),
                      const ModelFitPillBadge(tier: ModelFitFaceTier.tight),
                      const ModelFitPillBadge(tier: ModelFitFaceTier.oom),
                      const ContextBudgetBar(
                        usedTokens: 7800,
                        budget: ContextBudgetKnown(maxTokens: 10000),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );

          final SemanticsNode bannerNode = tester.getSemantics(
            find.byType(ComposerErrorBanner),
          );
          expect(bannerNode.hasFlag(SemanticsFlag.isLiveRegion), isTrue);

          await expectLater(tester, meetsGuideline(textContrastGuideline));
          await expectLater(tester, meetsGuideline(labeledTapTargetGuideline));
        } finally {
          handle.dispose();
        }
      },
    );

    testWidgets(
      'YoloConfirmDialog passes light-mode contrast guidelines',
      (WidgetTester tester) async {
        final SemanticsHandle handle = tester.ensureSemantics();
        try {
          await tester.pumpWidget(
            MaterialApp(
              theme: AppTheme.light(),
              home: Scaffold(
                body: YoloConfirmDialog(onConfirmed: (_) {}),
              ),
            ),
          );
          await expectLater(tester, meetsGuideline(textContrastGuideline));
          await expectLater(tester, meetsGuideline(labeledTapTargetGuideline));
        } finally {
          handle.dispose();
        }
      },
    );

    testWidgets(
      'AppTheme.light primary passes WCAG AA contrast across light surfaces and FilledButton',
      (WidgetTester tester) async {
        final SemanticsHandle handle = tester.ensureSemantics();
        try {
          final ThemeData light = AppTheme.light();
          await tester.pumpWidget(
            MaterialApp(
              theme: light,
              home: Scaffold(
                body: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Container(
                      color: light.colorScheme.surface,
                      padding: const EdgeInsets.all(8.0),
                      child: Text(
                        'Primary on surface',
                        style: light.textTheme.labelMedium?.copyWith(
                          color: light.colorScheme.primary,
                        ),
                      ),
                    ),
                    Container(
                      color: light.colorScheme.surfaceContainerHigh,
                      padding: const EdgeInsets.all(8.0),
                      child: Text(
                        'Primary on container high',
                        style: light.textTheme.labelMedium?.copyWith(
                          color: light.colorScheme.primary,
                        ),
                      ),
                    ),
                    FilledButton(
                      onPressed: () {},
                      child: const Text('Continue'),
                    ),
                  ],
                ),
              ),
            ),
          );
          await expectLater(tester, meetsGuideline(textContrastGuideline));
          await expectLater(tester, meetsGuideline(labeledTapTargetGuideline));
        } finally {
          handle.dispose();
        }
      },
    );
  });
}
