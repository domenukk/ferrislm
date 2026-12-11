import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/notifications/top_system_health_banner.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_decision_queue.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/composer_action_deck.dart';

void main() {
  // Peak RSS budget: < 120 MB (pure widget + state anti-stacking test).
  group(
      'L107.D.1 NotificationCoordinator, TopSystemHealthBanner, & ModalGate Anti-Stacking Tests',
      () {
    setUp(ModalGate.resetForTesting);

    testWidgets(
      '(1) firing 20 rapid errors/warnings/toasts + 3 subagent approvals + 2 config recovery alerts simultaneously renders at most 1 TopSystemHealthBanner (36 px), 1 ToastPill ((×20)), 1 ComposerActionDeck (1 of 3), and 0 Dialog popups',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final coordinator =
            container.read(notificationCoordinatorProvider.notifier);

        // Fire 20 rapid toast notices with the same dedupKey within 3,000 ms
        const int baseTs = 1700000000000;
        for (var i = 0; i < 20; i++) {
          coordinator.notify(
            title: 'MCP server github reconnecting',
            detail: 'attempt ${i + 1}',
            severity: NoticeSeverity.warning,
            placement: NoticePlacement.toastPill,
            dedupKey: 'mcp.reconnect.github',
            timestampMs: baseTs + i * 50,
          );
        }

        // Fire 2 system-wide config recovery / storage alerts simultaneously
        coordinator.notify(
          title: 'Recovered agent.toml from .bak backup',
          severity: NoticeSeverity.warning,
          placement: NoticePlacement.systemBanner,
          dedupKey: 'system.config.bak_salvage',
          systemPriority: SystemNoticePriority.storageOrConfigDegraded,
          timestampMs: baseTs + 100,
        );
        coordinator.notify(
          title: 'VRAM budget pressure: KV cache quantized to Q4_0',
          severity: NoticeSeverity.warning,
          placement: NoticePlacement.systemBanner,
          dedupKey: 'system.hw.vram_pressure',
          systemPriority: SystemNoticePriority.hardwareFallback,
          timestampMs: baseTs + 120,
        );

        // Enqueue 3 concurrent subagent approvals
        var chatState = const ChatState(conversationId: 'conv_anti_stacking');
        for (var i = 1; i <= 3; i++) {
          chatState = chatState.enqueueApproval(
            ToolApprovalRequest(
              id: 'sub_apr_$i',
              toolName: 'shell_exec',
              formattedArgs: '{"cmd": "subagent_worker_$i"}',
              provenanceTurnId: 'turn_sub_$i',
            ),
          );
        }

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    const TopSystemHealthBanner(),
                    const Expanded(child: SizedBox()),
                    const FloatingToastPill(),
                    ComposerActionDeck(
                      decisions: chatState.decisionQueue,
                      onApprovalDecision: (_, __) {},
                      onApproveAllSimilar: (_) {},
                      onQuestionAnswered: (_) {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify at most 1 TopSystemHealthBanner (strictly 36 px tall)
        expect(find.byType(TopSystemHealthBanner), findsOneWidget);
        final bannerSize = tester.getSize(
          find.byKey(const Key('top_system_health_banner')),
        );
        expect(bannerSize.height, equals(kTopSystemHealthBannerHeight));
        expect(
          find.text('Recovered agent.toml from .bak backup'),
          findsOneWidget,
        );
        expect(find.text('+1 more'), findsOneWidget);

        // Verify at most 1 ToastPill with (×20) deduplication badge
        expect(find.byType(ToastPill), findsOneWidget);
        expect(
          find.text('MCP server github reconnecting (×20)'),
          findsOneWidget,
        );

        // Verify at most 1 ComposerActionDeck showing 1 of 3 Pending Decisions
        expect(find.byType(ComposerActionDeck), findsOneWidget);
        expect(
          find.text('1 of 3 Pending Decisions'),
          findsOneWidget,
        );

        // Verify 0 Dialog popups
        expect(find.byType(Dialog), findsNothing);

        // Selecting a secondary notice from [+1 more ▾] dismisses it via NotificationCoordinator
        await tester.tap(
          find.byKey(const Key('top_system_health_banner_more_button')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.text('VRAM budget pressure: KV cache quantized to Q4_0').last,
        );
        await tester.pumpAndSettle();
        expect(find.text('+1 more'), findsNothing);

        // Verify activeToast auto-dismisses after kDefaultToastAutoDismissMs
        await tester.pump(
          const Duration(milliseconds: kDefaultToastAutoDismissMs + 100),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(notificationCoordinatorProvider).activeToast,
          isNull,
        );
      },
    );

    testWidgets(
      '(3) notifyFromSnackBar populates state.activeToast, auto-dismisses after timeout, and renders without overflow on 390px phone viewport',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        late BuildContext capturedContext;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) {
                    capturedContext = context;
                    return const FloatingToastPill();
                  },
                ),
              ),
            ),
          ),
        );

        NotificationCoordinator.notifyFromSnackBar(
          capturedContext,
          const SnackBar(
            content: Text('Copied table to clipboard'),
            duration: Duration(milliseconds: 1400),
          ),
        );
        await tester.pump();

        expect(
          container.read(notificationCoordinatorProvider).activeToast?.title,
          equals('Copied table to clipboard'),
        );
        expect(tester.takeException(), isNull);

        await tester.pump(
          const Duration(milliseconds: kDefaultToastAutoDismissMs + 100),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(notificationCoordinatorProvider).activeToast,
          isNull,
        );
      },
    );

    test(
      '(2) app/lib/src/ contains 0 direct showSnackBar( calls outside notification_coordinator.dart',
      () {
        final libDir = Directory('lib/src');
        expect(libDir.existsSync(), isTrue);
        final offendingFiles = <String>[];
        for (final entity in libDir.listSync(recursive: true)) {
          if (entity is! File || !entity.path.endsWith('.dart')) continue;
          if (entity.path.endsWith('notification_coordinator.dart')) continue;
          final content = entity.readAsStringSync();
          if (content.contains('showSnackBar(')) {
            offendingFiles.add(entity.path);
          }
        }
        expect(
          offendingFiles,
          isEmpty,
          reason:
              'All showSnackBar( calls must route through NotificationCoordinator; offending files: $offendingFiles',
        );
      },
    );

    testWidgets(
      '(4) TopSystemHealthBanner error surface uses warm rust-red AppTheme palette and distinct alertCircle / closeX SVG glyphs',
      (WidgetTester tester) async {
        final ThemeData darkTheme = AppTheme.dark();
        final ThemeData lightsOutTheme = AppTheme.lightsOut();
        final ThemeData lightTheme = AppTheme.light();

        expect(
          darkTheme.colorScheme.errorContainer,
          equals(ThemeConstants.darkErrorContainerColor),
        );
        expect(
          lightsOutTheme.colorScheme.errorContainer,
          equals(ThemeConstants.darkErrorContainerColor),
        );
        expect(
          lightTheme.colorScheme.errorContainer,
          equals(ThemeConstants.lightErrorContainerColor),
        );
        // Verify warm rust-red undertone (red > green > blue, never cold magenta-crimson).
        final Color darkErrBg = darkTheme.colorScheme.errorContainer;
        expect((darkErrBg.r * 255).round(),
            greaterThan((darkErrBg.g * 255).round()));
        expect((darkErrBg.g * 255).round(),
            greaterThan((darkErrBg.b * 255).round()));

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: darkTheme,
              home: const Scaffold(
                body: TopSystemHealthBanner(
                  fallbackErrorMessage:
                      'Connection to remote server timed out.',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Material bannerMaterial = tester.widget<Material>(
          find
              .descendant(
                of: find.byKey(const Key('top_system_health_banner')),
                matching: find.byType(Material),
              )
              .first,
        );
        expect(
          bannerMaterial.color,
          equals(ThemeConstants.darkErrorContainerColor),
        );

        final List<OnboardingSvgIcon> icons = tester
            .widgetList<OnboardingSvgIcon>(
              find.descendant(
                of: find.byKey(const Key('top_system_health_banner')),
                matching: find.byType(OnboardingSvgIcon),
              ),
            )
            .toList();
        expect(icons.length, equals(2));
        expect(icons.first.glyph, equals(OnboardingSvgGlyph.alertCircle));
        expect(icons.last.glyph, equals(OnboardingSvgGlyph.closeX));
      },
    );
  });
}
