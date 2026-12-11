import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';

void main() {
  group('Ferris Mascot Physics, Inference Waiting & Active Turn Animations E2E',
      () {
    testWidgets(
      'E2E: Complete inference turn transitions through Idle -> Typing -> Waiting Indicator (MoE Routing) -> Reasoning -> Streaming -> Response Arrived',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        // Use a controlled TTFT delay (350ms) and inter-token delay (20ms) so all animation stages are observable
        final backend = MockBackendService(
          firstTokenDelay: const Duration(milliseconds: 350),
          interTokenDelay: const Duration(milliseconds: 20),
          toolExecutionDelay: Duration.zero,
        );

        late WidgetRef capturedRef;

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: Consumer(
              builder: (context, ref, _) {
                capturedRef = ref;
                return const FlmApp();
              },
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Verify initial Idle mood on EmptyChatView
        expect(find.byType(EmptyChatView), findsOneWidget);
        expect(find.byType(AnimatedFerrisMascot), findsWidgets);
        expect(
          capturedRef.read(ferrisMoodProvider).mood,
          equals(FerrisMood.idle),
        );

        // 2. Typing a question mark triggers celebratory typing reaction
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.enterText(textField, 'How does sparse MoE routing work?');
        await tester.pump();
        expect(
          capturedRef.read(ferrisMoodProvider).mood,
          equals(FerrisMood.typing),
        );

        // 3. Submit prompt -> enters TTFT waiting stage
        await tester.tap(find.byTooltip(StringConstants.send));
        await tester.pump(const Duration(milliseconds: 50));

        // Verify InferenceWaitingIndicator is visible during TTFT prefill/routing
        expect(find.byType(InferenceWaitingIndicator), findsOneWidget);
        final waitingStatusFinder = find.descendant(
          of: find.byType(InferenceWaitingIndicator),
          matching: find.byKey(const Key('inference_waiting_status_text')),
        );
        expect(waitingStatusFinder, findsOneWidget);
        expect(
          tester.widget<Text>(waitingStatusFinder).data,
          contains('Reading prompt'),
        );
        // The 1440 px desktop chat pane is narrower than the full-pill
        // threshold, so the app bar shows the compact dot with its label as
        // a tooltip.
        expect(
          find.byTooltip(StringConstants.inferenceStageGenerating),
          findsOneWidget,
        );

        // Assistant message bubble renders live AnimatedFerrisMascot avatar with active glow
        final assistantBubble = find.byType(MessageBubble).last;
        final avatarMascot = find.descendant(
          of: assistantBubble,
          matching: find.byType(AnimatedFerrisMascot),
        );
        expect(avatarMascot, findsOneWidget);
        expect(
          tester.widget<AnimatedFerrisMascot>(avatarMascot).showGlow,
          isTrue,
        );

        // 4. Pump past TTFT delay (350ms) into <think> reasoning stream
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pump(const Duration(milliseconds: 40));

        // AppBar pill shows Thinking stage and ReasoningCard appears with live preview
        expect(find.byType(ReasoningCard), findsOneWidget);

        // 5. Drain full response stream to completion
        for (var i = 0; i < 80; i++) {
          await tester.pump(const Duration(milliseconds: 25));
        }
        await tester.pumpAndSettle();

        // Waiting indicator and AppBar status pill are dismissed upon turn completion
        expect(find.byType(InferenceWaitingIndicator), findsNothing);
        expect(
          find.byTooltip(StringConstants.inferenceStageThinking),
          findsNothing,
        );
        expect(
          find.byTooltip(StringConstants.inferenceStageGenerating),
          findsNothing,
        );

        // Assistant message bubble completed with ReasoningCard and final text
        expect(find.byType(MessageBubble), findsNWidgets(2));
        expect(find.byType(ReasoningCard), findsOneWidget);

        // Reveal completed assistant header metadata by tapping the assistant bubble
        await tester.tap(assistantBubble);
        await tester.pumpAndSettle();
        expect(
          tester.widget<AnimatedFerrisMascot>(avatarMascot).showGlow,
          isFalse,
        );
      },
    );

    testWidgets(
      'E2E: Composer vertical text centering and single-line placeholder on Desktop (1440px) and Mobile (390px)',
      (tester) async {
        // 1. Test Mobile Viewport (390x844)
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        final mobileTextField = tester.widget<TextField>(
          find.descendant(
            of: find.byType(ChatComposer),
            matching: find.byType(TextField),
          ),
        );
        expect(
          mobileTextField.textAlignVertical,
          equals(TextAlignVertical.center),
        );
        expect(mobileTextField.decoration?.hintMaxLines, equals(1));
        expect(
          mobileTextField.decoration?.hintText,
          equals(StringConstants.composerPlaceholderMobile),
        );

        // Verify single-line composer height on mobile matches minTouchTargetSize (48dp) without 2-line wrap
        final mobileComposerBox = tester.renderObject<RenderBox>(
          find.descendant(
            of: find.byType(ChatComposer),
            matching: find.byType(TextField),
          ),
        );
        expect(
          mobileComposerBox.size.height,
          lessThanOrEqualTo(LayoutConstants.minTouchTargetSize),
        );

        // 2. Switch to Desktop Viewport (1440x900)
        tester.view.physicalSize = const Size(1440, 900);
        await tester.pumpAndSettle();

        final desktopTextField = tester.widget<TextField>(
          find.descendant(
            of: find.byType(ChatComposer),
            matching: find.byType(TextField),
          ),
        );
        expect(
          desktopTextField.textAlignVertical,
          equals(TextAlignVertical.center),
        );
        expect(desktopTextField.decoration?.hintMaxLines, equals(1));
        expect(
          desktopTextField.decoration?.hintText,
          equals(StringConstants.composerPlaceholder),
        );
      },
    );
  });
}
