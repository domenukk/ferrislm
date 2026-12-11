import 'dart:ui' show PointerDeviceKind;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swipe_to_reply_wrapper.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_selection_toolbar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';

final DateTime _fixedTimestamp = DateTime.utc(2026, 9, 29, 10, 0);

ChatMessage _userMessage({
  String id = 'msg_user_1',
  String content = 'Explain zero-allocation decode scratch buffers in detail.',
}) =>
    ChatMessage(
      id: id,
      role: MessageRole.user,
      content: content,
      createdAt: _fixedTimestamp,
    );

ChatMessage _assistantMessage({
  String id = 'msg_assistant_1',
  String content = '''
Pre-allocated decode scratch buffers eliminate per-token heap allocations.

```rust
pub fn forward_decode_step_with_long_horizontal_signature(scratch: &mut DecodeScratchBuffer, token_id: u32, position: usize, experts_per_tok: usize) -> Result<(), KernelError> { Ok(()) }
```

This keeps latency deterministic.''',
}) =>
    ChatMessage(
      id: id,
      role: MessageRole.assistant,
      content: content,
      createdAt: _fixedTimestamp,
    );

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('SwipeToReplyWrapper & MessageBubble touch swipe-to-reply', () {
    testWidgets(
      'touch swipe right past 56dp threshold triggers lightImpact haptic, clamps at 72dp, springs back to 0, and inserts trajectory quote',
      (WidgetTester tester) async {
        final List<String> hapticCalls = <String>[];
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          (MethodCall call) async {
            if (call.method == 'HapticFeedback.vibrate') {
              hapticCalls.add(call.arguments as String? ?? '');
            }
            return null;
          },
        );
        addTearDown(
          () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            SystemChannels.platform,
            null,
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        String? quotedTextFromCallback;
        final ChatMessage targetMsg = _userMessage();

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageListView(
                  messages: <ChatMessage>[targetMsg, _assistantMessage()],
                  scrollController: scrollController,
                  onQuoteReply: (String text) {
                    quotedTextFromCallback = text;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_user_1'),
        );
        expect(wrapperFinder, findsOneWidget);
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);
        expect(wrapperState.dragOffset, 0.0);

        final Offset center = tester.getCenter(wrapperFinder);
        final TestGesture gesture = await tester.startGesture(
          center,
          kind: PointerDeviceKind.touch,
        );
        await tester.pump();

        // Move past the 2dp direction lock slop and up to 40dp (< 56dp threshold).
        await gesture.moveBy(const Offset(40.0, 0.0));
        await tester.pump();
        expect(wrapperState.dragOffset, greaterThan(0.0));
        expect(
          wrapperState.dragOffset,
          lessThan(SwipeToReplyWrapper.replyTriggerThresholdDp),
        );
        expect(hapticCalls, isEmpty);

        // Move past 56dp threshold and beyond 72dp max clamp (e.g., +100dp total).
        await gesture.moveBy(const Offset(60.0, 0.0));
        await tester.pump();
        expect(
          wrapperState.dragOffset,
          equals(SwipeToReplyWrapper.maxSwipeTranslationDp),
          reason: 'Bubble translation must clamp to <= 72.0 dp',
        );
        expect(
          hapticCalls,
          contains('HapticFeedbackType.lightImpact'),
          reason: 'Crossing 56.0 dp threshold must trigger lightImpact haptic',
        );

        // Release touch gesture: should dispatch quote reply and animate back to 0.0.
        await gesture.up();
        await tester.pump();

        expect(
          quotedTextFromCallback,
          equals(targetMsg.content),
          reason: 'Releasing past threshold must invoke onQuoteReply',
        );
        final composerState = container.read(composerProvider);
        expect(
          composerState.quoteLinks,
          hasLength(1),
          reason:
              'Releasing past threshold must call composerProvider.notifier.insertTrajectoryQuote',
        );
        expect(composerState.quoteLinks.first.messageId, targetMsg.id);
        expect(composerState.quoteLinks.first.fullText, targetMsg.content);

        // Verify spring return animation back to 0.0.
        await tester.pump(const Duration(milliseconds: 60));
        expect(
          wrapperState.dragOffset,
          lessThan(SwipeToReplyWrapper.maxSwipeTranslationDp),
        );
        await tester.pumpAndSettle();
        expect(wrapperState.dragOffset, 0.0);
      },
    );

    testWidgets(
      'short touch swipe (< 56dp) or leftward swipe does not trigger quote reply',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageListView(
                  messages: <ChatMessage>[_userMessage()],
                  scrollController: scrollController,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_user_1'),
        );
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);

        // Leftward swipe must not translate right or trigger reply.
        final Offset center = tester.getCenter(wrapperFinder);
        final TestGesture leftGesture = await tester.startGesture(
          center,
          kind: PointerDeviceKind.touch,
        );
        await leftGesture.moveBy(const Offset(-80.0, 0.0));
        await tester.pump();
        expect(wrapperState.dragOffset, 0.0);
        await leftGesture.up();
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).quoteLinks, isEmpty);

        // Short rightward swipe (< 56dp) translates then springs back without triggering reply.
        final TestGesture shortGesture = await tester.startGesture(
          center,
          kind: PointerDeviceKind.touch,
        );
        await shortGesture.moveBy(const Offset(32.0, 0.0));
        await tester.pump();
        expect(wrapperState.dragOffset, greaterThan(0.0));
        expect(
          wrapperState.dragOffset,
          lessThan(SwipeToReplyWrapper.replyTriggerThresholdDp),
        );
        await shortGesture.up();
        await tester.pumpAndSettle();
        expect(wrapperState.dragOffset, 0.0);
        expect(container.read(composerProvider).quoteLinks, isEmpty);
      },
    );

    testWidgets(
      'desktop mouse drag (PointerDeviceKind.mouse) never translates the bubble or triggers quote reply',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageListView(
                  messages: <ChatMessage>[_userMessage(), _assistantMessage()],
                  scrollController: scrollController,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_user_1'),
        );
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);

        final Offset start = tester.getCenter(wrapperFinder);
        final TestGesture mouseGesture = await tester.startGesture(
          start,
          kind: PointerDeviceKind.mouse,
        );
        await tester.pump();
        await mouseGesture.moveBy(const Offset(90.0, 0.0));
        await tester.pump();

        expect(
          wrapperState.dragOffset,
          equals(0.0),
          reason:
              'Desktop mouse drag must be strictly ignored by SwipeToReplyWrapper',
        );

        await mouseGesture.up();
        await tester.pumpAndSettle();

        expect(wrapperState.dragOffset, equals(0.0));
        expect(container.read(composerProvider).quoteLinks, isEmpty);
      },
    );

    testWidgets(
      'defers horizontal touch drags originating on inner scrollable code blocks so bubble does not translate',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 360,
                  height: 640,
                  child: MessageListView(
                    messages: <ChatMessage>[_assistantMessage()],
                    scrollController: scrollController,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_assistant_1'),
        );
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);
        final Finder codeBlockFinder = find.byType(CodeBlockView);
        expect(codeBlockFinder, findsOneWidget);

        // Start a horizontal touch drag directly inside the horizontally scrollable CodeBlockView.
        final Offset codeCenter = tester.getCenter(codeBlockFinder);
        final TestGesture touchOnCode = await tester.startGesture(
          codeCenter,
          kind: PointerDeviceKind.touch,
        );
        await tester.pump();
        await touchOnCode.moveBy(const Offset(85.0, 0.0));
        await tester.pump();

        expect(
          wrapperState.dragOffset,
          equals(0.0),
          reason:
              'Horizontal touch drag originating on an inner scrollable code block must defer to child without translating the bubble',
        );

        await touchOnCode.up();
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).quoteLinks, isEmpty);
      },
    );

    testWidgets(
      'Gate R: triggering touch swipe or dragging selection handles during active text selection keeps selection handles and TrajectorySelectionToolbar active and bubble translation at zero',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageListView(
                  messages: <ChatMessage>[_userMessage(), _assistantMessage()],
                  scrollController: scrollController,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder userBubbleFinder = find.byType(MessageBubble).first;
        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_user_1'),
        );
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);
        final SelectableRegionState regionState =
            tester.state<SelectableRegionState>(find.byType(SelectableRegion));

        // 1. Long-press on the message text to activate native text selection,
        //    selection handles, and TrajectorySelectionToolbar.
        final Finder textFinder = find.descendant(
          of: userBubbleFinder,
          matching: find.byType(RichText),
        );
        expect(textFinder, findsWidgets);
        final Offset wordOffset =
            tester.getTopLeft(textFinder.first) + const Offset(24.0, 10.0);
        await tester.longPressAt(wordOffset, kind: PointerDeviceKind.touch);
        await tester.pumpAndSettle();

        final Finder handleFinder = find.descendant(
          of: find.byType(Overlay),
          matching: find.byWidgetPredicate(
            (Widget w) => w.runtimeType.toString() == '_SelectionHandleOverlay',
          ),
        );

        expect(
          regionState.isToolbarVisible,
          isTrue,
          reason: 'Long-pressing text must show the selection toolbar',
        );
        expect(
          find.byType(TrajectorySelectionToolbar),
          findsOneWidget,
          reason: 'TrajectorySelectionToolbar must be visible during selection',
        );
        expect(
          handleFinder,
          findsNWidgets(2),
          reason: 'Selection handles must be active during text selection',
        );

        // 2. Gate R: Trigger a horizontal touch swipe across the message bubble
        //    while text selection is active.
        final Offset bubbleCenter = tester.getCenter(wrapperFinder);
        final TestGesture swipeDuringSelection = await tester.startGesture(
          bubbleCenter,
          kind: PointerDeviceKind.touch,
        );
        await tester.pump();
        await swipeDuringSelection.moveBy(const Offset(90.0, 0.0));
        await tester.pump();

        // Assert bubble translation is strictly zero while selection is active.
        expect(
          wrapperState.dragOffset,
          equals(0.0),
          reason:
              'Gate R: Bubble translation must remain strictly zero when swiping during active text selection',
        );
        expect(
          handleFinder,
          findsNWidgets(2),
          reason:
              'Gate R: Selection handles must remain active during horizontal swipe',
        );
        expect(
          find.byType(TrajectorySelectionToolbar),
          findsOneWidget,
          reason:
              'Gate R: TrajectorySelectionToolbar must not be dismissed by horizontal swipe',
        );

        await swipeDuringSelection.up();
        await tester.pumpAndSettle();

        expect(wrapperState.dragOffset, equals(0.0));
        expect(
          container.read(composerProvider).quoteLinks,
          isEmpty,
          reason:
              'Swiping during active text selection must not trigger swipe-to-reply quote insertion',
        );

        // 3. Drag the active selection handle horizontally to expand selection:
        //    verify bubble translation stays 0.0 and TrajectorySelectionToolbar remains visible.
        final Offset handleCenter = tester.getCenter(handleFinder.last);
        final TestGesture handleDrag = await tester.startGesture(
          handleCenter,
          kind: PointerDeviceKind.touch,
        );
        await tester.pump();
        await handleDrag.moveBy(const Offset(65.0, 0.0));
        await tester.pump();

        expect(
          wrapperState.dragOffset,
          equals(0.0),
          reason:
              'Dragging a selection handle must never translate the message bubble',
        );

        await handleDrag.up();
        await tester.pumpAndSettle();

        expect(wrapperState.dragOffset, equals(0.0));
        expect(
          handleFinder,
          findsNWidgets(2),
          reason:
              'Selection handles must remain active after dragging a handle',
        );
        expect(
          find.byType(TrajectorySelectionToolbar),
          findsOneWidget,
          reason:
              'TrajectorySelectionToolbar must remain visible after dragging a handle',
        );
      },
    );

    testWidgets(
      'touches starting within 24dp system edge gesture exclusion zone yield to OS back navigation',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final ScrollController scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        bool replyTriggered = false;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageListView(
                  messages: <ChatMessage>[_userMessage(), _assistantMessage()],
                  scrollController: scrollController,
                  onQuoteReply: (_) {
                    replyTriggered = true;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder wrapperFinder = find.byKey(
          const Key('swipe_to_reply_msg_assistant_1'),
        );
        expect(wrapperFinder, findsOneWidget);
        final SwipeToReplyWrapperState wrapperState =
            tester.state<SwipeToReplyWrapperState>(wrapperFinder);
        final Rect wrapperRect = tester.getRect(wrapperFinder);

        // Start a touch drag at x = 8.0 dp (inside the 24.0 dp system left-edge exclusion zone).
        final TestGesture edgeGesture = await tester.startGesture(
          Offset(8.0, wrapperRect.center.dy),
          kind: PointerDeviceKind.touch,
        );
        await tester.pump();
        await edgeGesture.moveBy(const Offset(90.0, 0.0));
        await tester.pump();
        expect(
          wrapperState.dragOffset,
          equals(0.0),
          reason:
              'Touch starting inside the 24dp left-edge exclusion zone must not be claimed by SwipeToReplyWrapper',
        );
        await edgeGesture.up();
        await tester.pumpAndSettle();
        expect(replyTriggered, isFalse);
      },
    );
  });
}
