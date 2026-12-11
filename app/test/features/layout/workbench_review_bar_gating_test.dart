import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';

import '../../support/seeded_chat.dart';

/// The Diffs tab used to render the verdict bar unconditionally, so a user
/// looking at "No recent changes" was still offered Approve / Request changes
/// / Comment plus a summary field — a submit that could only produce an empty
/// review. The bar is now gated on there being something to review (D31).
void main() {
  const Size kViewport = Size(900.0, 900.0);
  const Key kReviewBarKey = Key('desktop_inspector_review_submission_bar');
  const String kJargonWord = 'Structured';

  Future<void> pumpDiffsTab(WidgetTester tester, ChatState chat) async {
    tester.view.physicalSize = kViewport;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
        chatProvider.overrideWith((Ref ref) => SeededChatNotifier(chat)),
      ],
    );
    addTearDown(container.dispose);
    container
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.diffReview);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          home: Scaffold(body: DesktopInspector(width: kViewport.width)),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
  }

  group('Diffs tab review bar gating', () {
    testWidgets('stays away when the conversation produced no diff',
        (WidgetTester tester) async {
      await pumpDiffsTab(tester, const ChatState());

      expect(find.byKey(kReviewBarKey), findsNothing);
    });

    testWidgets('appears once a tool has written a file',
        (WidgetTester tester) async {
      await pumpDiffsTab(tester, chatStateWithOneFileDiff());

      expect(find.byKey(kReviewBarKey), findsOneWidget);
    });

    testWidgets('submits a review, not "structured feedback"',
        (WidgetTester tester) async {
      await pumpDiffsTab(tester, chatStateWithOneFileDiff());

      expect(find.text(StringConstants.submitReview), findsOneWidget);
      expect(
        find.textContaining(kJargonWord),
        findsNothing,
        reason: 'the button names the outcome, not the payload shape',
      );
    });
  });
}
