import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_bottom_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_pill_bar.dart';

import '../../support/test_fonts.dart';

/// Narrowest phone width the app claims to support.
const Size _narrowViewport = Size(320.0, 720.0);

/// Text scale the queue surfaces must survive without starving their content.
/// 1.5x is well inside what Android and iOS accessibility settings allow.
const TextScaler _accessibilityTextScale = TextScaler.linear(1.5);

/// The sheet title is the primary element of its row; the trailing actions are
/// secondary. Anything below this share means the actions have taken over.
const double _minTitleShareOfRow = 0.40;

/// Two peer footer buttons must not differ by more than this, in dp.
const double _peerWidthTolerance = 1.0;

Future<ProviderContainer> _openQueueSheet(WidgetTester tester) async {
  final mockBackend = MockBackendService();
  final container = ProviderContainer(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(mockBackend),
      chatProvider.overrideWith(
        (ref) => ChatNotifier(mockBackend)
          ..state = const ChatState(isStreaming: true),
      ),
    ],
  );

  final notifier = container.read(turnQueueProvider.notifier);
  await notifier.loadQueue('conv_narrow');

  await tester.pumpWidget(
    UncontrolledProviderScope(
      container: container,
      child: MaterialApp(
        builder: (context, child) => MediaQuery(
          data: MediaQuery.of(context).copyWith(
            textScaler: _accessibilityTextScale,
          ),
          child: child ?? const SizedBox.shrink(),
        ),
        home: const Scaffold(
          body: Column(children: <Widget>[QueuePillBar()]),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();

  await notifier.enqueuePrompt('Run the conformance suite on the Vulkan path');
  await notifier.enqueuePrompt('Summarise the regressions');
  await tester.pumpAndSettle();

  await tester.tap(find.byIcon(Icons.expand_less));
  await tester.pumpAndSettle();

  expect(find.byType(QueueBottomSheet), findsOneWidget);
  return container;
}

/// Size of the button hosting [label].
///
/// `OutlinedButton.icon` and `FilledButton.tonalIcon` build private subclasses,
/// so `find.widgetWithText` against the base type finds nothing.
Size _buttonSizeFor(WidgetTester tester, String label) {
  final finder = find.ancestor(
    of: find.text(label),
    matching: find.byWidgetPredicate((w) => w is ButtonStyleButton),
  );
  expect(finder, findsWidgets, reason: 'no button hosts "$label"');
  return tester.getSize(finder.first);
}

void main() {
  setUpAll(loadRealTestFonts);

  group(
    'Queue sheet at ${_narrowViewport.width.toInt()} dp and '
    '${_accessibilityTextScale.scale(1.0)}x text',
    () {
      setUp(() {
        final view = TestWidgetsFlutterBinding.ensureInitialized()
            .platformDispatcher
            .views
            .first;
        view.devicePixelRatio = 1.0;
        view.physicalSize = _narrowViewport;
      });

      tearDown(() {
        final view = TestWidgetsFlutterBinding.ensureInitialized()
            .platformDispatcher
            .views
            .first;
        view.resetPhysicalSize();
        view.resetDevicePixelRatio();
      });

      testWidgets('the title keeps most of the header row', (tester) async {
        final container = await _openQueueSheet(tester);
        addTearDown(container.dispose);

        final titleFinder = find.text(
          '${StringConstants.queueSheetTitle} (2)',
        );
        expect(titleFinder, findsOneWidget);

        final paragraph = tester.renderObject<RenderParagraph>(titleFinder);
        expect(
          paragraph.didExceedMaxLines,
          isFalse,
          reason: 'the header title is ellipsised: it needs '
              '${paragraph.getMaxIntrinsicWidth(double.infinity).toStringAsFixed(1)}'
              ' dp on one line but has only '
              '${paragraph.size.width.toStringAsFixed(1)} dp',
        );

        final titleWidth = tester.getSize(titleFinder).width;
        final rowWidth = tester.getSize(find.byType(QueueBottomSheet)).width;
        final share = titleWidth / rowWidth;
        expect(
          share,
          greaterThanOrEqualTo(_minTitleShareOfRow),
          reason: 'the header title got only ${titleWidth.toStringAsFixed(1)} '
              'dp of ${rowWidth.toStringAsFixed(1)} dp '
              '(${(share * 100).toStringAsFixed(0)}%); the trailing actions '
              'are starving it',
        );
      });

      testWidgets('both footer actions get an equal share', (tester) async {
        final container = await _openQueueSheet(tester);
        addTearDown(container.dispose);

        final addStep = _buttonSizeFor(
          tester,
          StringConstants.addStepToQueue,
        );
        final pause = _buttonSizeFor(tester, StringConstants.pauseQueue);

        expect(
          (addStep.width - pause.width).abs(),
          lessThanOrEqualTo(_peerWidthTolerance),
          reason: 'the footer actions are peers but were laid out at '
              '${addStep.width.toStringAsFixed(1)} dp and '
              '${pause.width.toStringAsFixed(1)} dp, so one is being squeezed',
        );
      });
    },
  );
}
