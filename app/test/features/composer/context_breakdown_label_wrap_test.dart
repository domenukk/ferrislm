import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';

import '../../support/test_fonts.dart';

/// Narrowest phone width the app claims to support.
const Size _narrowViewport = Size(320.0, 720.0);

/// Text scale the sheet must survive without hiding what a row means.
const TextScaler _accessibilityTextScale = TextScaler.linear(1.5);

/// Fixture large enough that every breakdown row renders a non-zero share.
const ContextBudgetKnown _budget = ContextBudgetKnown(
  maxTokens: 32768,
  baseline: BaselineContextBreakdown(
    systemPromptTokens: 2140,
    toolsTokens: 3480,
    skillsTokens: 1290,
    memoriesAndWorkspaceTokens: 1840,
    attachmentsTokens: 620,
    perToolEntries: <ContextItemUsageEntry>[],
    perSkillEntries: <ContextItemUsageEntry>[],
  ),
);

const int _dynamicUsedTokens = 15450;

/// The widest label in [ContextZoneCategory]; the row that breaks first.
final String _widestLabel = ContextZoneCategory.values
    .map((c) => c.label)
    .reduce((a, b) => b.length > a.length ? b : a);

Future<void> _pumpInspector(WidgetTester tester) async {
  await tester.pumpWidget(
    ProviderScope(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
      child: MaterialApp(
        builder: (context, child) => MediaQuery(
          data: MediaQuery.of(context).copyWith(
            textScaler: _accessibilityTextScale,
          ),
          child: child ?? const SizedBox.shrink(),
        ),
        home: const Scaffold(
          body: SingleChildScrollView(
            padding: EdgeInsets.all(16),
            child: ContextInspectorSheet(
              dynamicUsedTokens: _dynamicUsedTokens,
              budget: _budget,
            ),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  setUpAll(loadRealTestFonts);

  group(
    'Context breakdown rows at ${_narrowViewport.width.toInt()} dp and '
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

      testWidgets('the widest zone label wraps instead of truncating', (
        tester,
      ) async {
        await _pumpInspector(tester);

        final finder = find.text(_widestLabel);
        expect(
          finder,
          findsOneWidget,
          reason: 'expected the "$_widestLabel" breakdown row to render',
        );

        final paragraph = tester.renderObject<RenderParagraph>(finder);
        // A one-line cap here produced "System Prompt & …" / "Conversation &
        // …", which does not say what the row is. Wrapping costs a line and
        // keeps the meaning.
        expect(
          paragraph.didExceedMaxLines,
          isFalse,
          reason: '"$_widestLabel" is ellipsised: it needs '
              '${paragraph.getMaxIntrinsicWidth(double.infinity).toStringAsFixed(1)}'
              ' dp on one line but has only '
              '${paragraph.size.width.toStringAsFixed(1)} dp',
        );
      });

      testWidgets('row values omit the redundant token unit', (tester) async {
        await _pumpInspector(tester);

        // The card header already denominates everything in tokens, so
        // repeating "tok" on every row only steals width from the label.
        expect(
          find.textContaining(RegExp(r'^\d+ tok \(\d')),
          findsNothing,
          reason: 'breakdown rows must not repeat the "tok" unit',
        );
        expect(
            find.textContaining(RegExp(r'^\d+ \(\d+\.\d%\)$')), findsWidgets);
      });
    },
  );
}
