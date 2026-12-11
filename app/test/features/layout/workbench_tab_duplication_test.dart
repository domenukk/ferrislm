import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';

import '../../support/test_fonts.dart';

/// Guards the "one thing said once, one control per setting" rules the
/// workbench tabs broke in cycle 24:
///
/// * D28 — the Studio tab stacked three titles (the tab, a header band, and
///   [StudioScreen]'s own header) and hid its only unique action behind a bare
///   icon.
/// * D29 — the Studio empty state was titled after the surface rather than
///   after the thing that is missing.
/// * D30 — the Telemetry tab offered two controls for one setting: the
///   Developer Nerd Stats switch and an Enable Telemetry button underneath it.
void main() {
  const Size kViewport = Size(900.0, 900.0);
  const String kStudioBandTitleRemoved = 'Studio Scratchpad & Artifacts';
  const String kStudioEmptyTitleRemoved = 'Studio Workbench';
  const Key kOpenFullScreenKey =
      Key('desktop_inspector_open_fullscreen_studio_button');
  const Key kEnableTelemetryCtaKey = Key('nerd_stats_enable_cta_button');

  /// Terms the previous copy used that only an engine author would decode.
  const List<String> kTelemetryJargon = <String>[
    'TTFT',
    'KV cache',
    'heatmap',
    'JSON trace',
    'prefill',
  ];

  /// A card that has to be read before a switch is flipped earns one sentence.
  const int kMaxDisabledCardWords = 25;

  /// The second name the same setting used to carry.
  const String kRetiredSettingName = 'Nerd Stats';

  setUpAll(loadRealTestFonts);

  Future<void> pumpTab(WidgetTester tester, DesktopWorkbenchTab tab) async {
    tester.view.physicalSize = kViewport;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
    );
    addTearDown(container.dispose);
    container.read(desktopLayoutProvider.notifier).selectTab(tab);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: Scaffold(body: DesktopInspector(width: kViewport.width)),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
  }

  group('Studio tab says each thing once', () {
    testWidgets('the header carries the action, not a third title',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.studio);

      expect(find.text(kStudioBandTitleRemoved), findsNothing);
      expect(find.text(StringConstants.studioHubTitle), findsOneWidget);
      expect(find.byKey(kOpenFullScreenKey), findsOneWidget);
      expect(find.text(StringConstants.openFullScreen), findsOneWidget);
    });

    testWidgets('the action sits in the header, not in a band above it',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.studio);

      expect(
        find.descendant(
          of: find.byType(AppBar),
          matching: find.byKey(kOpenFullScreenKey),
        ),
        findsOneWidget,
        reason: 'StudioScreen already draws a header with room for it',
      );
    });

    testWidgets('the empty state names what is missing, not the surface',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.studio);

      expect(find.text(kStudioEmptyTitleRemoved), findsNothing);
      expect(find.text(StringConstants.studioEmptyTitle), findsOneWidget);
    });
  });

  group('Telemetry tab offers one control per setting', () {
    testWidgets('the switch is the only way to turn telemetry on',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.telemetry);

      expect(find.byKey(kEnableTelemetryCtaKey), findsNothing);
      expect(find.byType(Switch), findsOneWidget);
      expect(find.text(kNerdStatsDisabledCardTitle), findsOneWidget);
    });

    testWidgets('the card explains itself without engine jargon',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.telemetry);

      expect(find.text(kNerdStatsDisabledCardBody), findsOneWidget);
      for (final String jargon in kTelemetryJargon) {
        expect(
          find.textContaining(jargon),
          findsNothing,
          reason: '"$jargon" means nothing to someone who has not read the '
              'engine design docs',
        );
      }
    });

    test('the card copy stays short enough to read', () {
      expect(
        kNerdStatsDisabledCardBody.split(RegExp(r'\s+')).length,
        lessThanOrEqualTo(kMaxDisabledCardWords),
      );
    });

    test('the off-card reports on the setting by its own name', () {
      expect(kNerdStatsDisabledCardTitle, contains(kNerdStatsToggleTitle));
    });

    testWidgets('the switch and the card agree on what the setting is called',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.telemetry);

      expect(
        find.descendant(
          of: find.byType(NerdStatsPanel),
          matching: find.text(kNerdStatsToggleTitle),
        ),
        findsOneWidget,
      );
      expect(
        find.textContaining(kRetiredSettingName),
        findsNothing,
        reason: 'one setting, one name',
      );
    });
  });
}
