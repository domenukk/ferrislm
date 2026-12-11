import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/adaptive_studio_sheet.dart';
import 'package:ferrislm_app/src/features/studio/presentation/fix_with_ai_button.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_activity_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_workbench.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_sandbox_bridge.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';

void main() {
  group('L27.13 — Sandboxed WebView Runtime & Virtual Asset Scheme', () {
    test('auto-injects mobile viewport meta tag into HTML without viewport',
        () {
      const rawHtml =
          '<!DOCTYPE html><html><head><title>Test App</title></head><body><h1>Hello</h1></body></html>';
      final prepared = WebViewSandboxBridge.prepareHtmlPayload(rawHtml);

      expect(
        prepared,
        contains(
          '<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">',
        ),
      );
      expect(prepared, contains('id="flm-touch-action"'));
      expect(prepared, contains('__flm_observer'));
    });

    test('preserves existing viewport meta tag without double injection', () {
      const existingHtml =
          '<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Custom</title></head><body>Content</body></html>';
      final prepared = WebViewSandboxBridge.prepareHtmlPayload(existingHtml);

      // Should contain only one viewport tag
      final count = RegExp('name="viewport"').allMatches(prepared).length;
      expect(count, equals(1));
    });

    test('builds and parses custom virtual asset URIs across platforms', () {
      final iosUri = WebViewSandboxBridge.buildSandboxUri(
        projectId: 'calc-101',
        relativePath: 'index.html',
        platform: TargetPlatform.iOS,
      );
      expect(
        iosUri.toString(),
        equals('flm-sandbox://project-calc-101/index.html'),
      );

      final parsedIos = WebViewSandboxBridge.parseSandboxUri(iosUri);
      expect(parsedIos, isNotNull);
      expect(parsedIos!.projectId, equals('calc-101'));
      expect(parsedIos.relativePath, equals('index.html'));

      final androidUri = WebViewSandboxBridge.buildSandboxUri(
        projectId: 'calc-101',
        relativePath: 'assets/main.js',
        platform: TargetPlatform.android,
      );
      expect(
        androidUri.toString(),
        equals('https://flm-sandbox.local/project-calc-101/assets/main.js'),
      );

      final parsedAndroid = WebViewSandboxBridge.parseSandboxUri(androidUri);
      expect(parsedAndroid, isNotNull);
      expect(parsedAndroid!.projectId, equals('calc-101'));
      expect(parsedAndroid.relativePath, equals('assets/main.js'));
    });
  });

  group('L27.14 — Bidirectional JS Behavior Observation Bridge', () {
    test('parses structured WebViewObservationEvent payloads', () {
      final logJson = {
        'event_type': 'console_log',
        'level': 'error',
        'message': 'Division by zero',
        'timestamp_ms': 1726400000000,
      };
      final logEvent = WebViewObservationEvent.fromPayload(logJson);
      expect(logEvent, isA<ConsoleLogObservationEvent>());
      final typedLog = logEvent as ConsoleLogObservationEvent;
      expect(typedLog.level, equals(LogLevel.error));
      expect(typedLog.message, equals('Division by zero'));

      final errorJson = {
        'event_type': 'runtime_error',
        'message': 'Uncaught TypeError: Cannot read properties of null',
        'source_line': 42,
        'source_column': 10,
        'source_url': 'index.html',
        'stack_trace':
            'TypeError: Cannot read properties of null\n    at HTMLButtonElement.onclick (index.html:42:10)',
        'timestamp_ms': 1726400000100,
      };
      final errorEvent = WebViewObservationEvent.fromPayload(errorJson);
      expect(errorEvent, isA<RuntimeErrorObservationEvent>());
      final typedError = errorEvent as RuntimeErrorObservationEvent;
      expect(typedError.sourceLine, equals(42));
      expect(typedError.stackTrace, contains('index.html:42:10'));

      final snapJson = {
        'event_type': 'dom_snapshot',
        'title': 'Mini Game',
        'visible_text_summary': 'Score: 0',
        'computed_viewport': {'width': 390.0, 'height': 844.0},
        'overflow_detected': false,
        'interactive_elements': [
          {
            'tag': 'button',
            'id': 'start-btn',
            'text': 'Start Game',
            'bounding_box': {
              'x': 20.0,
              'y': 100.0,
              'width': 120.0,
              'height': 48.0,
            },
            'is_interactive': true,
            'is_visible': true,
          },
        ],
        'timestamp_ms': 1726400000200,
      };
      final snapEvent = WebViewObservationEvent.fromPayload(snapJson);
      expect(snapEvent, isA<DomSnapshotObservationEvent>());
      final typedSnap = snapEvent as DomSnapshotObservationEvent;
      expect(typedSnap.title, equals('Mini Game'));
      expect(typedSnap.interactiveElements.length, equals(1));
      expect(
        typedSnap.interactiveElements.first.selector,
        equals('#start-btn'),
      );
    });
  });

  group('L27.15 — Live Studio Console Drawer & One-Tap Fix with AI', () {
    testWidgets('renders error badge and red alert card on runtime error', (
      tester,
    ) async {
      final events = <WebViewObservationEvent>[
        const ConsoleLogObservationEvent(
          level: LogLevel.info,
          message: 'App mounting',
          timestampMs: 1726400000000,
        ),
        const RuntimeErrorObservationEvent(
          message:
              'Uncaught TypeError: Cannot read properties of null (reading \'addEventListener\')',
          sourceLine: 12,
          sourceColumn: 5,
          sourceUrl: 'index.html',
          stackTrace:
              'TypeError: Cannot read properties of null\n    at init (index.html:12:5)',
          timestampMs: 1726400000100,
        ),
      ];

      String? capturedPrompt;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StudioActivityTab(
              events: events,
              sourceCode: '<html><body>Buggy Code</body></html>',
              onTriggerRepair: (prompt) {
                capturedPrompt = prompt;
              },
            ),
          ),
        ),
      );

      // Verify error badge
      expect(find.byKey(const Key('badge_error_count')), findsOneWidget);
      expect(find.text('Errors (1)'), findsOneWidget);

      // Verify red runtime error alert card
      expect(find.byKey(const Key('card_runtime_error_alert')), findsOneWidget);
      expect(
        find.textContaining('Cannot read properties of null'),
        findsAtLeastNWidgets(1),
      );

      // Verify [✨ Fix Error with AI] button
      expect(find.byKey(const Key('btn_fix_with_ai')), findsOneWidget);

      // Tap [✨ Fix Error with AI]
      await tester.tap(find.byKey(const Key('btn_fix_with_ai')));
      await tester.pump();

      expect(capturedPrompt, isNotNull);
      expect(
        capturedPrompt,
        contains('Fix the following JavaScript runtime error'),
      );
      expect(capturedPrompt, contains('Cannot read properties of null'));
      expect(capturedPrompt, contains('Buggy Code'));
    });

    test('FixWithAiButton formats structured repair prompt turn', () {
      const error = RuntimeErrorObservationEvent(
        message: 'Uncaught ReferenceError: x is not defined',
        sourceLine: 88,
        sourceColumn: 12,
        sourceUrl: 'app.js',
        stackTrace:
            'ReferenceError: x is not defined\n    at calculate (app.js:88:12)',
        timestampMs: 1726400000000,
      );

      const snap = DomSnapshotObservationEvent(
        title: 'Calculator v1',
        visibleTextSummary: 'Display 0',
        viewportWidth: 390.0,
        viewportHeight: 844.0,
        overflowDetected: false,
        interactiveElements: [
          DomElementInfo(tag: 'button', id: 'calc-btn', text: 'Calc'),
        ],
        timestampMs: 1726400000000,
      );

      final prompt = FixWithAiButton.buildRepairPrompt(
        error: error,
        domSnapshot: snap,
        sourceCode: '<button id="calc-btn">Calc</button>',
      );

      expect(
        prompt,
        contains(
          '**Error Message**: `Uncaught ReferenceError: x is not defined`',
        ),
      );
      expect(prompt, contains('**Source Line**: 88'));
      expect(prompt, contains('**DOM State Snapshot**:'));
      expect(prompt, contains('- **Title**: "Calculator v1"'));
      expect(prompt, contains('- **Interactive Elements**: [#calc-btn]'));
      expect(
        prompt,
        contains(
          'Please emit a corrected, self-contained single-file HTML/CSS/JS version',
        ),
      );
    });
  });

  group('L27.17 — End-to-End Sandbox Observer & Self-Healing Loop', () {
    testWidgets(
      'executes complete v1 error -> AI fix -> v2 clean verification loop',
      (tester) async {
        final v1Artifact = ArtifactRecord(
          id: 'interactive-calc',
          projectId: 'project-test',
          kind: ArtifactKind.interactiveWebApp,
          title: 'Interactive Calculator',
          versions: [
            ArtifactVersion(
              versionNumber: 1,
              content: '''<!DOCTYPE html>
<html>
<head><title>Buggy Calculator</title></head>
<body>
  <h1>Calculator</h1>
  <button id="btn-calc">Calculate</button>
  <script>
 // Deliberate runtime bug
    null.addEventListener('click', function() {});
  </script>
</body>
</html>''',
              summary: 'Initial buggy implementation',
              createdAt: DateTime.now(),
            ),
          ],
          createdAt: DateTime.now(),
          updatedAt: DateTime.now(),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (context, ref, _) {
                    final studioState = ref.watch(studioProvider);
                    final artifact = studioState.activeArtifact ?? v1Artifact;

                    return StudioWorkbench(
                      artifact: artifact,
                      initialTab: StudioTab.preview,
                      events: studioState.events,
                      onObservationEvent: (ev) {
                        ref
                            .read(studioProvider.notifier)
                            .recordObservationEvent(ev);
                      },
                      onTriggerRepair: (prompt) {
                        // Simulate Assistant emitting fixed v2 version
                        const v2CleanHtml = '''<!DOCTYPE html>
<html>
<head><title>Fixed Calculator</title></head>
<body>
  <h1>Calculator</h1>
  <button id="btn-calc">Calculate</button>
  <script>
    document.getElementById('btn-calc').onclick = function() {
      console.log('Calculation performed cleanly');
    };
  </script>
</body>
</html>''';
                        ref.read(studioProvider.notifier).patchArtifact(
                              newContent: v2CleanHtml,
                              summary: 'Fixed null event listener bug',
                            );
                      },
                    );
                  },
                ),
              ),
            ),
          ),
        );

        // Allow DOM parsing and error evaluation
        await tester.pumpAndSettle();

        // 1. Checkpoint: webview_runtime_error_badge_and_fix_cta
        // Switch to Activity / Console tab
        await tester.tap(
          find.byKey(
            Key(
              StudioConstants.studioTabSegmentKey(
                StudioTab.activityConsole.name,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('badge_error_count')), findsOneWidget);
        expect(find.byKey(const Key('btn_fix_with_ai')), findsOneWidget);
        expect(find.textContaining('Errors (1)'), findsAtLeastNWidgets(1));

        // 2. Tap [✨ Fix Error with AI] -> trigger autonomous patch to v2
        await tester.tap(find.byKey(const Key('btn_fix_with_ai')));
        await tester.pumpAndSettle();

        // 3. Checkpoint: webview_self_healed_app_v2_clean
        // Verify active version is updated to v2
        expect(find.text('Fixed Calculator'), findsOneWidget);
        expect(find.text('v2 • Latest'), findsOneWidget);

        // Verify error badge is now gone in clean v2
        expect(find.byKey(const Key('badge_error_count')), findsNothing);

        // Verify interactive button responds to synthetic touch
        expect(find.byKey(const Key('btn_btn-calc')), findsOneWidget);
        await tester.tap(find.byKey(const Key('btn_btn-calc')));
        await tester.pumpAndSettle();
      },
    );

    testWidgets('renders mobile floating Studio pill and AdaptiveStudioSheet', (
      tester,
    ) async {
      final artifact = ArtifactRecord(
        id: 'app-art',
        kind: ArtifactKind.interactiveWebApp,
        title: 'Weather App',
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content:
                '<html><head><title>Weather</title></head><body><h1>Weather 24°C</h1></body></html>',
            createdAt: DateTime.now(),
          ),
        ],
        createdAt: DateTime.now(),
        updatedAt: DateTime.now(),
      );

      bool pillTapped = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Stack(
              children: <Widget>[
                FloatingStudioPill(
                  artifact: artifact,
                  errorCount: 1,
                  onTap: () {
                    pillTapped = true;
                  },
                ),
              ],
            ),
          ),
        ),
      );

      expect(find.byKey(const Key('floating_studio_pill')), findsOneWidget);
      expect(find.text('Weather App'), findsOneWidget);
      expect(find.text('1'), findsOneWidget);

      await tester.tap(find.byKey(const Key('floating_studio_pill')));
      expect(pillTapped, isTrue);
    });
  });
}
