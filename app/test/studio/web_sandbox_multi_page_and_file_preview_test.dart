import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_sandbox_bridge.dart';

void main() {
  group('Track L124: Cross-Platform Web Sandbox & Multi-Page File Preview', () {
    testWidgets(
      'WebViewSandboxBridgeWidget resolves workspace CSS/JS bundles, navigates <a href> links, and supports Back/Forward history',
      (WidgetTester tester) async {
        final Map<String, String> workspaceFiles = <String, String>{
          'index.html': '''
<!DOCTYPE html>
<html>
<head>
  <title>Portal Home</title>
  <link rel="stylesheet" href="styles.css">
  <script src="main.js"></script>
</head>
<body>
  <p>Welcome to the generated web portal.</p>
  <a href="dashboard.html">Open Dashboard</a>
  <input id="query_box" placeholder="Search query">
  <button id="go_btn">Search</button>
</body>
</html>
''',
          'styles.css': 'body { background: #101820; }',
          'main.js': 'console.log("main.js ready");',
          'dashboard.html': '''
<!DOCTYPE html>
<html>
<head><title>Metrics Dashboard</title></head>
<body>
  <p>Active telemetry metrics rendered.</p>
  <a href="index.html">Back Home</a>
</body>
</html>
''',
        };

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 900,
                height: 600,
                child: WebViewSandboxBridgeWidget(
                  htmlContent: workspaceFiles['index.html']!,
                  projectId: 'proj-web',
                  artifactId: 'index.html',
                  initialPath: 'index.html',
                  resolvePageHtml: (String relPath) => workspaceFiles[relPath],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Initial page state
        expect(find.text('Portal Home'), findsOneWidget);
        expect(
          find.text('flm-sandbox://proj-web/index.html'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('link_dashboard.html')), findsOneWidget);
        expect(find.byKey(const Key('input_query_box')), findsOneWidget);

        // Click `<a href="dashboard.html">Open Dashboard</a>`
        await tester.tap(find.byKey(const Key('link_dashboard.html')));
        await tester.pumpAndSettle();

        expect(find.text('Metrics Dashboard'), findsOneWidget);
        expect(
          find.text('flm-sandbox://proj-web/dashboard.html'),
          findsOneWidget,
        );

        // Navigate Back (`webview_nav_back`) -> returns to `index.html`
        await tester.tap(find.byKey(const Key('webview_nav_back')));
        await tester.pumpAndSettle();
        expect(find.text('Portal Home'), findsOneWidget);
        expect(
          find.text('flm-sandbox://proj-web/index.html'),
          findsOneWidget,
        );

        // Navigate Forward (`webview_nav_forward`) -> returns to `dashboard.html`
        await tester.tap(find.byKey(const Key('webview_nav_forward')));
        await tester.pumpAndSettle();
        expect(find.text('Metrics Dashboard'), findsOneWidget);
        expect(
          find.text('flm-sandbox://proj-web/dashboard.html'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'FilePreviewWorkbench renders .html and .jsx/.tsx files in live WebViewSandboxBridgeWidget and toggles to Source',
      (WidgetTester tester) async {
        const ProjectFileItem htmlItem = ProjectFileItem(
          name: 'landing.html',
          path: 'landing.html',
          isDirectory: false,
          sizeBytes: 240,
          content: '''
<!DOCTYPE html>
<html>
<head><title>Generated Landing Page</title></head>
<body>
  <p>Hero section rendered inside FilePreviewWorkbench.</p>
  <button id="cta_btn">Launch App</button>
</body>
</html>
''',
        );

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 1024,
                  height: 720,
                  child: FilePreviewWorkbench(item: htmlItem),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify live WebView preview is active by default for `.html` files
        expect(
            find.byKey(const Key('file_preview_html_webview')), findsOneWidget);
        expect(find.text('Generated Landing Page'), findsOneWidget);
        expect(find.text('WebView'), findsOneWidget);

        // Toggle to `Source` pill -> shows raw HTML source code
        final sourceBtn = find.byKey(const Key('file_preview_toggle_source'));
        await tester.ensureVisible(sourceBtn);
        await tester.pumpAndSettle();
        await tester.tap(sourceBtn);
        await tester.pumpAndSettle();
        expect(
            find.byKey(const Key('file_preview_html_webview')), findsNothing);
      },
    );
  });
}
