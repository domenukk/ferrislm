import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/artifact_mini_card.dart';
import 'package:ferrislm_app/src/features/studio/presentation/code_snippet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_preview_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_workbench.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

const String _kWebpagePrompt =
    'Build an interactive Solar Grid Telemetry webpage with HTML, CSS, and JS';

const String _kBuiltWebpageHtml = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Solar Grid Telemetry Dashboard</title>
  <style>
    body { background: #0f172a; color: #f8fafc; font-family: sans-serif; padding: 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 16px; margin-bottom: 12px; }
    .metric { font-size: 28px; font-weight: bold; color: #38bdf8; }
  </style>
</head>
<body>
  <h1>Solar Grid Telemetry Dashboard</h1>
  <div class="card">
    <h2>Photovoltaic Array Output</h2>
    <div id="solar-output" class="metric">12.4 kW</div>
    <p>Battery SoC: 94% • Inverter Efficiency: 98.2%</p>
  </div>
  <button id="boost-btn">Engage Peak Boost</button>
</body>
</html>
''';

const String _kAssistantWebpageAnswer = '''
I have created the multi-file **Solar Grid Telemetry Dashboard** in `web_dashboard/` and bundled the interactive web application below:

<flm-artifact id="solar-grid-dashboard" kind="interactiveWebApp" title="Solar Grid Telemetry Dashboard">
$_kBuiltWebpageHtml
</flm-artifact>
''';

/// Custom [MockBackendService] that replays a multi-tool agentic webpage-building turn.
class _AgenticWebpageBackend extends MockBackendService {
  _AgenticWebpageBackend({super.catalogue})
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String conv, UserInput input) async* {
    yield const ReasoningDelta(
      'Planning multi-file webpage architecture (index.html, styles.css, app.js) and verifying in workspace.',
    );
    yield const ToolCallStarted(
      callId: 'call_write_html',
      toolName: 'write_file',
      argumentsJson:
          '{"path":"web_dashboard/index.html","content":"<!DOCTYPE html>..."}',
    );
    yield const ToolCallCompleted(
      callId: 'call_write_html',
      succeeded: true,
      resultPreview: 'Wrote 612 bytes to web_dashboard/index.html',
      duration: Duration(milliseconds: 14),
    );
    yield const ToolCallStarted(
      callId: 'call_write_css',
      toolName: 'write_file',
      argumentsJson:
          '{"path":"web_dashboard/styles.css","content":"body { background: #0f172a; }"}',
    );
    yield const ToolCallCompleted(
      callId: 'call_write_css',
      succeeded: true,
      resultPreview: 'Wrote 284 bytes to web_dashboard/styles.css',
      duration: Duration(milliseconds: 9),
    );
    yield const ToolCallStarted(
      callId: 'call_verify_bash',
      toolName: 'bash',
      argumentsJson: '{"command":"ls -la web_dashboard"}',
    );
    yield const ToolCallCompleted(
      callId: 'call_verify_bash',
      succeeded: true,
      resultPreview: 'index.html  styles.css  app.js',
      duration: Duration(milliseconds: 18),
    );
    yield const TextDelta(_kAssistantWebpageAnswer);
    yield const TurnCompleted(
      promptTokens: 64,
      completionTokens: 148,
      tokensPerSecond: 142.5,
      ttftMs: 42.0,
    );

    seedTrajectory(conv, <TrajectoryMessage>[
      TrajectoryMessage(
        id: const MessageId(field0: 'msg_user_1'),
        role: Role.user,
        content: <ContentPart>[ContentPart.text(input.text)],
        attachments: const [],
        createdAtSecs: BigInt.from(1700000000),
        siblingBranches: const <BranchId>[BranchId(field0: 'main')],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: 16,
      ),
      TrajectoryMessage(
        id: const MessageId(field0: 'msg_assistant_1'),
        role: Role.assistant,
        content: const <ContentPart>[
          ContentPart.reasoning(
            'Planning multi-file webpage architecture (index.html, styles.css, app.js) and verifying in workspace.',
          ),
          ContentPart.toolCall(
            id: ToolCallId(field0: 'call_write_html'),
            name: 'write_file',
            arguments:
                '{"path":"web_dashboard/index.html","content":"<!DOCTYPE html>..."}',
          ),
          ContentPart.toolResult(
            id: ToolCallId(field0: 'call_write_html'),
            output: 'Wrote 612 bytes to web_dashboard/index.html',
            isError: false,
          ),
          ContentPart.toolCall(
            id: ToolCallId(field0: 'call_write_css'),
            name: 'write_file',
            arguments:
                '{"path":"web_dashboard/styles.css","content":"body { background: #0f172a; }"}',
          ),
          ContentPart.toolResult(
            id: ToolCallId(field0: 'call_write_css'),
            output: 'Wrote 284 bytes to web_dashboard/styles.css',
            isError: false,
          ),
          ContentPart.toolCall(
            id: ToolCallId(field0: 'call_verify_bash'),
            name: 'bash',
            arguments: '{"command":"ls -la web_dashboard"}',
          ),
          ContentPart.toolResult(
            id: ToolCallId(field0: 'call_verify_bash'),
            output: 'index.html  styles.css  app.js',
            isError: false,
          ),
          ContentPart.text(_kAssistantWebpageAnswer),
        ],
        attachments: const [],
        createdAtSecs: BigInt.from(1700000002),
        model: 'qwen3-4b',
        completionTokenCount: 148,
        stats: const TurnStats(
          ttftMs: 42.0,
          decodeTokS: 142.5,
          totalDurationMs: 1080.0,
          toolCallCount: 3,
          tokensGenerated: 148,
          promptTokens: 64,
        ),
        executionStatus: TurnExecutionStatus.completed,
        siblingBranches: const <BranchId>[BranchId(field0: 'main')],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: 148,
      ),
    ]);
  }
}

void main() {
  group('iOS Full UI, Agentic Tool Loop, and Webpage Builder Verification', () {
    testWidgets(
      '1. Clean EmptyChatView on iPhone 16 Pro viewport (393x852) has zero button clutter',
      (tester) async {
        tester.view.physicalSize = const Size(393 * 3, 852 * 3);
        tester.view.devicePixelRatio = 3.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final uninstalledEntry = ModelCatalogueEntry(
          id: EmptyChatView.recommendedModelId,
          hubRepo: 'mlx-community/Qwen3-4B-4bit',
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          appRamOverheadBytes: BigInt.zero,
          architecture: 'qwen3',
          numHiddenLayers: BigInt.from(36),
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                _AgenticWebpageBackend(
                  catalogue: <ModelCatalogueEntry>[uninstalledEntry],
                ),
              ),
            ],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_model_setup_card')),
          findsOneWidget,
        );
        // Below the phone breakpoint the CTA drops the "(Recommended)" suffix
        // so the model ID stays readable on a single line.
        expect(
          find.text(
            'Download ${EmptyChatView.formatFriendlyModelName(EmptyChatView.recommendedModelId)}',
          ),
          findsOneWidget,
        );
        expect(
          find.text(
            'Download ${EmptyChatView.recommendedModelId} (Recommended)',
          ),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_open_models_button')),
          findsOneWidget,
        );
        // Cluttered Wizard and Sandbox icon buttons must be absent.
        expect(
          find.byKey(const Key('empty_chat_open_wizard_button')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_open_sandbox_button')),
          findsNothing,
        );
      },
    );

    testWidgets(
      '2. Agentic multi-tool turn builds interactive webpage, renders ArtifactMiniCard, and previews live DOM + Source in Studio',
      (tester) async {
        tester.view.physicalSize = const Size(430 * 3, 932 * 3);
        tester.view.devicePixelRatio = 3.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final backend = _AgenticWebpageBackend();
        late ProviderContainer container;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: Builder(
              builder: (context) {
                container = ProviderScope.containerOf(context, listen: false);
                return const FlmApp();
              },
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Send prompt to build webpage via agentic tools.
        await container
            .read(chatProvider.notifier)
            .sendMessage(_kWebpagePrompt, const []);
        await tester.pumpAndSettle();

        // Verify the assistant message and ArtifactMiniCard rendered in chat.
        expect(find.byType(ArtifactMiniCard), findsOneWidget);
        expect(find.text('Solar Grid Telemetry Dashboard'), findsWidgets);
        expect(find.text(StudioConstants.webAppSummary), findsOneWidget);

        // Open the interactive webpage artifact in Studio.
        final openBtn = find.byKey(
          Key(
            StudioConstants.artifactMiniCardOpenButtonKey(
              'solar-grid-dashboard',
            ),
          ),
        );
        expect(openBtn, findsOneWidget);
        tester.widget<FilledButton>(openBtn).onPressed!();
        await tester.pumpAndSettle();

        // Verify Studio state has the interactiveWebApp artifact open.
        final studioState = container.read(studioProvider);
        expect(studioState.isOpen, isTrue);
        expect(studioState.activeArtifactId, equals('solar-grid-dashboard'));
        expect(
          studioState.activeArtifact?.kind,
          equals(ArtifactKind.interactiveWebApp),
        );

        // Verify StudioPreviewTab and StudioWorkbench are rendered with live simulated DOM content.
        expect(find.byType(StudioWorkbench), findsOneWidget);
        expect(find.byType(StudioPreviewTab), findsOneWidget);
        expect(find.textContaining('Photovoltaic Array Output'), findsWidgets);
        expect(find.textContaining('12.4 kW'), findsWidgets);

        // Switch to Source tab inside StudioWorkbench and verify raw HTML/CSS source is inspectable.
        container.read(studioProvider.notifier).selectTab(StudioTab.source);
        await tester.pumpAndSettle();

        expect(find.byType(CodeSnippetView), findsOneWidget);
        expect(find.textContaining('<!DOCTYPE html>'), findsOneWidget);

        // Patch the webpage artifact to v2 and verify version increment.
        container.read(studioProvider.notifier).patchArtifact(
              newContent: _kBuiltWebpageHtml.replaceAll('12.4 kW', '16.8 kW'),
              summary: 'Upgraded solar array peak output to 16.8 kW',
            );
        await tester.pumpAndSettle();

        final updatedArtifact = container.read(studioProvider).activeArtifact!;
        expect(updatedArtifact.currentVersion, equals(2));
        expect(updatedArtifact.currentContent, contains('16.8 kW'));
      },
    );
  });
}
