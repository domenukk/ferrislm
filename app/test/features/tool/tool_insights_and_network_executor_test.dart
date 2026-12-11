import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/composer_and_card_action_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/client_network_http.dart';
import 'package:ferrislm_app/src/core/services/client_network_tool_executor.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/terminal/models/terminal_models.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_agent_vfs_tool_executor.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_result_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ToolCard input & output insight rendering', () {
    testWidgets(
      'shows labelled Input header, copy button, and explicit empty-output status',
      (WidgetTester tester) async {
        const ToolExecution tool = ToolExecution(
          id: 't_empty_out',
          name: 'web_search',
          rawArgs: '{"query": "ferrisLM"}',
          lifecycle: ToolLifecycleState.running,
          isCollapsed: false,
        );

        await tester.pumpWidget(
          const MaterialApp(home: Scaffold(body: ToolCard(tool: tool))),
        );
        await tester.pump();

        expect(find.text(StringConstants.toolInput), findsOneWidget);
        expect(
          find.byKey(
            const Key(
              '${ComposerAndCardActionConstants.toolCardArgsCopyButtonPrefix}t_empty_out',
            ),
          ),
          findsOneWidget,
        );
        expect(find.text('Query'), findsOneWidget);
        expect(find.text('ferrisLM'), findsOneWidget);
        expect(find.text(StringConstants.toolWaitingForOutput), findsOneWidget);
      },
    );

    testWidgets(
      'shows No arguments and Completed with no output when both are empty',
      (WidgetTester tester) async {
        const ToolExecution tool = ToolExecution(
          id: 't_no_args',
          name: 'clock',
          rawArgs: '{}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: '',
          isCollapsed: false,
        );

        await tester.pumpWidget(
          const MaterialApp(home: Scaffold(body: ToolCard(tool: tool))),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.toolInput), findsOneWidget);
        expect(find.text(StringConstants.toolNoArguments), findsOneWidget);
        expect(find.text(StringConstants.toolEmptyOutput), findsOneWidget);
      },
    );

    testWidgets(
      'allows toggling raw Input on visualized tools like ShellCommandCard',
      (WidgetTester tester) async {
        const ToolExecution tool = ToolExecution(
          id: 't_viz_args',
          name: 'shell',
          rawArgs: '{"command": "echo hi", "cwd": "/workspace"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: 'hi\n',
          isCollapsed: false,
        );

        await tester.pumpWidget(
          const MaterialApp(home: Scaffold(body: ToolCard(tool: tool))),
        );
        await tester.pumpAndSettle();

        final Finder toggle = find.byKey(
          const Key(
            '${ComposerAndCardActionConstants.toolCardToggleArgsPrefix}t_viz_args',
          ),
        );
        expect(toggle, findsOneWidget);
        expect(find.text(StringConstants.toolShowInput), findsOneWidget);

        await tester.tap(toggle);
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.toolHideInput), findsOneWidget);
        expect(find.text(StringConstants.toolInput), findsOneWidget);
        final Finder argsBox = find.byKey(
          const Key(
            '${ComposerAndCardActionConstants.toolCardArgsSectionPrefix}t_viz_args',
          ),
        );
        expect(
          find.descendant(of: argsBox, matching: find.text('/workspace')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'renders collapsed inline summary for web_search with query and result count',
      (WidgetTester tester) async {
        const ToolExecution tool = ToolExecution(
          id: 't_ws_collapsed',
          name: 'web_search',
          rawArgs: '{"query": "rust async"}',
          lifecycle: ToolLifecycleState.done,
          duration: Duration(milliseconds: 210),
          resultPreview:
              '<untrusted_tool_output>\n{"query":"rust async","count":2,"results":[{"title":"A","url":"https://a.example","snippet":"alpha"},{"title":"B","url":"https://b.example","snippet":"beta"}]}\n</untrusted_tool_output>',
          isCollapsed: true,
        );

        await tester.pumpWidget(
          const MaterialApp(home: Scaffold(body: ToolCard(tool: tool))),
        );
        await tester.pumpAndSettle();

        expect(find.text('"rust async" · 2 results'), findsOneWidget);
      },
    );
  });

  group('ToolResultView quarantine unwrapping & large JSON search rendering',
      () {
    testWidgets(
      'unwraps <untrusted_tool_output>, parses >600-char JSON before collapsing, and renders numbered search hits',
      (WidgetTester tester) async {
        final List<Map<String, String>> hits =
            List<Map<String, String>>.generate(
          5,
          (int i) => <String, String>{
            'title': 'Result Title ${i + 1}',
            'url': 'https://example.org/item-${i + 1}',
            'snippet':
                'Detailed search result description number ${i + 1} with plenty of text so the serialized payload exceeds 600 characters easily.',
          },
        );
        final String wrappedPayload =
            '<untrusted_tool_output>\n${jsonEncode(<String, Object?>{
              'query': 'rust async',
              'count': 5,
              'results': hits,
            })}\n</untrusted_tool_output>';
        expect(wrappedPayload.length, greaterThan(600));

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: ToolResultView(result: wrappedPayload),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
            find.text(StringConstants.toolExternalSourceBadge), findsOneWidget);
        expect(find.text('"rust async" · 5 results'), findsOneWidget);
        expect(find.text('1. Result Title 1'), findsOneWidget);
        expect(find.text('3. Result Title 3'), findsOneWidget);
        expect(find.text('5. Result Title 5'), findsNothing);
        expect(find.text('(5 results)'), findsOneWidget);

        await tester.tap(
          find.byKey(
            const Key(ComposerAndCardActionConstants.toolResultExpandButtonKey),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('5. Result Title 5'), findsOneWidget);
      },
    );
  });

  group('ChatState.completeTool resilience', () {
    test('retains tool result even if callId was not previously appended', () {
      final ChatMessage msg = ChatMessage(
        id: 'm1',
        role: MessageRole.assistant,
        content: '',
        createdAt: DateTime(2026),
      );
      final ChatState state = ChatState(messages: <ChatMessage>[msg]);
      final ChatState next = state.completeTool(
        'm1',
        toolId: 'reconciled_call_99',
        succeeded: true,
        preview: '{"count":1}',
        duration: const Duration(milliseconds: 50),
      );
      expect(next.messages.single.tools, hasLength(1));
      expect(next.messages.single.tools.single.id, 'reconciled_call_99');
      expect(next.messages.single.tools.single.resultPreview, '{"count":1}');
    });
  });

  group('ClientNetworkToolExecutor & TerminalAgentVfsToolExecutor', () {
    test('merges and deduplicates Wikipedia + DuckDuckGo results', () async {
      final Map<String, Object?> res = await ClientNetworkToolExecutor.execute(
        toolName: 'web_search',
        params: const <String, Object?>{'query': 'Rust language', 'limit': 4},
        httpGet: ({
          required Uri uri,
          Map<String, String> headers = const <String, String>{},
          Duration timeout = const Duration(seconds: 10),
          int maxBytes = 1024,
        }) async {
          if (uri.host.contains('wikipedia.org')) {
            return ClientHttpGetResponse(
              statusCode: 200,
              finalUrl: uri.toString(),
              contentType: 'application/json',
              body: jsonEncode(<String, Object?>{
                'query': <String, Object?>{
                  'search': <Map<String, Object?>>[
                    <String, Object?>{
                      'title': 'Rust (programming language)',
                      'snippet': '<b>Rust</b> is a systems language.',
                    },
                    <String, Object?>{
                      'title': 'Cargo (software)',
                      'snippet': 'Rust package manager.',
                    },
                  ],
                },
              }),
              bytesRead: 120,
              truncated: false,
              redirectCount: 0,
            );
          }
          return ClientHttpGetResponse(
            statusCode: 202,
            finalUrl: uri.toString(),
            contentType: 'application/x-javascript',
            body: jsonEncode(<String, Object?>{
              'Heading': 'Rust',
              'AbstractText': 'Fast memory-safe systems language.',
              'AbstractURL':
                  'https://en.wikipedia.org/wiki/Rust_(programming_language)',
              'Results': <Map<String, String>>[
                <String, String>{
                  'FirstURL': 'https://www.rust-lang.org/',
                  'Text': 'Official site - Rust homepage',
                },
              ],
            }),
            bytesRead: 180,
            truncated: false,
            redirectCount: 0,
          );
        },
      );

      expect(res['status'], 'ok');
      expect(res['count'], 3);
      final List<Object?> results = res['results']! as List<Object?>;
      expect(results, hasLength(3));
    });

    test('blocks SSRF private/loopback URLs in http_fetch', () async {
      for (final String blocked in <String>[
        'http://127.0.0.1:8080/secret',
        'http://localhost/admin',
        'http://169.254.169.254/latest/meta-data/',
        'http://10.0.0.1/',
        'http://[::1]:9000/',
      ]) {
        final Map<String, Object?> res =
            await ClientNetworkToolExecutor.execute(
          toolName: 'http_fetch',
          params: <String, Object?>{'url': blocked},
        );
        expect(res['status'], 'error', reason: 'should block $blocked');
        expect(res['error_code'], 'ssrf_blocked',
            reason: 'should flag $blocked');
      }
    });

    test(
        'TerminalAgentVfsToolExecutor fails loudly with unsupported_tool instead of missing_command',
        () {
      int nextId = 1;
      final Map<String, Object?> res = TerminalAgentVfsToolExecutor.execute(
        toolName: 'nonexistent_custom_tool',
        params: const <String, Object?>{'query': 'hello'},
        fallbackVault: SshKeyVaultService(),
        currentCwd: '/workspace',
        allocateBlockId: () => nextId++,
        upsertStaticBlock: (TerminalCommandBlock _) {},
      );
      expect(res['status'], 'error');
      expect(res['error_code'], 'unsupported_tool');
    });
  });
}
