import 'package:ferrislm_app/src/core/constants/mcp_and_reasoning_constants.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

const List<Size> _kViewports = <Size>[
  Size(390, 844),
  Size(800, 1280),
  Size(1440, 900),
];

void main() {
  group('McpModels equality, hashCode, and displayNameForServer', () {
    test('McpToolDescriptor.displayNameForServer strips server prefix', () {
      const McpToolDescriptor tool = McpToolDescriptor(
        fullyQualifiedName: 'ghidra-mcp__decompile_function',
        description: 'Decompile function at address or symbol.',
        jsonSchemaPreview: '{"type":"object"}',
      );

      expect(tool.displayNameForServer('ghidra-mcp'), 'decompile_function');
      expect(tool.displayNameForServer('  ghidra-mcp  '), 'decompile_function');
      expect(
        tool.displayNameForServer('other-server'),
        'ghidra-mcp__decompile_function',
      );
      expect(tool.displayNameForServer(''), 'ghidra-mcp__decompile_function');
    });

    test(
        'McpToolDescriptor, McpServerConfigModel, and McpRpcLogEntry value equality',
        () {
      const McpToolDescriptor toolA = McpToolDescriptor(
        fullyQualifiedName: 'ghidra-mcp__decompile_function',
        description: 'Decompile function',
        jsonSchemaPreview: '{}',
        permissionOverride: McpToolPermissionStatus.askUser,
      );
      final McpToolDescriptor toolB = toolA.copyWith();
      final McpToolDescriptor toolC = toolA.copyWith(
        permissionOverride: McpToolPermissionStatus.allowSession,
      );

      expect(toolA, equals(toolB));
      expect(toolA.hashCode, equals(toolB.hashCode));
      expect(toolA, isNot(equals(toolC)));

      final McpServerConfigModel serverA = McpServerConfigModel(
        serverId: 'ghidra-mcp',
        commandOrUrl: 'ghidra-mcp --headless',
        envVars: const <String, String>{'A': '1', 'B': '2'},
        isEnabled: true,
        healthStatus: McpServerHealth.connected,
        discoveredToolsCount: 1,
        taintBadge: McpTaintLevel.trustedLocal,
        tools: <McpToolDescriptor>[toolA],
      );
      final McpServerConfigModel serverB = McpServerConfigModel(
        serverId: 'ghidra-mcp',
        commandOrUrl: 'ghidra-mcp --headless',
        envVars: const <String, String>{'B': '2', 'A': '1'},
        isEnabled: true,
        healthStatus: McpServerHealth.connected,
        discoveredToolsCount: 1,
        taintBadge: McpTaintLevel.trustedLocal,
        tools: <McpToolDescriptor>[toolB],
      );
      final McpServerConfigModel serverC = serverA.copyWith(
        healthStatus: McpServerHealth.reconnecting,
      );

      expect(serverA, equals(serverB));
      expect(serverA.hashCode, equals(serverB.hashCode));
      expect(serverA, isNot(equals(serverC)));

      final DateTime ts = DateTime.utc(2026, 10, 16, 12, 0, 0);
      final McpRpcLogEntry logA = McpRpcLogEntry(
        timestamp: ts,
        direction: McpRpcDirection.inbound,
        serverId: 'ghidra-mcp',
        method: 'tools/call',
        jsonPayload: '{"jsonrpc":"2.0","id":1,"result":{}}',
        latencyMs: 15,
      );
      final McpRpcLogEntry logB = McpRpcLogEntry(
        timestamp: ts,
        direction: McpRpcDirection.inbound,
        serverId: 'ghidra-mcp',
        method: 'tools/call',
        jsonPayload: '{"jsonrpc":"2.0","id":1,"result":{}}',
        latencyMs: 15,
      );
      final McpRpcLogEntry logC = McpRpcLogEntry(
        timestamp: ts,
        direction: McpRpcDirection.outbound,
        serverId: 'ghidra-mcp',
        method: 'tools/call',
        jsonPayload: '{"jsonrpc":"2.0","id":1,"result":{}}',
        latencyMs: 15,
      );

      expect(logA, equals(logB));
      expect(logA.hashCode, equals(logB.hashCode));
      expect(logA, isNot(equals(logC)));
    });
  });

  group('McpSettingsScreen layout and tool display', () {
    for (final Size viewport in _kViewports) {
      testWidgets(
        'renders stripped tool names and keeps title + dropdown on one row at ${viewport.width.toInt()}x${viewport.height.toInt()}',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(viewport);
          addTearDown(() => tester.binding.setSurfaceSize(null));

          McpToolPermissionStatus? updatedStatus;
          const McpServerConfigModel server = McpServerConfigModel(
            serverId: 'ghidra-mcp',
            commandOrUrl: 'ghidra-mcp --stdio',
            envVars: <String, String>{},
            isEnabled: true,
            healthStatus: McpServerHealth.connected,
            discoveredToolsCount: 1,
            taintBadge: McpTaintLevel.externalMcp,
            tools: <McpToolDescriptor>[
              McpToolDescriptor(
                fullyQualifiedName: 'ghidra-mcp__decompile_function',
                description:
                    'Decompiles the target function into C pseudocode.',
                jsonSchemaPreview: '{"type":"object"}',
                permissionOverride: McpToolPermissionStatus.askUser,
              ),
            ],
          );

          await tester.pumpWidget(
            MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: viewport),
                child: McpSettingsScreen(
                  hostMcpServerEnabled: true,
                  onHostMcpServerToggle: (_) {},
                  connectedClientsCount: 1,
                  servers: const <McpServerConfigModel>[server],
                  onToolPermissionChanged: (
                    McpServerConfigModel s,
                    McpToolDescriptor t,
                    McpToolPermissionStatus status,
                  ) {
                    updatedStatus = status;
                  },
                  onAddServer: () {},
                ),
              ),
            ),
          );

          await tester.tap(find.text('ghidra-mcp'));
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(find.text('decompile_function'), findsOneWidget);
          expect(find.text('ghidra-mcp__decompile_function'), findsNothing);

          // Verify title and dropdown are on the same horizontal row, with description below
          final Offset titleCenter =
              tester.getCenter(find.text('decompile_function'));
          final Offset dropdownCenter = tester.getCenter(
            find.byType(DropdownButton<McpToolPermissionStatus>),
          );
          final Offset descriptionTopLeft = tester.getTopLeft(
            find.text('Decompiles the target function into C pseudocode.'),
          );

          expect((titleCenter.dy - dropdownCenter.dy).abs(), lessThan(12.0));
          expect(descriptionTopLeft.dy, greaterThan(titleCenter.dy));

          await tester.tap(find.text('Ask User'));
          await tester.pumpAndSettle();
          await tester.tap(find.text('Allow Session').last);
          await tester.pumpAndSettle();

          expect(updatedStatus, equals(McpToolPermissionStatus.allowSession));
        },
      );
    }
  });

  group('McpTrafficInspectorSheet', () {
    test(
        'hasTopLevelJsonRpcError avoids false positives on nested error text or null error',
        () {
      expect(
        McpTrafficInspectorSheet.hasTopLevelJsonRpcError(
          '{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"No \\"error\\": 0 found"}]}}',
        ),
        isFalse,
      );
      expect(
        McpTrafficInspectorSheet.hasTopLevelJsonRpcError(
          '{"jsonrpc":"2.0","id":1,"error":null,"result":{"ok":true}}',
        ),
        isFalse,
      );
      expect(
        McpTrafficInspectorSheet.hasTopLevelJsonRpcError(
          '{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"Internal error"}}',
        ),
        isTrue,
      );
      expect(
        McpTrafficInspectorSheet.hasTopLevelJsonRpcError('not valid json {'),
        isFalse,
      );
    });

    testWidgets(
      'supports showCloseButton, onRefresh, false-positive-free error icons, and stable expanded log keys across filtering',
      (WidgetTester tester) async {
        int refreshCount = 0;
        final List<McpRpcLogEntry> logs = <McpRpcLogEntry>[
          McpRpcLogEntry(
            timestamp: DateTime.utc(2026, 10, 16, 10, 0, 1),
            direction: McpRpcDirection.inbound,
            serverId: 'memory-mfs',
            method: 'tools/call',
            jsonPayload:
                '{"jsonrpc":"2.0","id":1,"result":{"text":"Contains \\"error\\": false inside result text\\nline2\\nline3\\nline4\\nline5"}}',
            latencyMs: 12,
          ),
          McpRpcLogEntry(
            timestamp: DateTime.utc(2026, 10, 16, 10, 0, 2),
            direction: McpRpcDirection.inbound,
            serverId: 'ghidra-mcp',
            method: 'tools/call',
            jsonPayload:
                '{"jsonrpc":"2.0","id":2,"error":{"code":-32602,"message":"Invalid address"}}',
            latencyMs: 25,
          ),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: McpTrafficInspectorSheet(
                logs: logs,
                showCloseButton: false,
                onRefresh: () => refreshCount++,
              ),
            ),
          ),
        );

        // Close button hidden when showCloseButton is false; refresh button present
        expect(
          find.byKey(const Key(McpTrafficInspectorSheet.closeButtonKey)),
          findsNothing,
        );
        final Finder refreshBtn =
            find.byKey(const Key(McpTrafficInspectorSheet.refreshButtonKey));
        expect(refreshBtn, findsOneWidget);
        await tester.tap(refreshBtn);
        expect(refreshCount, equals(1));

        // First log has '"error":' in result text but no top-level error -> arrow_downward, not error icon
        // Second log has top-level non-null 'error' -> error_outline_rounded
        expect(find.byIcon(Icons.arrow_downward), findsOneWidget);
        expect(find.byIcon(Icons.error_outline_rounded), findsOneWidget);

        // Stable keys based on logEntryId preserve expanded state when filtering
        final Key secondCardKey = McpTrafficInspectorSheet.logCardKey(logs[1]);
        expect(find.byKey(secondCardKey), findsOneWidget);

        await tester.tap(find.byKey(secondCardKey));
        await tester.pump();

        // Filter to only ghidra-mcp so logs[1] moves from index 1 to index 0
        await tester.enterText(
          find.byKey(
              const Key(McpAndReasoningConstants.mcpTrafficSearchFieldKey)),
          'ghidra-mcp',
        );
        await tester.pump();

        expect(find.byKey(secondCardKey), findsOneWidget);
        final Text payloadText = tester.widget<Text>(
          find.text(logs[1].jsonPayload),
        );
        expect(payloadText.maxLines, isNull);
        expect(payloadText.overflow, equals(TextOverflow.visible));
      },
    );
  });
}
