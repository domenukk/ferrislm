import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';

void main() {
  group('McpSettingsScreen', () {
    testWidgets('Displays health badges and taint warnings', (tester) async {
      final servers = [
        McpServerConfigModel(
          serverId: 'test-server',
          commandOrUrl: 'node mcp.js',
          envVars: {},
          isEnabled: true,
          healthStatus: McpServerHealth.connected,
          discoveredToolsCount: 8,
          taintBadge: McpTaintLevel.externalMcp,
          tools: const [
            McpToolDescriptor(
              fullyQualifiedName: 'test-server__read_file',
              description: 'Reads a file',
              jsonSchemaPreview: '{}',
              permissionOverride: McpToolPermissionStatus.askUser,
            ),
          ],
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: McpSettingsScreen(
            hostMcpServerEnabled: true,
            onHostMcpServerToggle: (_) {},
            connectedClientsCount: 2,
            servers: servers,
            onToolPermissionChanged: (_, __, ___) {},
            onAddServer: () {},
          ),
        ),
      );

      expect(find.text('test-server'), findsOneWidget);
      expect(find.text('connected (8 tools)'), findsOneWidget);
      expect(find.text('External MCP'), findsOneWidget);

      // Open ExpansionTile
      await tester.tap(find.text('test-server'));
      await tester.pumpAndSettle();

      expect(find.text('read_file'), findsOneWidget);
    });

    testWidgets('Fires permission change callback', (tester) async {
      bool callbackFired = false;
      final server = McpServerConfigModel(
        serverId: 's1',
        commandOrUrl: 'cmd',
        envVars: {},
        isEnabled: true,
        healthStatus: McpServerHealth.error,
        discoveredToolsCount: 1,
        taintBadge: McpTaintLevel.trustedLocal,
        tools: const [
          McpToolDescriptor(
            fullyQualifiedName: 's1__tool1',
            description: 'Desc',
            jsonSchemaPreview: '{}',
            permissionOverride: McpToolPermissionStatus.askUser,
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: McpSettingsScreen(
            hostMcpServerEnabled: false,
            onHostMcpServerToggle: (_) {},
            connectedClientsCount: 0,
            servers: [server],
            onToolPermissionChanged: (s, t, p) {
              if (p == McpToolPermissionStatus.deny) callbackFired = true;
            },
            onAddServer: () {},
          ),
        ),
      );

      await tester.tap(find.text('s1'));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Ask User'));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Deny').last);
      await tester.pumpAndSettle();

      expect(callbackFired, isTrue);
    });
  });

  group('McpTrafficInspectorSheet', () {
    testWidgets('Filters RPC logs by server id', (tester) async {
      final logs = [
        McpRpcLogEntry(
          timestamp: DateTime.now(),
          direction: McpRpcDirection.outbound,
          serverId: 's1',
          method: 'm1',
          jsonPayload: '{"req":1}',
          latencyMs: 10,
        ),
        McpRpcLogEntry(
          timestamp: DateTime.now(),
          direction: McpRpcDirection.inbound,
          serverId: 's2',
          method: 'm2',
          jsonPayload: '{"res":2}',
          latencyMs: 20,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: McpTrafficInspectorSheet(logs: logs, filterServerId: 's1'),
          ),
        ),
      );

      expect(find.text('s1 · m1'), findsOneWidget);
      expect(find.text('s2 · m2'), findsNothing);
    });
  });
}
