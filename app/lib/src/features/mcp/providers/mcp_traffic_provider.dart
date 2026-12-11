import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/backend_service_provider.dart';
import '../mcp_models.dart';

/// Provider exposing live MCP JSON-RPC traffic logs recorded by the Rust backend (`L76.D.5`).
final mcpTrafficLogsProvider = FutureProvider.autoDispose<List<McpRpcLogEntry>>(
  (ref) async {
    final backend = ref.watch(backendServiceProvider);
    return backend.getMcpTrafficLogs();
  },
);
