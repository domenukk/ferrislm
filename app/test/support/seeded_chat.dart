import 'dart:convert';

import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';

/// A [ChatNotifier] whose state is fixed at construction, so a conversation
/// can be posed without driving a backend turn.
class SeededChatNotifier extends ChatNotifier {
  SeededChatNotifier(ChatState initial) : super(MockBackendService()) {
    state = initial;
  }
}

/// Fixture values for [fileDiffResultPreview], exposed so assertions can name
/// the same strings the fixture renders.
abstract final class FileDiffFixture {
  /// Path the fake tool reports having rewritten.
  static const String path = 'crates/flm-engine/src/kv_cache.rs';

  static const String _beforeContent = 'pub struct KvCache {\n}\n';
  static const String _afterContent =
      'pub struct KvCache {\n    pinned: usize,\n}\n';
  static const String _unifiedDiff =
      '@@ -1,2 +1,3 @@\n pub struct KvCache {\n+    pinned: usize,\n }\n';
  static const String _hunkHeader = '@@ -1,2 +1,3 @@';
  static const String _addedLineText = '    pinned: usize,';
  static const int _addedLineNumber = 2;
  static const int _linesAdded = 1;
  static const int _linesRemoved = 0;

  /// The `file_diff` payload exactly as a Rust tool serializes it into
  /// `ToolResult.preview`; [ToolExecution.visualization] parses this string,
  /// so a diff cannot be injected any other way.
  static String resultPreview() => jsonEncode(<String, Object?>{
        ToolVisualizationJson.resultKey: <String, Object?>{
          ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileDiff,
          ToolVisualizationJson.path: path,
          ToolVisualizationJson.beforeContent: _beforeContent,
          ToolVisualizationJson.afterContent: _afterContent,
          ToolVisualizationJson.unifiedDiff: _unifiedDiff,
          ToolVisualizationJson.hunks: <Object?>[
            <String, Object?>{
              ToolVisualizationJson.header: _hunkHeader,
              ToolVisualizationJson.lines: <Object?>[
                <String, Object?>{
                  ToolVisualizationJson.kindKey: DiffLineKind.added.wireName,
                  ToolVisualizationJson.lineNumberAfter: _addedLineNumber,
                  ToolVisualizationJson.text: _addedLineText,
                },
              ],
            },
          ],
          ToolVisualizationJson.linesAdded: _linesAdded,
          ToolVisualizationJson.linesRemoved: _linesRemoved,
          ToolVisualizationJson.canRevert: true,
        },
      });
}

/// One assistant turn whose tool rewrote [FileDiffFixture.path].
ChatState chatStateWithOneFileDiff() {
  const String toolId = 'tool_write_file_1';
  const String toolName = 'write_file';
  const String toolRawArgs = '{}';
  const String messageId = 'msg_with_diff';
  const String messageContent = 'Pinned the KV prefix.';

  return ChatState(
    messages: <ChatMessage>[
      ChatMessage(
        id: messageId,
        role: MessageRole.assistant,
        content: messageContent,
        createdAt: DateTime.utc(2026),
        tools: <ToolExecution>[
          ToolExecution(
            id: toolId,
            name: toolName,
            rawArgs: toolRawArgs,
            lifecycle: ToolLifecycleState.done,
            resultPreview: FileDiffFixture.resultPreview(),
          ),
        ],
      ),
    ],
  );
}
