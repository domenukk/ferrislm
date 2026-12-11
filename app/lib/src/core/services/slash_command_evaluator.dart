import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../features/composer/models/slash_command_descriptors_generated.dart';
import '../../rust/api/keybindings.dart';
import '../../rust/frb_generated.dart';
import '../markdown/rust_markdown_bridge.dart';
import 'backend_service.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';

const String _kSlashActionPrefix = '__slash__:';
const String _kRpcKeyConvId = 'conv_id';
const String _kRpcKeyCommand = 'command';
const String _kRpcKeyType = 'type';
const String _kRpcKeyKind = 'kind';
const String _kRpcKeyOk = 'ok';
const String _kRpcKeyStatus = 'status';
const String _kRpcKeyError = 'error';
const String _kRpcStatusError = 'error';
const String _kRpcTypeTerminalRpcError = 'terminal_rpc_error';
const String _kRpcTypeSlashCommand = 'slash_command';
const String _kErrSlashRuntimeUnavailablePrefix =
    'Rust slash command runtime is not initialized for command "';
const String _kErrSlashRuntimeUnavailableSuffix = '".';

/// Tagged-union outcome returned by `executeSlashCommand` (`L83.H.2`).
sealed class SlashCommandOutcome {
  const SlashCommandOutcome();

  const factory SlashCommandOutcome.sideOpened({
    required String childConversationId,
    required String parentConversationId,
    required int reusedPrefixTokens,
    String? initialPrompt,
  }) = SlashOutcomeSideOpened;

  const factory SlashCommandOutcome.btwAnswered({
    required String question,
    required String answer,
    required int reusedPrefixTokens,
    required int reprefilledHistoryTokens,
  }) = SlashOutcomeBtwAnswered;

  const factory SlashCommandOutcome.forked({
    required String newConversationId,
    required String sourceConversationId,
    required int reusedPrefixTokens,
    String? initialPrompt,
  }) = SlashOutcomeForked;

  const factory SlashCommandOutcome.branched({
    required String branchId,
    required String branchName,
    required int reusedPrefixTokens,
  }) = SlashOutcomeBranched;

  const factory SlashCommandOutcome.planModeChanged({
    required bool enabled,
    required bool approved,
  }) = SlashOutcomePlanModeChanged;

  const factory SlashCommandOutcome.thinkingChanged({required String mode}) =
      SlashOutcomeThinkingChanged;

  const factory SlashCommandOutcome.modelSwitched({required String modelId}) =
      SlashOutcomeModelSwitched;

  const factory SlashCommandOutcome.clear() = SlashOutcomeClear;

  const factory SlashCommandOutcome.undone({required int messageCount}) =
      SlashOutcomeUndone;

  const factory SlashCommandOutcome.rewound({
    required int turns,
    required String mode,
    required String targetNodeId,
    required int restoredFilesCount,
    required String summary,
  }) = SlashOutcomeRewound;

  const factory SlashCommandOutcome.message({required String text}) =
      SlashOutcomeMessage;

  Map<String, dynamic> toJson();

  factory SlashCommandOutcome.fromJson(Map<String, dynamic> json) {
    final kind = json['kind'] as String? ?? 'message';
    switch (kind) {
      case 'side_opened':
        return SlashOutcomeSideOpened(
          childConversationId: json['child_conversation_id'] as String? ?? '',
          parentConversationId: json['parent_conversation_id'] as String? ?? '',
          reusedPrefixTokens:
              (json['reused_prefix_tokens'] as num?)?.toInt() ?? 0,
          initialPrompt: json['initial_prompt'] as String?,
        );
      case 'btw_answered':
        return SlashOutcomeBtwAnswered(
          question: json['question'] as String? ?? '',
          answer: json['answer'] as String? ?? '',
          reusedPrefixTokens:
              (json['reused_prefix_tokens'] as num?)?.toInt() ?? 0,
          reprefilledHistoryTokens:
              (json['reprefilled_history_tokens'] as num?)?.toInt() ?? 0,
        );
      case 'forked':
        return SlashOutcomeForked(
          newConversationId: json['new_conversation_id'] as String? ?? '',
          sourceConversationId: json['source_conversation_id'] as String? ?? '',
          reusedPrefixTokens:
              (json['reused_prefix_tokens'] as num?)?.toInt() ?? 0,
          initialPrompt: json['initial_prompt'] as String?,
        );
      case 'branched':
        return SlashOutcomeBranched(
          branchId: json['branch_id'] as String? ?? '',
          branchName: json['branch_name'] as String? ?? '',
          reusedPrefixTokens:
              (json['reused_prefix_tokens'] as num?)?.toInt() ?? 0,
        );
      case 'plan_mode_changed':
        return SlashOutcomePlanModeChanged(
          enabled: json['enabled'] as bool? ?? false,
          approved: json['approved'] as bool? ?? false,
        );
      case 'thinking_changed':
        return SlashOutcomeThinkingChanged(
          mode: json['mode'] as String? ?? 'auto',
        );
      case 'model_switched':
        return SlashOutcomeModelSwitched(
          modelId: json['model_id'] as String? ?? '',
        );
      case 'clear':
        return const SlashOutcomeClear();
      case 'undone':
        return SlashOutcomeUndone(
          messageCount: (json['message_count'] as num?)?.toInt() ?? 1,
        );
      case 'rewound':
        return SlashOutcomeRewound(
          turns: (json['turns'] as num?)?.toInt() ?? 1,
          mode: json['mode'] as String? ?? 'conversation',
          targetNodeId: json['target_node_id'] as String? ?? '',
          restoredFilesCount:
              (json['restored_files_count'] as num?)?.toInt() ?? 0,
          summary: json['summary'] as String? ?? '',
        );
      case 'message':
      default:
        return SlashOutcomeMessage(text: json['text'] as String? ?? '');
    }
  }
}

final class SlashOutcomeSideOpened extends SlashCommandOutcome {
  final String childConversationId;
  final String parentConversationId;
  final int reusedPrefixTokens;
  final String? initialPrompt;

  const SlashOutcomeSideOpened({
    required this.childConversationId,
    required this.parentConversationId,
    required this.reusedPrefixTokens,
    this.initialPrompt,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'side_opened',
        'child_conversation_id': childConversationId,
        'parent_conversation_id': parentConversationId,
        'reused_prefix_tokens': reusedPrefixTokens,
        'initial_prompt': initialPrompt,
      };
}

final class SlashOutcomeBtwAnswered extends SlashCommandOutcome {
  final String question;
  final String answer;
  final int reusedPrefixTokens;
  final int reprefilledHistoryTokens;

  const SlashOutcomeBtwAnswered({
    required this.question,
    required this.answer,
    required this.reusedPrefixTokens,
    required this.reprefilledHistoryTokens,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'btw_answered',
        'question': question,
        'answer': answer,
        'reused_prefix_tokens': reusedPrefixTokens,
        'reprefilled_history_tokens': reprefilledHistoryTokens,
      };
}

final class SlashOutcomeForked extends SlashCommandOutcome {
  final String newConversationId;
  final String sourceConversationId;
  final int reusedPrefixTokens;
  final String? initialPrompt;

  const SlashOutcomeForked({
    required this.newConversationId,
    required this.sourceConversationId,
    required this.reusedPrefixTokens,
    this.initialPrompt,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'forked',
        'new_conversation_id': newConversationId,
        'source_conversation_id': sourceConversationId,
        'reused_prefix_tokens': reusedPrefixTokens,
        'initial_prompt': initialPrompt,
      };
}

final class SlashOutcomeBranched extends SlashCommandOutcome {
  final String branchId;
  final String branchName;
  final int reusedPrefixTokens;

  const SlashOutcomeBranched({
    required this.branchId,
    required this.branchName,
    required this.reusedPrefixTokens,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'branched',
        'branch_id': branchId,
        'branch_name': branchName,
        'reused_prefix_tokens': reusedPrefixTokens,
      };
}

final class SlashOutcomePlanModeChanged extends SlashCommandOutcome {
  final bool enabled;
  final bool approved;

  const SlashOutcomePlanModeChanged({
    required this.enabled,
    required this.approved,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'plan_mode_changed',
        'enabled': enabled,
        'approved': approved,
      };
}

final class SlashOutcomeThinkingChanged extends SlashCommandOutcome {
  final String mode;

  const SlashOutcomeThinkingChanged({required this.mode});

  @override
  Map<String, dynamic> toJson() => {'kind': 'thinking_changed', 'mode': mode};
}

final class SlashOutcomeModelSwitched extends SlashCommandOutcome {
  final String modelId;

  const SlashOutcomeModelSwitched({required this.modelId});

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'model_switched',
        'model_id': modelId,
      };
}

final class SlashOutcomeClear extends SlashCommandOutcome {
  const SlashOutcomeClear();

  @override
  Map<String, dynamic> toJson() => const {'kind': 'clear'};
}

final class SlashOutcomeUndone extends SlashCommandOutcome {
  final int messageCount;

  const SlashOutcomeUndone({required this.messageCount});

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'undone',
        'message_count': messageCount,
      };
}

final class SlashOutcomeRewound extends SlashCommandOutcome {
  final int turns;
  final String mode;
  final String targetNodeId;
  final int restoredFilesCount;
  final String summary;

  const SlashOutcomeRewound({
    required this.turns,
    required this.mode,
    required this.targetNodeId,
    required this.restoredFilesCount,
    required this.summary,
  });

  @override
  Map<String, dynamic> toJson() => {
        'kind': 'rewound',
        'turns': turns,
        'mode': mode,
        'target_node_id': targetNodeId,
        'restored_files_count': restoredFilesCount,
        'summary': summary,
      };
}

final class SlashOutcomeMessage extends SlashCommandOutcome {
  final String text;

  const SlashOutcomeMessage({required this.text});

  @override
  Map<String, dynamic> toJson() => {'kind': 'message', 'text': text};
}

/// Optional capability interface for backends supporting structured `SlashCommandOutcome`
/// and runtime capability/command descriptor discovery (`L83.H.2`, `L83.H.3`).
abstract interface class SlashCapableBackendService {
  Future<SlashCommandOutcome> executeSlashCommand(String convId, String cmd);
  Future<String> getSlashCommandDescriptorsJson();
  Future<String> getThinkingModeDescriptorsJson();
  Future<String> getCompactionModeDescriptorsJson();
  Future<String> getSessionModeDescriptorsJson();
  Future<String> getBuiltinToolDescriptorsJson();
}

extension BackendServiceSlashAndRuntimeCatalog on BackendService {
  /// Optional override hook for testing Rust FFI slash command evaluation (`L168.A.1`).
  @visibleForTesting
  static Future<SlashCommandOutcome> Function(String convId, String cmd)?
      ffiSlashCommandEvaluatorOverride;

  Future<SlashCommandOutcome> executeSlashCommand(
    String convId,
    String cmd,
  ) async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService).executeSlashCommand(
        convId,
        cmd,
      );
    }
    return evaluateSlashCommandViaFfi(convId, cmd);
  }

  static void _throwIfSlashRpcError(
    Map<String, dynamic> decoded,
    String fallbackDetail,
  ) {
    final Object? rawError = decoded[_kRpcKeyError];
    final bool hasExplicitError = decoded[_kRpcKeyOk] == false ||
        decoded[_kRpcKeyStatus] == _kRpcStatusError ||
        decoded[_kRpcKeyType] == _kRpcTypeTerminalRpcError ||
        (!decoded.containsKey(_kRpcKeyKind) &&
            rawError is String &&
            rawError.trim().isNotEmpty);
    if (hasExplicitError) {
      final String detail =
          rawError != null && rawError.toString().trim().isNotEmpty
              ? rawError.toString()
              : fallbackDetail;
      throw StateError(detail);
    }
  }

  /// Evaluates [cmd] for [convId] strictly through the Rust FFI bridge or Web Worker RPC (`L168.A.1`, `D-03`).
  static Future<SlashCommandOutcome> evaluateSlashCommandViaFfi(
    String convId,
    String cmd,
  ) async {
    final overrideFn = ffiSlashCommandEvaluatorOverride;
    if (overrideFn != null) {
      return overrideFn(convId, cmd);
    }
    final String trimmed = cmd.trim();
    final String payload = jsonEncode(<String, Object?>{
      _kRpcKeyConvId: convId,
      _kRpcKeyCommand: trimmed,
    });
    if (RustLib.instance.initialized) {
      final String rawJson =
          await dispatchKeyAction(actionId: '$_kSlashActionPrefix$payload');
      if (rawJson.trim().isNotEmpty) {
        final Object? decoded = jsonDecode(rawJson);
        if (decoded is Map<String, dynamic>) {
          _throwIfSlashRpcError(decoded, rawJson);
          return SlashCommandOutcome.fromJson(decoded);
        }
      }
    }
    if (DynamicLibraryChatRuntimeService.instance.hasBoundDomainRpcSymbols) {
      final String rawJson =
          DynamicLibraryChatRuntimeService.instance.dispatchSlashRpc(payload);
      if (rawJson.trim().isNotEmpty) {
        final Object? decoded = jsonDecode(rawJson);
        if (decoded is Map<String, dynamic>) {
          final Object? errVal = decoded['error'];
          final bool appUninitialized = errVal is String &&
              errVal.contains('ChatApp has not been initialized');
          if (!appUninitialized) {
            _throwIfSlashRpcError(decoded, rawJson);
            return SlashCommandOutcome.fromJson(decoded);
          }
        }
      }
    }
    final Map<String, dynamic>? workerResp =
        RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
      _kRpcKeyType: _kRpcTypeSlashCommand,
      _kRpcKeyConvId: convId,
      _kRpcKeyCommand: trimmed,
    });
    if (workerResp != null) {
      _throwIfSlashRpcError(workerResp, jsonEncode(workerResp));
      if (workerResp.containsKey(_kRpcKeyKind)) {
        return SlashCommandOutcome.fromJson(workerResp);
      }
    }
    throw StateError(
      '$_kErrSlashRuntimeUnavailablePrefix$trimmed$_kErrSlashRuntimeUnavailableSuffix',
    );
  }

  static bool isMobileOnlyToolWireName(String wireName) =>
      wireName.startsWith('android_') ||
      wireName.startsWith('ios_') ||
      wireName == 'ai_intent_reply';

  static String _toolCategoryFor(String wireName) {
    if (wireName.startsWith('file_') ||
        wireName == 'apply_patch' ||
        wireName == 'edit_file' ||
        wireName == 'list_dir' ||
        wireName == 'glob' ||
        wireName == 'grep' ||
        wireName.startsWith('search_') ||
        wireName.startsWith('lsp_') ||
        wireName.startsWith('code_') ||
        wireName.startsWith('jj_') ||
        wireName.startsWith('git_')) {
      return 'Workspace & Code';
    }
    if (wireName == 'shell' ||
        wireName == 'bash' ||
        wireName.startsWith('python') ||
        wireName.startsWith('run_') ||
        wireName == 'calculator' ||
        wireName == 'batch' ||
        wireName.startsWith('repl')) {
      return 'Execution & Sandbox';
    }
    if (wireName.startsWith('web_') ||
        wireName.startsWith('http_') ||
        wireName.startsWith('fetch') ||
        wireName.startsWith('browser_') ||
        wireName.startsWith('url_') ||
        wireName.startsWith('cdp_')) {
      return 'Web & Network';
    }
    if (wireName.startsWith('memory') ||
        wireName.startsWith('task') ||
        wireName.startsWith('schedule') ||
        wireName.startsWith('subagent') ||
        wireName.startsWith('agent_') ||
        wireName.startsWith('delegate') ||
        wireName.startsWith('todo') ||
        wireName.startsWith('skill') ||
        wireName.startsWith('mcp_')) {
      return 'Agents, Tasks & MCP';
    }
    if (wireName.startsWith('vision') ||
        wireName.startsWith('image') ||
        wireName.startsWith('audio') ||
        wireName.startsWith('video') ||
        wireName.startsWith('tts') ||
        wireName.startsWith('stt') ||
        wireName.startsWith('clipboard') ||
        wireName.startsWith('screenshot') ||
        wireName == 'battery' ||
        wireName.startsWith('location') ||
        wireName.startsWith('notification') ||
        wireName.startsWith('android_') ||
        wireName.startsWith('ios_')) {
      return 'Multimodal & Device';
    }
    return 'Session & Workflow';
  }

  /// Formats built-in agent tools into a compact grouped summary (optionally omitting mobile-only tools on Web).
  static String formatGroupedToolsSummary({required bool excludeMobileOnly}) {
    final List<CanonicalBuiltinToolDescriptor> visible = GeneratedBuiltinTools
        .all
        .where(
            (t) => !excludeMobileOnly || !isMobileOnlyToolWireName(t.wireName))
        .toList(growable: false);
    const List<String> groupOrder = <String>[
      'Workspace & Code',
      'Execution & Sandbox',
      'Web & Network',
      'Agents, Tasks & MCP',
      'Multimodal & Device',
      'Session & Workflow',
    ];
    final Map<String, List<String>> grouped = <String, List<String>>{
      for (final String group in groupOrder) group: <String>[],
    };
    for (final CanonicalBuiltinToolDescriptor tool in visible) {
      grouped[_toolCategoryFor(tool.wireName)]!.add('`${tool.wireName}`');
    }
    final StringBuffer buf = StringBuffer(
      '### Built-in Agent Tools (${visible.length})\n\n',
    );
    for (final String group in groupOrder) {
      final List<String> names = grouped[group]!;
      if (names.isEmpty) continue;
      buf.writeln('- **$group (${names.length}):** ${names.join(', ')}');
    }
    return buf.toString().trimRight();
  }

  static String canonicalSlashCommandDescriptorsJson() => jsonEncode(
        GeneratedSlashCommands.all
            .map(
              (c) => <String, Object?>{
                'name': c.name,
                'description': c.description,
                'usage': c.usage,
                'icon': c.icon,
                'category': c.category,
                'is_destructive': c.isDestructive,
              },
            )
            .toList(growable: false),
      );

  static String canonicalThinkingModeDescriptorsJson() => jsonEncode(
        GeneratedThinkingModes.all
            .map(
              (m) => <String, Object?>{
                'id': m.id,
                'title': m.title,
                'short_label': m.shortLabel,
                'slash_command': m.slashCommand,
                'description': m.description,
                'is_thinking_enabled': m.isThinkingEnabled,
              },
            )
            .toList(growable: false),
      );

  static String canonicalCompactionModeDescriptorsJson() => jsonEncode(
        GeneratedCompactionModes.all
            .map(
              (m) => <String, Object?>{
                'id': m.id,
                'title': m.title,
                'subtitle': m.subtitle,
                'slash_command': m.slashCommand,
                'description': m.description,
              },
            )
            .toList(growable: false),
      );

  static String canonicalSessionModeDescriptorsJson() => jsonEncode(
        GeneratedSessionModes.all
            .map(
              (m) => <String, Object?>{
                'id': m.id,
                'title': m.title,
                'chip_label': m.chipLabel,
                'description': m.description,
                'is_elevated_risk': m.isElevatedRisk,
                'requires_consent': m.requiresConsent,
              },
            )
            .toList(growable: false),
      );

  static String canonicalBuiltinToolDescriptorsJson() => jsonEncode(
        GeneratedBuiltinTools.all
            .map(
              (t) => <String, Object?>{
                'wire_name': t.wireName,
                'display_name': t.displayName,
                'description': t.description,
                'is_recommended': t.isRecommended,
              },
            )
            .toList(growable: false),
      );

  Future<String> getSlashCommandDescriptorsJson() async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService)
          .getSlashCommandDescriptorsJson();
    }
    return canonicalSlashCommandDescriptorsJson();
  }

  Future<String> getThinkingModeDescriptorsJson() async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService)
          .getThinkingModeDescriptorsJson();
    }
    return canonicalThinkingModeDescriptorsJson();
  }

  Future<String> getCompactionModeDescriptorsJson() async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService)
          .getCompactionModeDescriptorsJson();
    }
    return canonicalCompactionModeDescriptorsJson();
  }

  Future<String> getSessionModeDescriptorsJson() async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService)
          .getSessionModeDescriptorsJson();
    }
    return canonicalSessionModeDescriptorsJson();
  }

  Future<String> getBuiltinToolDescriptorsJson() async {
    if (this is SlashCapableBackendService) {
      return (this as SlashCapableBackendService)
          .getBuiltinToolDescriptorsJson();
    }
    return canonicalBuiltinToolDescriptorsJson();
  }
}
