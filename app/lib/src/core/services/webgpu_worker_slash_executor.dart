import 'package:flutter/foundation.dart' show debugPrint;

import 'backend_service.dart' show MessageNodeDto;
import 'slash_command_evaluator.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_conversation_store.dart';

const String _kRpcKeyType = 'type';
const String _kRpcKeyConvId = 'conv_id';
const String _kRpcKeyCommand = 'command';
const String _kRpcTypeSlashCommand = 'slash_command';
const String _kSlashPlanOn = '/plan on';
const String _kSlashPlanOff = '/plan off';
const String _kSlashPlanApprove = '/plan approve';
const String _kSlashModelPrefix = '/model ';
const String _kCloudModelPrefix = 'cloud:';
const String _kModelSelectorAuto = 'auto';
const String _kOsModelSlashPrefix = 'os/';
const String _kOsModelColonPrefix = 'os:';

/// Evaluates WebGPU-worker local slash commands and mutates conversation history state.
abstract final class WebGpuWorkerSlashExecutor {
  static Future<SlashCommandOutcome> _selectValidatedModel({
    required String targetId,
    required void Function(String modelId) onSelectModel,
    Future<bool> Function(String modelId)? isModelCached,
  }) async {
    final String trimmed = targetId.trim();
    if (trimmed.isEmpty) {
      return const SlashCommandOutcome.message(
          text: 'Usage: /model <model_id>');
    }
    final String lower = trimmed.toLowerCase();
    final bool skipOpfsCacheCheck = lower.startsWith(_kCloudModelPrefix) ||
        lower == _kModelSelectorAuto ||
        lower.startsWith(_kOsModelSlashPrefix) ||
        lower.startsWith(_kOsModelColonPrefix);
    if (!skipOpfsCacheCheck && isModelCached != null) {
      final bool cached = await isModelCached(trimmed);
      if (!cached) {
        return SlashCommandOutcome.message(
          text:
              'Model "$trimmed" is not downloaded in browser storage. Download it first before switching.',
        );
      }
    }
    onSelectModel(trimmed);
    return SlashCommandOutcome.modelSwitched(modelId: trimmed);
  }

  static Future<SlashCommandOutcome> execute({
    required String convId,
    required String cmd,
    required WebGpuWorkerConversationStore convStore,
    required void Function(String modelId) onSelectModel,
    required Future<void> Function(String convId, String branchName) setBranch,
    required Future<String> Function({required String id, String? title})
        forkConversation,
    Future<String> Function(String convId, String question)?
        generateEphemeralBtw,
    Future<bool> Function(String modelId)? isModelCached,
    WebWorkerRpcTransport? transport,
  }) async {
    final String normalizedCmd = cmd.trim().toLowerCase();
    if (normalizedCmd == '/tools' || normalizedCmd.startsWith('/tools ')) {
      return SlashCommandOutcome.message(
        text: BackendServiceSlashAndRuntimeCatalog.formatGroupedToolsSummary(
          excludeMobileOnly: true,
        ),
      );
    }
    if (normalizedCmd == '/stats' || normalizedCmd == '/status') {
      final int prefixTokens = convStore.estimatedPrefixTokens(convId);
      final int msgCount = convStore.history[convId]?.length ?? 0;
      return SlashCommandOutcome.message(
        text: '### Session Status\n'
            '- **Conversation:** `$convId`\n'
            '- **Conversation:** $msgCount messages · $prefixTokens tokens\n'
            '- **Runtime:** Ready (WebGPU)',
      );
    }
    if (normalizedCmd.startsWith(_kSlashModelPrefix)) {
      final String targetId =
          cmd.trim().substring(_kSlashModelPrefix.length).trim();
      if (targetId.isNotEmpty) {
        return _selectValidatedModel(
          targetId: targetId,
          onSelectModel: onSelectModel,
          isModelCached: isModelCached,
        );
      }
    }
    final SlashCommandOutcome outcome =
        await BackendServiceSlashAndRuntimeCatalog.evaluateSlashCommandViaFfi(
      convId,
      cmd,
    );
    switch (outcome) {
      case SlashOutcomeClear():
        convStore.history[convId]?.clear();
        convStore.trajectoryByConversation[convId]?.clear();
        convStore.syncSummaryCount(convId, 0);
        convStore.persist();
        return outcome;
      case SlashOutcomeUndone():
        convStore.popForRegenerate(convId);
        return outcome;
      case SlashOutcomeRewound(:final int turns, :final String mode):
        for (int i = 0; i < turns; i++) {
          convStore.popForRegenerate(convId);
        }
        final List<MessageNodeDto> rem =
            convStore.trajectoryByConversation[convId] ??
                const <MessageNodeDto>[];
        final String targetNodeId =
            rem.isNotEmpty ? rem.last.id.field0 : 'root';
        return SlashCommandOutcome.rewound(
          turns: turns,
          mode: mode,
          targetNodeId: targetNodeId,
          restoredFilesCount: 0,
          summary:
              'Rewound $turns ${turns == 1 ? 'turn' : 'turns'} ($mode) to $targetNodeId.',
        );
      case SlashOutcomeModelSwitched(:final String modelId):
        if (modelId.trim().isNotEmpty) {
          return _selectValidatedModel(
            targetId: modelId,
            onSelectModel: onSelectModel,
            isModelCached: isModelCached,
          );
        }
        return outcome;
      case SlashOutcomeBranched(
          :final String branchId,
          :final String branchName,
        ):
        final int prefixTokens = convStore.estimatedPrefixTokens(convId);
        await setBranch(convId, branchName);
        return SlashCommandOutcome.branched(
          branchId: branchId,
          branchName: branchName,
          reusedPrefixTokens: prefixTokens,
        );
      case SlashOutcomeForked(:final String? initialPrompt):
        final int prefixTokens = convStore.estimatedPrefixTokens(convId);
        try {
          final String forkedId = await forkConversation(id: convId);
          return SlashCommandOutcome.forked(
            newConversationId: forkedId,
            sourceConversationId: convId,
            reusedPrefixTokens: prefixTokens,
            initialPrompt: initialPrompt,
          );
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[WebGpuWorkerSlashExecutor] /fork failed for $convId: $err\n$stackTrace',
          );
          rethrow;
        }
      case SlashOutcomeSideOpened(:final String? initialPrompt):
        final int prefixTokens = convStore.estimatedPrefixTokens(convId);
        try {
          final String sideId = await forkConversation(
            id: convId,
            title: 'Side: $convId',
          );
          return SlashCommandOutcome.sideOpened(
            childConversationId: sideId,
            parentConversationId: convId,
            reusedPrefixTokens: prefixTokens,
            initialPrompt: initialPrompt,
          );
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[WebGpuWorkerSlashExecutor] /side failed for $convId: $err\n$stackTrace',
          );
          rethrow;
        }
      case SlashOutcomePlanModeChanged(
          :final bool enabled,
          :final bool approved,
        ):
        final WebWorkerRpcTransport? activeTransport = transport;
        if (activeTransport != null) {
          final String workerPlanCmd = approved
              ? _kSlashPlanApprove
              : (enabled ? _kSlashPlanOn : _kSlashPlanOff);
          await activeTransport.sendRequestJson(<String, Object?>{
            _kRpcKeyType: _kRpcTypeSlashCommand,
            _kRpcKeyConvId: convId,
            _kRpcKeyCommand: workerPlanCmd,
          });
        }
        return outcome;
      case SlashOutcomeBtwAnswered(
          :final String question,
          :final String answer,
        ):
        if (answer.trim().isNotEmpty) {
          return outcome;
        }
        if (generateEphemeralBtw == null) {
          throw UnsupportedError(
            'WebGPU worker ephemeral /btw generation is not initialized for question "$question".',
          );
        }
        final int prefixTokens = convStore.estimatedPrefixTokens(convId);
        final String generated = await generateEphemeralBtw(convId, question);
        return SlashCommandOutcome.btwAnswered(
          question: question,
          answer: generated,
          reusedPrefixTokens: prefixTokens,
          reprefilledHistoryTokens: 0,
        );
      default:
        return outcome;
    }
  }
}
