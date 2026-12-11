import 'package:ferrislm_app/src/features/chat/data/trajectory_mapper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

const int _kTurnEpochSecs = 1762425600;
const int _kGeneratedCount = 48;
const int _kEffectiveCountWithPrompt = 112;
const int _kExpectedDerivedPromptCount = 64;
const int _kReportedPromptCount = 192;
const int _kZeroPromptCount = 0;
const int _kFabricatedPromptFallback = 1;
const double _kSampleTtftMs = 31.5;
const double _kSampleDecodeTokS = 54.0;
const double _kSampleDurationMs = 920.0;
const String _kFabricatedWeightsFormat = '4-bit affine';
const List<String> _kReloadedModelIds = <String>[
  'edge0-8b-fp8',
  'qwen3.5-0.8b',
  'cloud:gemini',
];

TrajectoryMessage _buildPersistedAssistantMessage({
  required String id,
  required int promptTokens,
  required int tokensGenerated,
  required int effectiveTokens,
  String? model,
}) {
  return TrajectoryMessage(
    id: MessageId(field0: id),
    role: Role.assistant,
    content: const <ContentPart>[
      ContentPart.text('Persisted assistant reply.'),
    ],
    createdAtSecs: BigInt.from(_kTurnEpochSecs),
    model: model,
    completionTokenCount: tokensGenerated,
    stats: TurnStats(
      ttftMs: _kSampleTtftMs,
      decodeTokS: _kSampleDecodeTokS,
      totalDurationMs: _kSampleDurationMs,
      toolCallCount: 0,
      tokensGenerated: tokensGenerated,
      promptTokens: promptTokens,
    ),
    executionStatus: TurnExecutionStatus.completed,
    attachments: const <AttachmentRef>[],
    siblingBranches: const <BranchId>[],
    activeSiblingIndex: BigInt.zero,
    effectiveTokens: effectiveTokens,
  );
}

void main() {
  group('L174.E.3 TrajectoryMapper telemetry honesty', () {
    test(
      'maps unmeasured promptTokens == 0 with effectiveTokens == tokensGenerated to 0 without fabricating 1 or weightsFormat',
      () {
        final TrajectoryMessage persisted = _buildPersistedAssistantMessage(
          id: 'msg-unmeasured-prompt',
          promptTokens: _kZeroPromptCount,
          tokensGenerated: _kGeneratedCount,
          effectiveTokens: _kGeneratedCount,
          model: 'qwen3.5-0.8b',
        );

        final ChatMessage msg = TrajectoryMapper.toChatMessage(persisted);
        final MessageStats? stats = msg.stats;
        expect(stats, isNotNull);
        expect(stats!.promptTokens, equals(_kZeroPromptCount));
        expect(stats.promptTokens, isNot(equals(_kFabricatedPromptFallback)));
        expect(stats.completionTokens, equals(_kGeneratedCount));
        expect(stats.totalTokens, equals(_kGeneratedCount));
        expect(stats.weightsFormat, isNull);
        expect(stats.weightsFormat, isNot(equals(_kFabricatedWeightsFormat)));
      },
    );

    test(
      'derives promptTokens from effectiveTokens - tokensGenerated when promptTokens == 0 and effectiveTokens > tokensGenerated',
      () {
        final TrajectoryMessage persisted = _buildPersistedAssistantMessage(
          id: 'msg-effective-derived-prompt',
          promptTokens: _kZeroPromptCount,
          tokensGenerated: _kGeneratedCount,
          effectiveTokens: _kEffectiveCountWithPrompt,
          model: 'edge0-8b-fp8',
        );

        final ChatMessage msg = TrajectoryMapper.toChatMessage(persisted);
        final MessageStats? stats = msg.stats;
        expect(stats, isNotNull);
        expect(stats!.promptTokens, equals(_kExpectedDerivedPromptCount));
        expect(stats.completionTokens, equals(_kGeneratedCount));
        expect(stats.totalTokens, equals(_kEffectiveCountWithPrompt));
        expect(stats.weightsFormat, isNull);
      },
    );

    test(
      'preserves reported promptTokens > 0 and modelId across local/FP8/GGUF/cloud models without fabricating 4-bit affine weightsFormat',
      () {
        for (final String modelId in _kReloadedModelIds) {
          final TrajectoryMessage persisted = _buildPersistedAssistantMessage(
            id: 'msg-$modelId',
            promptTokens: _kReportedPromptCount,
            tokensGenerated: _kGeneratedCount,
            effectiveTokens: _kReportedPromptCount + _kGeneratedCount,
            model: modelId,
          );

          final ChatMessage msg = TrajectoryMapper.toChatMessage(persisted);
          final MessageStats? stats = msg.stats;
          expect(stats, isNotNull, reason: 'stats missing for $modelId');
          expect(
            stats!.promptTokens,
            equals(_kReportedPromptCount),
            reason: 'promptTokens mismatch for $modelId',
          );
          expect(
            stats.completionTokens,
            equals(_kGeneratedCount),
            reason: 'completionTokens mismatch for $modelId',
          );
          expect(
            stats.totalTokens,
            equals(_kReportedPromptCount + _kGeneratedCount),
            reason: 'totalTokens mismatch for $modelId',
          );
          expect(
            stats.modelId,
            equals(modelId),
            reason: 'modelId mismatch for $modelId',
          );
          expect(
            stats.weightsFormat,
            isNull,
            reason: 'weightsFormat must not be fabricated for $modelId',
          );
        }
      },
    );
  });
}
