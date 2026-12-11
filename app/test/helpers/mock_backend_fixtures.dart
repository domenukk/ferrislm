import 'package:ferrislm_app/src/core/services/client_agentic_run_helper.dart';
import 'package:ferrislm_app/src/core/services/known_hub_aliases_generated.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'mock_inference_script.dart';

/// Predefined catalog entries, canned seeds, hub models, and trajectory record
/// fixtures used by `MockBackendService` and test suites.
abstract final class MockBackendFixtures {
  /// Builds the scripted default catalogue: two installed entries and one downloadable entry.
  static List<ModelCatalogueEntry> defaultCatalogue() => <ModelCatalogueEntry>[
        installedEntry(
          id: MockModelCatalogue.installedMultimodalId,
          supportsVision: true,
          supportsAudio: true,
        ),
        installedEntry(
          id: MockModelCatalogue.installedTextOnlyId,
          supportsVision: false,
          supportsAudio: false,
        ),
        ModelCatalogueEntry(
          id: MockModelCatalogue.notInstalledId,
          hubRepo: MockModelCatalogue.notInstalledHubRepo,
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          appRamOverheadBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      ];

  static ModelCatalogueEntry installedEntry({
    required String id,
    required bool supportsVision,
    required bool supportsAudio,
  }) =>
      ModelCatalogueEntry(
        id: id,
        hubRepo: id.contains('/') &&
                !id.startsWith('os/') &&
                !id.startsWith('cloud:')
            ? id
            : null,
        installState: ModelInstallState.ready,
        statusMessage: null,
        localPath: 'models/$id',
        diskUsageBytes: BigInt.from(MockModelCatalogue.installedDiskUsageBytes),
        appRamOverheadBytes: BigInt.zero,
        architecture: MockModelCatalogue.installedArchitecture,
        numHiddenLayers: BigInt.from(MockModelCatalogue.installedHiddenLayers),
        quantization: ModelQuantization.affine4Bit(
          groupSize: BigInt.from(MockModelCatalogue.installedQuantGroupSize),
        ),
        supportsVision: supportsVision,
        supportsAudio: supportsAudio,
        supportsThinking: true,
        supportsTools: true,
      );

  /// Completion tokens reported for a fully streamed script answer.
  ///
  /// Every emitted chunk counts as [kMockChunkWordCount] tokens.
  static int scriptedCompletionTokens(MockInferenceScript script) {
    final words = script.answer.split(' ').length;
    final chunks = (words + kMockChunkWordCount - 1) ~/ kMockChunkWordCount;
    return chunks * kMockChunkWordCount;
  }

  static int wordCount(String text) =>
      text.trim().isEmpty ? 0 : text.trim().split(RegExp(r'\s+')).length;

  static BigInt nowSecs() =>
      BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);

  static ConversationSummary buildSummary({
    required String id,
    required String title,
    required String preset,
    int messageCount = 0,
    BigInt? timestampSecs,
  }) {
    final seconds = timestampSecs ?? nowSecs();
    return ConversationSummary(
      id: ConversationId(field0: id),
      title: title,
      createdAt: seconds,
      updatedAt: seconds,
      messageCount: BigInt.from(messageCount),
      activeBranch: const BranchId(field0: 'main'),
      preset: PresetId(field0: preset),
    );
  }

  static TrajectoryMessage buildUserRecord({
    required int turnIndex,
    required String text,
    required List<AttachmentRef> attachments,
    BigInt? timestampSecs,
  }) {
    return TrajectoryMessage(
      id: MessageId(field0: 'msg_mock_${turnIndex}_user'),
      role: Role.user,
      content: <ContentPart>[ContentPart.text(text)],
      createdAtSecs: timestampSecs ?? nowSecs(),
      model: null,
      completionTokenCount: null,
      stats: null,
      executionStatus: null,
      attachments: attachments,
      siblingBranches: const <BranchId>[BranchId(field0: 'main')],
      activeSiblingIndex: BigInt.zero,
      effectiveTokens: 0,
    );
  }

  static TrajectoryMessage buildAssistantRecord({
    required String messageId,
    required MockInferenceScript script,
    required String toolCallId,
    required int completionTokens,
    required TurnExecutionStatus status,
    required String modelName,
    BigInt? timestampSecs,
  }) {
    final tool = script.tool;
    final content = <ContentPart>[
      ContentPart.reasoning(script.reasoning),
      if (tool != null) ...<ContentPart>[
        ContentPart.toolCall(
          id: ToolCallId(field0: toolCallId),
          name: tool.name,
          arguments: tool.argumentsJson,
        ),
        ContentPart.toolResult(
          id: ToolCallId(field0: toolCallId),
          output: tool.resultPreview,
          isError: false,
        ),
      ],
      ContentPart.text(script.answer),
    ];
    return TrajectoryMessage(
      id: MessageId(field0: messageId),
      role: Role.assistant,
      content: content,
      createdAtSecs: timestampSecs ?? nowSecs(),
      model: modelName,
      completionTokenCount: completionTokens,
      stats: TurnStats(
        ttftMs: MockInferenceTiming.reportedTtftMs,
        decodeTokS: MockInferenceTiming.reportedTokensPerSecond,
        totalDurationMs: MockInferenceTiming.reportedTtftMs +
            completionTokens * MockInferenceTiming.reportedInterTokenLatencyMs,
        toolCallCount: tool != null ? 1 : 0,
        tokensGenerated: completionTokens,
        promptTokens: wordCount(script.reasoning) > 0
            ? wordCount(script.reasoning)
            : wordCount(script.answer).clamp(1, 4096),
      ),
      executionStatus: status,
      attachments: const <AttachmentRef>[],
      siblingBranches: const <BranchId>[BranchId(field0: 'main')],
      activeSiblingIndex: BigInt.zero,
      effectiveTokens: completionTokens,
    );
  }

  /// Builds seeded conversation summaries and trajectory messages.
  static ({
    List<ConversationSummary> conversations,
    Map<String, List<TrajectoryMessage>> trajectories,
    int nextTurnCounter,
  }) buildSeedConversations({
    int startConversationIndex = 0,
    int startTurnCounter = 0,
    required String modelName,
  }) {
    final conversations = <ConversationSummary>[];
    final trajectories = <String, List<TrajectoryMessage>>{};
    var turnCounter = startTurnCounter;

    for (final seed in MockConversationSeeds.all) {
      final id = 'conv_seed_${startConversationIndex + conversations.length}';
      final messages = <TrajectoryMessage>[];
      for (final turn in seed.turns) {
        turnCounter += 1;
        messages.add(
          buildUserRecord(
            turnIndex: turnCounter,
            text: turn.prompt,
            attachments: const <AttachmentRef>[],
          ),
        );
        turnCounter += 1;
        final turnId = 'turn_mock_$turnCounter';
        final messageId = 'msg_mock_$turnCounter';
        final toolCallId = '${turnId}_tool';
        messages.add(
          buildAssistantRecord(
            messageId: messageId,
            script: turn.script,
            toolCallId: toolCallId,
            completionTokens: scriptedCompletionTokens(turn.script),
            status: TurnExecutionStatus.completed,
            modelName: modelName,
          ),
        );
      }
      trajectories[id] = messages;
      conversations.add(
        buildSummary(
          id: id,
          title: seed.title,
          preset: MockConversationSeeds.preset,
          messageCount: messages.length,
        ),
      );
    }
    return (
      conversations: conversations,
      trajectories: trajectories,
      nextTurnCounter: turnCounter,
    );
  }

  /// Aggregates swarm run metrics for activity summary displays.
  static SwarmActivitySummary computeSwarmActivitySummary(
    List<RunSnapshot> runs,
  ) =>
      ClientAgenticRunHelper.computeSwarmActivitySummary(runs);

  /// Filters and sorts the curated Hugging Face Hub model catalog for [request].
  static List<HubModelSummaryDto> filterCuratedHubCatalog(
    HubSearchRequestDto request,
  ) {
    final List<HubModelSummaryDto> candidates = buildDefaultHubCatalog();
    final String? queryNorm = request.query?.trim().toLowerCase();
    final String? authorNorm = request.author?.trim().toLowerCase();

    final List<HubModelSummaryDto> filtered = candidates.where((item) {
      if (!request.includePinned && item.isPinnedOfficial) {
        return false;
      }
      if (!request.sizeBucket.matches(item.parameterCount)) {
        return false;
      }
      if (request.compatibleOnly &&
          item.compatibilityKind == FlmCompatibilityKindDto.unsupported) {
        return false;
      }
      if (queryNorm != null && queryNorm.isNotEmpty) {
        final bool matchesRepo = item.repoId.toLowerCase().contains(queryNorm);
        final bool matchesTag =
            item.tags.any((t) => t.toLowerCase().contains(queryNorm));
        final bool matchesQuant =
            (item.quantizationHint ?? '').toLowerCase().contains(queryNorm);
        if (!matchesRepo && !matchesTag && !matchesQuant) {
          return false;
        }
      }
      if (authorNorm != null &&
          authorNorm.isNotEmpty &&
          !item.author.toLowerCase().contains(authorNorm)) {
        return false;
      }
      return true;
    }).toList();

    filtered.sort((a, b) => switch (request.sort) {
          HubSortOrderDto.optimal =>
            (a.optimalScore != null && b.optimalScore != null)
                ? b.optimalScore!.compareTo(a.optimalScore!)
                : 0,
          HubSortOrderDto.trending =>
            b.trendingScore.compareTo(a.trendingScore),
          HubSortOrderDto.downloads => b.downloads.compareTo(a.downloads),
          HubSortOrderDto.likes => b.likes.compareTo(a.likes),
          HubSortOrderDto.lastModified =>
            (b.lastModified ?? '').compareTo(a.lastModified ?? ''),
          HubSortOrderDto.createdAt => (b.createdAt ?? b.lastModified ?? '')
              .compareTo(a.createdAt ?? a.lastModified ?? ''),
          HubSortOrderDto.sizeAsc => (a.estimatedDiskBytes ?? BigInt.zero)
              .compareTo(b.estimatedDiskBytes ?? BigInt.zero),
          HubSortOrderDto.sizeDesc => (b.estimatedDiskBytes ?? BigInt.zero)
              .compareTo(a.estimatedDiskBytes ?? BigInt.zero),
        });

    final int maxResults = request.limit.clamp(1, 100);
    return filtered.length > maxResults
        ? filtered.sublist(0, maxResults)
        : filtered;
  }

  static List<HubModelSummaryDto> _baseCuratedHubEntries() =>
      <HubModelSummaryDto>[
        HubModelSummaryDto(
          repoId: 'Qwen/Qwen3-4B-Instruct',
          author: 'Qwen',
          modelName: 'Qwen3-4B-Instruct',
          downloads: 412000,
          likes: 1180,
          trendingScore: 158.4,
          parameterCount: 4022468096,
          formattedParams: '4.0B',
          estimatedDiskBytes: 2510000000,
          quantizationHint: '4-bit',
          pipelineTag: 'text-generation',
          tags: <String>['safetensors', 'text-generation', 'qwen3', '4b'],
          lastModified: '2026-09-18T12:00:00.000Z',
          isPinnedOfficial: false,
          compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
          compatibilityDetail: 'Compatible (4-bit SafeTensors)',
        ),
        HubModelSummaryDto(
          repoId: 'google/gemma-3-4b-it',
          author: 'google',
          modelName: 'gemma-3-4b-it',
          downloads: 520000,
          likes: 1290,
          trendingScore: 149.2,
          parameterCount: 4000000000,
          formattedParams: '4.0B',
          estimatedDiskBytes: 2500000000,
          quantizationHint: '4-bit',
          pipelineTag: 'image-text-to-text',
          tags: <String>['safetensors', 'gemma3', '4b', 'vision'],
          lastModified: '2026-09-19T11:00:00.000Z',
          isPinnedOfficial: false,
          compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
          compatibilityDetail: 'Compatible (4-bit SafeTensors)',
        ),
        HubModelSummaryDto(
          repoId: 'google/gemma-4-12B-it',
          author: 'google',
          modelName: 'gemma-4-12B-it',
          downloads: 640000,
          likes: 1420,
          trendingScore: 154.0,
          parameterCount: 12000000000,
          formattedParams: '12.0B',
          estimatedDiskBytes: 7200000000,
          quantizationHint: '4-bit',
          pipelineTag: 'image-text-to-text',
          tags: <String>['safetensors', 'gemma4', '12b', 'vision'],
          lastModified: '2026-09-22T09:00:00.000Z',
          isPinnedOfficial: false,
          compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
          compatibilityDetail: 'Compatible (4-bit SafeTensors)',
        ),
        HubModelSummaryDto(
          repoId: 'microsoft/Phi-4-mini-instruct',
          author: 'microsoft',
          modelName: 'Phi-4-mini-instruct',
          downloads: 280000,
          likes: 690,
          trendingScore: 76.5,
          parameterCount: 3800000000,
          formattedParams: '3.8B',
          estimatedDiskBytes: 2380000000,
          quantizationHint: '4-bit',
          pipelineTag: 'text-generation',
          tags: <String>['safetensors', 'phi-4', '4b'],
          lastModified: '2026-09-14T15:30:00.000Z',
          isPinnedOfficial: false,
          compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
          compatibilityDetail: 'Compatible (4-bit SafeTensors)',
        ),
        HubModelSummaryDto(
          repoId: 'Qwen/Qwen3-0.6B',
          author: 'Qwen',
          modelName: 'Qwen3-0.6B',
          downloads: 185000,
          likes: 410,
          trendingScore: 64.0,
          parameterCount: 600000000,
          formattedParams: '600M',
          estimatedDiskBytes: 420000000,
          quantizationHint: '4-bit',
          pipelineTag: 'text-generation',
          tags: <String>['safetensors', 'qwen3', '0.6b'],
          lastModified: '2026-09-12T10:00:00.000Z',
          isPinnedOfficial: false,
          compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
          compatibilityDetail: 'Compatible (4-bit SafeTensors)',
        ),
      ];

  static List<HubModelSummaryDto> buildDefaultHubCatalog() {
    final List<HubModelSummaryDto> results = _baseCuratedHubEntries();

    for (var i = 0; i < KnownHubAliases.all.length; i++) {
      final KnownHubAlias alias = KnownHubAliases.all[i];
      if (results
          .any((m) => m.repoId.toLowerCase() == alias.repo.toLowerCase())) {
        continue;
      }
      final int slashIdx = alias.repo.indexOf('/');
      final int params = inferAliasParams(alias.alias);
      results.add(HubModelSummaryDto(
        repoId: alias.repo,
        author: slashIdx >= 0 ? alias.repo.substring(0, slashIdx) : alias.alias,
        modelName:
            slashIdx >= 0 ? alias.repo.substring(slashIdx + 1) : alias.repo,
        downloads: 150000 + (KnownHubAliases.all.length - i) * 25000,
        likes: 500 + (KnownHubAliases.all.length - i) * 60,
        trendingScore: 72.0 + (KnownHubAliases.all.length - i) * 3.2,
        parameterCount: params,
        formattedParams: '${(params / 1000000000.0).toStringAsFixed(1)}B',
        estimatedDiskBytes: (params * 0.62).round(),
        quantizationHint: '4-bit',
        pipelineTag: 'text-generation',
        tags: <String>['safetensors', 'official', alias.alias],
        lastModified: '2026-09-20T00:00:00.000Z',
        isPinnedOfficial: true,
        compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
        compatibilityDetail: 'Verified Official (4-bit SafeTensors)',
      ));
    }
    return results;
  }

  static int inferAliasParams(String alias) {
    final m =
        RegExp(r'(\d+(?:\.\d+)?)b', caseSensitive: false).firstMatch(alias);
    final val = m != null ? double.tryParse(m.group(1) ?? '') : null;
    return val != null ? (val * 1000000000).round() : 4000000000;
  }
}
