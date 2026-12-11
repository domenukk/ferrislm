import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/diagnostics.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_session_restore.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../models/attachment_item.dart';
import '../models/context_budget.dart';
import 'composer_provider.dart';

/// State notifier holding user-tunable compaction parameters for the Context Deep-Dive & Compaction Studio.
class ContextCompactionConfigNotifier
    extends StateNotifier<ContextCompactionConfig> {
  final ValueChanged<ContextCompactionConfig>? _onPersist;

  ContextCompactionConfigNotifier({
    ValueChanged<ContextCompactionConfig>? onPersist,
  })  : _onPersist = onPersist,
        super(const ContextCompactionConfig());

  void _updateAndPersist(ContextCompactionConfig next) {
    state = next;
    _onPersist?.call(next);
  }

  /// Restores [ContextCompactionConfig] from a persisted JSON map without re-emitting a write.
  void restoreFromJsonMap(Map<String, Object?> raw) {
    state = ContextCompactionConfig.fromJson(raw);
  }

  void setAutoCompactTriggerPct(int pct) {
    _updateAndPersist(
        state.copyWith(autoCompactTriggerPct: pct.clamp(50, 100)));
  }

  void setPreservedRecentTurns(int turns) {
    _updateAndPersist(state.copyWith(preservedRecentTurns: turns.clamp(0, 20)));
  }

  void setMinElidedToolResultBytes(int bytes) {
    _updateAndPersist(
      state.copyWith(minElidedToolResultBytes: bytes.clamp(16, 16384)),
    );
  }

  void setStripHistoricalReasoning(bool enabled) {
    _updateAndPersist(state.copyWith(stripHistoricalReasoning: enabled));
  }

  void setElideUnbookmarkedToolResults(bool enabled) {
    _updateAndPersist(state.copyWith(elideUnbookmarkedToolResults: enabled));
  }

  void setPreserveSalientUserPrompts(bool enabled) {
    _updateAndPersist(state.copyWith(preserveSalientUserPrompts: enabled));
  }
}

/// Provider for interactive fine-tuning of context compression parameters.
final contextCompactionConfigProvider = StateNotifierProvider<
    ContextCompactionConfigNotifier, ContextCompactionConfig>((ref) {
  return ContextCompactionConfigNotifier(
    onPersist: (ContextCompactionConfig cfg) {
      unawaited(() async {
        try {
          final backend = ref.read(backendServiceProvider);
          final String patchJson = jsonEncode(<String, Object?>{
            'compactionConfig': cfg.toJson(),
          });
          await ChatSessionLifecycleHelpers.patchSessionState(
            backend,
            (SessionState? existing) => SessionState(
              activeConversationId: existing?.activeConversationId,
              scrollAnchor: existing?.scrollAnchor,
              composerDraft: existing?.composerDraft ?? '',
              backlog: existing?.backlog ?? const <String>[],
              modelOverride: existing?.modelOverride,
              sessionModeOverride: existing?.sessionModeOverride,
              workbenchLayout: DesktopLayoutState.mergeLayoutJsonWithExisting(
                patchJson,
                existing?.workbenchLayout,
              ),
              inFlight: existing?.inFlight,
            ),
          );
        } on Object catch (err) {
          debugPrint('[ContextCompactionConfig] persistence skipped: $err');
        }
      }());
    },
  );
});

/// Projects [backendCapsProvider] onto the sealed [ContextBudget] tri-state,
/// including the `t = 0` baseline (`Zone 0` System Prompt + Tool Schemas + Skills + `Zone 1a` Workspace/Memory).
///
/// Both the desktop status bar and the composer budget bar read this provider so neither
/// renders `0%` when system prompt, tools, and skills are mounted, nor invents a limit while loading.
const int _defaultCloudContextWindowTokens = 131072;

int _resolveEffectiveContextWindow(
  int backendMaxTokens,
  String? selectedModelOverride,
  UnifiedTierCatalogueState tierState,
) {
  final String? selected = selectedModelOverride?.trim();
  if (selected != null && selected.isNotEmpty) {
    final int? explicit = tierState.modelContextLengths[selected];
    if (explicit != null && explicit > 0) {
      return explicit;
    }
    if (tierState.cloudCatalogueModels.containsKey(selected) ||
        selected.startsWith('cloud:')) {
      return backendMaxTokens > _defaultCloudContextWindowTokens
          ? backendMaxTokens
          : _defaultCloudContextWindowTokens;
    }
  }
  return backendMaxTokens;
}

final contextBudgetProvider = Provider<ContextBudget>((ref) {
  final List<AttachmentItem> attachments = ref.watch(
    composerProvider.select((s) => s.attachments),
  );
  final String? selectedModelOverride = ref.watch(
    composerProvider.select((s) => s.selectedModelOverride),
  );
  final UnifiedTierCatalogueState tierState =
      ref.watch(unifiedTierCatalogueProvider);
  int attachmentsTokens = 0;
  int attachmentsBytes = 0;
  for (final AttachmentItem att in attachments) {
    attachmentsTokens += att.measuredTokens ?? ((att.sizeBytes + 3) ~/ 4);
    attachmentsBytes += att.sizeBytes;
  }

  return switch (ref.watch(backendCapsProvider)) {
    AsyncData(:final value) => (() {
        final int effectiveMaxTokens = _resolveEffectiveContextWindow(
          value.maxContextLength.toInt(),
          selectedModelOverride,
          tierState,
        );
        return effectiveMaxTokens > 0
            ? ContextBudgetKnown(
                maxTokens: effectiveMaxTokens,
                baseline: switch (tryInspectContextReportSync(
                  maxContextTokens: effectiveMaxTokens,
                  supportsTools: value.supportsTools,
                )) {
                  final Map<String, dynamic> reportJson =>
                    BaselineContextBreakdown.fromInspectorReportJson(
                      reportJson,
                      attachmentsTokens: attachmentsTokens,
                      attachmentsBytes: attachmentsBytes,
                    ),
                  null => BaselineContextBreakdown(
                      attachmentsTokens: attachmentsTokens,
                      attachmentsBytes: attachmentsBytes,
                    ),
                },
              )
            : const ContextBudgetUnavailable(
                reason: 'context: model not attached',
              );
      })(),
    AsyncError(:final error) => ContextBudgetUnavailable(
        reason: error.toString(),
      ),
    // Riverpod 2.x `AsyncValue` is not a Dart `sealed` class; the remaining case is
    // `AsyncLoading`, including a refresh that still carries a previous value.
    _ => const ContextBudgetLoading(),
  };
});
