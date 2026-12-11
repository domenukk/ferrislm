import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/conversation_dialogs_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../rust/api/mirror/ids.dart' as rust_ids;
import '../../../rust/api/mirror/models.dart';
import '../models/conversation_item.dart';
import 'widgets/conversation_details_header_card.dart';
import 'widgets/conversation_details_subagents_section.dart';
import 'widgets/conversation_details_telemetry_sections.dart';

export 'widgets/conversation_details_header_card.dart';
export 'widgets/conversation_details_subagents_section.dart';
export 'widgets/conversation_details_telemetry_sections.dart';
export 'widgets/conversation_details_widgets.dart';

/// Modal dialog presenting deep trajectory telemetry, token metrics,
/// decoding performance, and child subagent details from the Rust backend.
class ConversationDetailsDialog extends StatefulWidget {
  final String conversationId;
  final ConversationDetailsModel? initialDetails;
  final ConversationItem? fallbackConversation;

  const ConversationDetailsDialog({
    super.key,
    required this.conversationId,
    this.initialDetails,
    this.fallbackConversation,
  });

  /// Displays the conversation details dialog via [`ModalGate`].
  static Future<void> show(
    BuildContext context,
    String conversationId, {
    ConversationDetailsModel? initialDetails,
    ConversationItem? fallbackConversation,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) => ConversationDetailsDialog(
        conversationId: conversationId,
        initialDetails: initialDetails,
        fallbackConversation: fallbackConversation,
      ),
    );
  }

  @override
  State<ConversationDetailsDialog> createState() =>
      _ConversationDetailsDialogState();
}

class _ConversationDetailsDialogState extends State<ConversationDetailsDialog> {
  static const String _headerCloseButtonKey =
      'conversation_details_header_close_button';
  static const String _fallbackTitle = 'Conversation Details';
  static const String _uninitializedBridgeSubstring =
      'flutter_rust_bridge has not been initialized';

  bool _isLoading = true;
  String? _errorMessage;
  ConversationDetailsModel? _details;

  @override
  void initState() {
    super.initState();
    if (widget.initialDetails != null) {
      _details = widget.initialDetails;
      _isLoading = false;
      return;
    }
    _loadDetails();
  }

  static const String _webUnavailableSubstring = 'unavailable on Web';
  static const String _rustLibNotInitializedSubstring =
      'RustLib is not initialized';

  Future<ConversationDetailsModel?> _tryBuildDetailsFromBackend() async {
    final BackendService backend;
    try {
      backend = ProviderScope.containerOf(
        context,
        listen: false,
      ).read(backendServiceProvider);
    } on StateError catch (err) {
      debugPrint(
        '[ConversationDetailsDialog] ProviderScope unavailable: $err',
      );
      return null;
    }
    try {
      ConversationSummary? summary;
      try {
        summary = await backend.getConversation(widget.conversationId);
      } on Object catch (err) {
        debugPrint(
          '[ConversationDetailsDialog] getConversation fallback: $err',
        );
        final List<ConversationSummary> all = await backend.listConversations(
          rust_ids.Page(offset: BigInt.zero, limit: BigInt.from(100)),
        );
        summary = all
            .where(
                (ConversationSummary c) => c.id.field0 == widget.conversationId)
            .firstOrNull;
      }
      TrajectoryPage? page;
      try {
        page = await backend.loadMessagesPage(
          widget.conversationId,
          limit: 200,
        );
      } on Object catch (err) {
        debugPrint(
          '[ConversationDetailsDialog] loadMessagesPage fallback: $err',
        );
        page = null;
      }
      if (summary == null && page == null) {
        return null;
      }
      final List<TrajectoryMessage> messages =
          page?.messages ?? const <TrajectoryMessage>[];
      int promptTokens = 0;
      int completionTokens = 0;
      int toolCalls = 0;
      double totalDecodeTokS = 0.0;
      int decodeSamples = 0;
      double totalTtftMs = 0.0;
      int ttftSamples = 0;
      double durationMs = 0.0;
      for (final TrajectoryMessage m in messages) {
        if (m.role == Role.user) {
          promptTokens += m.stats?.promptTokens ?? m.effectiveTokens;
        } else if (m.role == Role.assistant) {
          completionTokens += m.stats?.tokensGenerated ??
              m.completionTokenCount ??
              m.effectiveTokens;
          if (m.stats != null) {
            promptTokens += m.stats!.promptTokens;
            toolCalls += m.stats!.toolCallCount;
            if (m.stats!.decodeTokS > 0) {
              totalDecodeTokS += m.stats!.decodeTokS;
              decodeSamples++;
            }
            if (m.stats!.ttftMs > 0) {
              totalTtftMs += m.stats!.ttftMs;
              ttftSamples++;
            }
            durationMs += m.stats!.totalDurationMs;
          }
        }
        for (final ContentPart part in m.content) {
          toolCalls += part.maybeWhen(
            toolCall: (_, __, ___) => 1,
            orElse: () => 0,
          );
        }
      }
      final ConversationItem? fallback = widget.fallbackConversation;
      final int resolvedPrompt =
          promptTokens > 0 ? promptTokens : (fallback?.totalPromptTokens ?? 0);
      final int resolvedCompletion = completionTokens > 0
          ? completionTokens
          : (fallback?.totalCompletionTokens ?? 0);
      final int resolvedTokPerSec = decodeSamples > 0
          ? (totalDecodeTokS / decodeSamples).round()
          : (fallback?.tokensPerSecond ?? 0);
      final int resolvedTtft = ttftSamples > 0
          ? (totalTtftMs / ttftSamples).round()
          : (fallback?.ttftMs ?? 0);
      final double resolvedDuration = durationMs > 0
          ? durationMs
          : (resolvedTokPerSec > 0 && resolvedCompletion > 0
              ? (resolvedCompletion * 1000.0 / resolvedTokPerSec)
              : 0.0);
      final String? lastReadMsgId = fallback?.lastReadMessageId ??
          (messages.isNotEmpty ? messages.last.id.field0 : null);
      List<ConversationSubagentDetailModel> subagents =
          const <ConversationSubagentDetailModel>[];
      try {
        final List<RunSnapshot> runs = await backend.getRuns();
        subagents = runs
            .map(
              (RunSnapshot r) => ConversationSubagentDetailModel(
                runId: r.id.field0,
                role: r.spec.priority.name,
                status: switch (r.status) {
                  RunStatus_Queued() => 'queued',
                  RunStatus_Running() => 'running',
                  RunStatus_Yielded() => 'yielded',
                  RunStatus_Suspended() => 'suspended',
                  RunStatus_Completed() => 'completed',
                  RunStatus_Stopped() => 'stopped',
                  RunStatus_Failed() => 'failed',
                },
                model: r.spec.model.model,
                tokensGenerated: r.completionTokens,
              ),
            )
            .toList(growable: false);
      } on Object catch (err) {
        debugPrint(
          '[ConversationDetailsDialog] getRuns fallback: $err',
        );
        subagents = const <ConversationSubagentDetailModel>[];
      }
      return ConversationDetailsModel(
        id: summary?.id.field0 ?? widget.conversationId,
        title: summary?.title ?? fallback?.title ?? _fallbackTitle,
        preset: summary?.preset.field0 ??
            fallback?.preset ??
            ConversationOverviewConstants.defaultPresetId,
        activeBranch: summary?.activeBranch.field0 ??
            fallback?.activeBranch ??
            ConversationOverviewConstants.defaultDetailsBranchId,
        messageCount: page?.totalMessages.toInt() ??
            summary?.messageCount.toInt() ??
            fallback?.messageCount ??
            messages.length,
        promptTokens: resolvedPrompt,
        completionTokens: resolvedCompletion,
        tokensPerSecond: resolvedTokPerSec,
        ttftMs: resolvedTtft,
        durationMs: resolvedDuration,
        toolCalls: toolCalls,
        lastReadMessageId: lastReadMsgId,
        unreadTurnCount: fallback?.unreadTurnCount ?? 0,
        subagents: subagents,
      );
    } on Object catch (err, st) {
      debugPrint(
        '[ConversationDetailsDialog] _tryBuildDetailsFromBackend failed: $err\n$st',
      );
      return null;
    }
  }

  Future<void> _loadDetails() async {
    try {
      final rawDetails = await TurnControlAndHandoffFfiBridge.instance
          .getConversationDetails(widget.conversationId);
      final parsed = ConversationDetailsModel.fromJson(
        rawDetails,
        fallbackId: widget.conversationId,
      );
      if (mounted) {
        setState(() {
          _details = parsed;
          _isLoading = false;
        });
      }
    } catch (e) {
      if (!mounted) {
        return;
      }
      final String errStr = e.toString();
      final bool isBridgeUnavailable = kIsWeb ||
          e is UnsupportedError ||
          e is StateError ||
          errStr.contains(_uninitializedBridgeSubstring) ||
          errStr.contains(_webUnavailableSubstring) ||
          errStr.contains(_rustLibNotInitializedSubstring);
      if (isBridgeUnavailable) {
        final ConversationDetailsModel? backendDetails =
            await _tryBuildDetailsFromBackend();
        if (!mounted) {
          return;
        }
        setState(() {
          _details = backendDetails ??
              (widget.fallbackConversation != null
                  ? ConversationDetailsModel.fromConversationItem(
                      widget.fallbackConversation!,
                    )
                  : ConversationDetailsModel.fromJson(
                      const <String, dynamic>{
                        ConversationOverviewConstants.keyTitle: _fallbackTitle,
                      },
                      fallbackId: widget.conversationId,
                    ));
          _isLoading = false;
        });
        return;
      }
      setState(() {
        _errorMessage = errStr;
        _isLoading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact = MediaQuery.sizeOf(context).width <
        ConversationDialogsConstants.detailsCompactBreakpoint;

    return AlertDialog(
      key: const Key(ConversationDialogsConstants.detailsDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? ConversationDialogsConstants.detailsInsetHorizontalCompact
            : ConversationDialogsConstants.detailsInsetHorizontalDesktop,
        vertical: ConversationDialogsConstants.detailsInsetVertical,
      ),
      titlePadding: const EdgeInsets.fromLTRB(
        ConversationDialogsConstants.detailsTitlePaddingLeft,
        ConversationDialogsConstants.detailsTitlePaddingTop,
        ConversationDialogsConstants.detailsTitlePaddingRight,
        ConversationDialogsConstants.detailsTitlePaddingBottom,
      ),
      contentPadding: const EdgeInsets.symmetric(
        horizontal:
            ConversationDialogsConstants.detailsContentPaddingHorizontal,
        vertical: ConversationDialogsConstants.detailsContentPaddingVertical,
      ),
      actionsPadding: const EdgeInsets.fromLTRB(
        ConversationDialogsConstants.detailsActionsPaddingHorizontal,
        ConversationDialogsConstants.detailsActionsPaddingTop,
        ConversationDialogsConstants.detailsActionsPaddingHorizontal,
        ConversationDialogsConstants.detailsActionsPaddingBottom,
      ),
      title: Row(
        children: <Widget>[
          Icon(
            Icons.analytics_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              ConversationDialogsConstants.detailsTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          IconButton(
            key: const Key(_headerCloseButtonKey),
            icon: const Icon(
              Icons.close,
              size: ConversationDialogsConstants.detailsCloseIconSize,
            ),
            tooltip: ConversationDialogsConstants.closeTooltip,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: isCompact
            ? double.maxFinite
            : ConversationDialogsConstants.detailsDesktopMaxWidth,
        child: _buildBody(theme, isCompact),
      ),
      actions: <Widget>[
        FilledButton.tonal(
          key: const Key(ConversationDialogsConstants.detailsCloseButtonKey),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(ConversationDialogsConstants.closeLabel),
        ),
      ],
    );
  }

  Widget _buildBody(ThemeData theme, bool isCompact) {
    if (_isLoading) {
      return const Padding(
        padding: EdgeInsets.symmetric(
          vertical: ConversationDialogsConstants.detailsLoadingVerticalPadding,
        ),
        child: Center(
          key: Key(ConversationDialogsConstants.detailsLoadingKey),
          child: CircularProgressIndicator(),
        ),
      );
    }

    if (_errorMessage != null) {
      return Padding(
        key: const Key(ConversationDialogsConstants.detailsErrorKey),
        padding: const EdgeInsets.symmetric(
          vertical: ConversationDialogsConstants.detailsErrorVerticalPadding,
        ),
        child: Center(
          child: Text(
            ConversationDialogsConstants.formatLoadError(_errorMessage!),
            style: TextStyle(color: theme.colorScheme.error),
          ),
        ),
      );
    }

    final ConversationDetailsModel details = _details ??
        ConversationDetailsModel.fromJson(
          const <String, dynamic>{},
          fallbackId: widget.conversationId,
        );

    return SingleChildScrollView(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          ConversationDetailsHeaderCard(details: details),
          const SizedBox(
            height: ConversationDialogsConstants.detailsSectionSpacing,
          ),
          ConversationDetailsTokenSection(details: details),
          const SizedBox(
            height: ConversationDialogsConstants.detailsSectionSpacing,
          ),
          ConversationDetailsPerformanceSection(
            details: details,
            isCompact: isCompact,
          ),
          const SizedBox(
            height: ConversationDialogsConstants.detailsSectionSpacing,
          ),
          ConversationDetailsReadStateSection(details: details),
          const SizedBox(
            height: ConversationDialogsConstants.detailsSectionSpacing,
          ),
          ConversationDetailsSubagentsSection(subagents: details.subagents),
        ],
      ),
    );
  }
}
