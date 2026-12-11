import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_provider.dart';
import '../../chat/widgets/open_question_card.dart';
import 'approval_bar.dart';

/// Maximum vertical height of the docked [`ComposerActionDeck`] (`L107.C.1`).
const double kComposerActionDeckMaxHeight = LayoutConstants.actionDeckMaxHeight;

/// Unified single-slot decision deck docked directly above `ChatComposer` (`L107.C.1`).
///
/// Replaces scattered `ApprovalBar` / `OpenQuestionCard` / `PermissionApprovalPopup.show`
/// modal dialogs with a single bounded (`maxHeight: 220 px`) surface featuring:
/// - `◀ 1 of N Pending Decisions ▶` pager header
/// - `[Approve All Similar (N)]` one-click batch resolution for repeated tool calls
/// - Inline collapsible `Granular Scopes` drawer (`0` `Dialog` routes pushed)
class ComposerActionDeck extends ConsumerStatefulWidget {
  final List<PendingUserDecision>? decisions;
  final void Function(String approvalId, ApprovalDecision decision)?
      onApprovalDecision;
  final void Function(String toolName)? onApproveAllSimilar;
  final void Function(UserQuestionAnswerPayload answer)? onQuestionAnswered;

  const ComposerActionDeck({
    super.key,
    this.decisions,
    this.onApprovalDecision,
    this.onApproveAllSimilar,
    this.onQuestionAnswered,
  });

  @override
  ConsumerState<ComposerActionDeck> createState() => _ComposerActionDeckState();
}

class _ComposerActionDeckState extends ConsumerState<ComposerActionDeck> {
  int _currentIndex = 0;

  List<PendingUserDecision> _effectiveDecisions() {
    if (widget.decisions != null) {
      return widget.decisions!;
    }
    return ref.watch(
      chatProvider.select((s) => s.effectiveDecisionQueue),
    );
  }

  void _handleApprovalDecision(String approvalId, ApprovalDecision decision) {
    if (widget.onApprovalDecision != null) {
      widget.onApprovalDecision!(approvalId, decision);
    } else {
      ref
          .read(chatProvider.notifier)
          .respondToApproval(decision, approvalId: approvalId);
    }
  }

  void _handleApproveAllSimilar(String toolName) {
    if (widget.onApproveAllSimilar != null) {
      widget.onApproveAllSimilar!(toolName);
    } else {
      ref.read(chatProvider.notifier).approveAllSimilar(toolName);
    }
  }

  void _handleQuestionAnswered(UserQuestionAnswerPayload answer) {
    if (widget.onQuestionAnswered != null) {
      widget.onQuestionAnswered!(answer);
    } else {
      ref.read(chatProvider.notifier).respondToQuestionStructured(answer);
    }
  }

  int _similarApprovalCount(
    List<PendingUserDecision> list,
    String toolName,
  ) {
    final norm = toolName.trim().toLowerCase();
    return list
        .whereType<PendingApprovalDecision>()
        .where((d) => d.request.toolName.trim().toLowerCase() == norm)
        .length;
  }

  @override
  Widget build(BuildContext context) {
    final list = _effectiveDecisions();
    if (list.isEmpty) {
      return const SizedBox.shrink();
    }
    final theme = Theme.of(context);
    final total = list.length;
    final safeIndex = _currentIndex.clamp(0, total - 1);
    final active = list[safeIndex];

    final bool isCompactWidth =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final double effectiveMaxHeight = isCompactWidth
        ? LayoutConstants.actionDeckCompactMaxHeight
        : LayoutConstants.actionDeckMaxHeight;

    return Semantics(
      container: true,
      liveRegion: true,
      child: ConstrainedBox(
        key: const Key(ComposerAndCardActionConstants.composerActionDeckKey),
        constraints: BoxConstraints(
          maxHeight: effectiveMaxHeight,
        ),
        child: Container(
          margin: EdgeInsets.symmetric(
            horizontal: isCompactWidth
                ? LayoutConstants.spacingSmall
                : LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingTiny,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              if (total > 1)
                _buildPagerHeader(theme, list, safeIndex, total, active),
              Flexible(
                child: switch (active) {
                  // The approval bar bounds and scrolls its own payload preview. Wrapping it in a
                  // second scroll view would let the inner preview swallow every drag and leave
                  // the Allow / Deny buttons clipped below the deck with no way to reach them.
                  PendingApprovalDecision() => Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: LayoutConstants.spacingMedium,
                        vertical: LayoutConstants.spacingSmall,
                      ),
                      child: _buildActiveDecisionBody(list, active),
                    ),
                  PendingQuestionDecision() => SingleChildScrollView(
                      padding:
                          const EdgeInsets.all(LayoutConstants.spacingSmall),
                      child: _buildActiveDecisionBody(list, active),
                    ),
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildPagerHeader(
    ThemeData theme,
    List<PendingUserDecision> list,
    int safeIndex,
    int total,
    PendingUserDecision active,
  ) {
    final similarCount = switch (active) {
      PendingApprovalDecision(:final request) =>
        _similarApprovalCount(list, request.toolName),
      PendingQuestionDecision() => 0,
    };

    return Container(
      key:
          const Key(ComposerAndCardActionConstants.composerActionDeckHeaderKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.actionDeckHeaderAlpha,
        ),
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool isCompact =
              constraints.maxWidth < LayoutConstants.actionDeckPagerBreakpoint;
          return Row(
            children: <Widget>[
              IconButton(
                key: const Key(ComposerAndCardActionConstants
                    .composerActionDeckPrevButtonKey),
                visualDensity: VisualDensity.compact,
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(
                  minWidth: LayoutConstants.iconButtonCompactDimension,
                  minHeight: LayoutConstants.iconButtonCompactDimension,
                ),
                icon: const Icon(Icons.chevron_left_rounded, size: 18),
                tooltip: ComposerAndCardActionConstants
                    .previousPendingDecisionTooltip,
                onPressed: safeIndex > 0
                    ? () => setState(() => _currentIndex = safeIndex - 1)
                    : null,
              ),
              Flexible(
                child: Text(
                  isCompact
                      ? '${safeIndex + 1} / $total ${ComposerAndCardActionConstants.pendingCompactSuffix}'
                      : '${safeIndex + 1} of $total ${ComposerAndCardActionConstants.pendingDecisionsSuffix}',
                  key: const Key(ComposerAndCardActionConstants
                      .composerActionDeckPagerLabelKey),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
              IconButton(
                key: const Key(ComposerAndCardActionConstants
                    .composerActionDeckNextButtonKey),
                visualDensity: VisualDensity.compact,
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(
                  minWidth: LayoutConstants.iconButtonCompactDimension,
                  minHeight: LayoutConstants.iconButtonCompactDimension,
                ),
                icon: const Icon(Icons.chevron_right_rounded, size: 18),
                tooltip:
                    ComposerAndCardActionConstants.nextPendingDecisionTooltip,
                onPressed: safeIndex < total - 1
                    ? () => setState(() => _currentIndex = safeIndex + 1)
                    : null,
              ),
              if (active is PendingApprovalDecision && similarCount > 1)
                Flexible(
                  child: Align(
                    alignment: Alignment.centerRight,
                    child: TextButton.icon(
                      key: const Key(
                        ComposerAndCardActionConstants
                            .composerActionDeckApproveAllSimilarKey,
                      ),
                      style: TextButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(
                          horizontal: LayoutConstants.iconButtonSmallPadding,
                          vertical: 2,
                        ),
                      ),
                      icon: const Icon(Icons.done_all_rounded, size: 15),
                      label: Text(
                        isCompact
                            ? '${ComposerAndCardActionConstants.approveAllSimilarCompactPrefix}$similarCount${ComposerAndCardActionConstants.closeParen}'
                            : '${ComposerAndCardActionConstants.approveAllSimilarPrefix}$similarCount${ComposerAndCardActionConstants.closeParen}',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontFeatures: <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                      onPressed: () =>
                          _handleApproveAllSimilar(active.request.toolName),
                    ),
                  ),
                ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildActiveDecisionBody(
    List<PendingUserDecision> list,
    PendingUserDecision active,
  ) {
    return switch (active) {
      PendingApprovalDecision(:final request) => ApprovalBar(
          key: ValueKey<String>('deck_approval_${request.id}'),
          request: request,
          similarCount: 0,
          embeddedInDeck: true,
          onDecision: (decision) =>
              _handleApprovalDecision(request.id, decision),
        ),
      PendingQuestionDecision(:final question) => OpenQuestionCard(
          key: ValueKey<String>('deck_question_${question.questionId}'),
          question: question,
          onStructuredResolved: _handleQuestionAnswered,
          onResolved: (_, __, ___, ____) {},
        ),
    };
  }
}
