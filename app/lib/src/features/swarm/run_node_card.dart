import 'dart:async';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

import '../../core/notifications/modal_gate.dart';
import 'child_focus_view.dart';
import 'swarm_models.dart';

/// Prompts the operator for a concrete steering instruction for [runId].
Future<String?> showSwarmSteerNoteDialog(
  BuildContext context, {
  required String runId,
  String? role,
}) {
  return ModalGate.show<String>(
    context: context,
    builder: (_) => _SwarmSteerNoteDialog(runId: runId, role: role),
  );
}

class _SwarmSteerNoteDialog extends StatefulWidget {
  final String runId;
  final String? role;

  const _SwarmSteerNoteDialog({required this.runId, this.role});

  @override
  State<_SwarmSteerNoteDialog> createState() => _SwarmSteerNoteDialogState();
}

class _SwarmSteerNoteDialogState extends State<_SwarmSteerNoteDialog> {
  final TextEditingController _controller = TextEditingController();

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _submit() {
    final String trimmed = _controller.text.trim();
    if (trimmed.isEmpty) return;
    Navigator.of(context).pop(trimmed);
  }

  @override
  Widget build(BuildContext context) {
    final String heading =
        (widget.role != null && widget.role!.trim().isNotEmpty)
            ? '${SwarmConstants.steerDialogTitle}: ${widget.role}'
            : SwarmConstants.steerDialogTitle;
    return AlertDialog(
      key: const Key(SwarmConstants.steerDialogKey),
      title: Text(heading, maxLines: 2, overflow: TextOverflow.ellipsis),
      content: TextField(
        key: const Key(SwarmConstants.steerDialogFieldKey),
        controller: _controller,
        autofocus: true,
        maxLines: 3,
        minLines: 1,
        textInputAction: TextInputAction.send,
        decoration: const InputDecoration(
          labelText: StudioAndAttachmentStrings.steerInstructionLabel,
          hintText: StringConstants.steerHintText,
        ),
        onSubmitted: (_) => _submit(),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        ValueListenableBuilder<TextEditingValue>(
          valueListenable: _controller,
          builder: (BuildContext context, TextEditingValue value, _) {
            final bool canSend = value.text.trim().isNotEmpty;
            return FilledButton(
              key: const Key(SwarmConstants.steerDialogSubmitKey),
              onPressed: canSend ? _submit : null,
              child: const Text(SwarmConstants.sendSteerLabel),
            );
          },
        ),
      ],
    );
  }
}

/// Single node card in the Swarm Run Tree hierarchy.
class RunNodeCard extends StatelessWidget {
  final RunNodeModel node;
  final int depth;
  final bool flat;
  final void Function(String runId)? onPause;
  final void Function(String runId) onCancel;
  final void Function(String runId) onSteer;
  final void Function(String runId, String note)? onSteerWithNote;
  final void Function(RunNodeModel node)? onTakeOver;
  final void Function(String runId)? onFocus;
  final Future<void> Function(BuildContext context, RunNodeModel node)
      onOpenBudgetDialog;
  final Widget Function(BuildContext context, RunNodeModel child, int depth)
      childNodeBuilder;

  const RunNodeCard({
    super.key,
    required this.node,
    required this.depth,
    this.flat = false,
    this.onPause,
    required this.onCancel,
    required this.onSteer,
    this.onSteerWithNote,
    this.onTakeOver,
    this.onFocus,
    required this.onOpenBudgetDialog,
    required this.childNodeBuilder,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints outerConstraints) {
        final bool isCompact = outerConstraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        final double leftIndent = (flat || depth == 0)
            ? 0.0
            : (isCompact
                ? SwarmConstants.compactIndent
                : SwarmConstants.indentStep);

        return Padding(
          padding: EdgeInsets.only(
            left: leftIndent,
            bottom: isCompact ? 4.0 : 8.0,
          ),
          child: Card(
            margin: EdgeInsets.symmetric(vertical: isCompact ? 2.0 : 4.0),
            child: Padding(
              padding: EdgeInsets.all(isCompact ? 6.0 : 8.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  LayoutBuilder(
                    builder:
                        (BuildContext context, BoxConstraints constraints) =>
                            RunNodeHeader(
                      node: node,
                      constraints: constraints,
                      isCompact: isCompact,
                    ),
                  ),
                  const SizedBox(height: LayoutConstants.spacingTiny),
                  Text(
                    SwarmConstants.formatTokensAndTools(
                      tokensUsed: node.tokensUsed,
                      tokenBudget: node.tokenBudget,
                      toolCallsUsed: node.toolCallsUsed,
                      toolCallBudget: node.toolCallBudget,
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                  if (node.latestActivitySnippet.isNotEmpty) ...<Widget>[
                    const SizedBox(height: 4.0),
                    Text(
                      node.latestActivitySnippet,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                        fontSize: SwarmConstants.snippetFontSize,
                      ),
                    ),
                  ],
                  if (node.tokenBudget != null && node.tokenBudget! > 0)
                    RunNodeProgressBar(
                      tokensUsed: node.tokensUsed,
                      tokenBudget: node.tokenBudget!,
                      state: node.state,
                    ),
                  LayoutBuilder(
                    builder:
                        (BuildContext context, BoxConstraints constraints) =>
                            RunNodeActionButtons(
                      node: node,
                      isCompact: isCompact,
                      constraints: constraints,
                      onPause: onPause,
                      onCancel: onCancel,
                      onSteer: onSteer,
                      onSteerWithNote: onSteerWithNote,
                      onTakeOver: onTakeOver,
                      onFocus: onFocus,
                      onOpenBudgetDialog: onOpenBudgetDialog,
                    ),
                  ),
                  if (!flat)
                    ...node.children.map(
                      (RunNodeModel child) =>
                          childNodeBuilder(context, child, depth + 1),
                    ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Header containing subagent role title, priority badge, and state badge.
class RunNodeHeader extends StatelessWidget {
  final RunNodeModel node;
  final BoxConstraints constraints;
  final bool isCompact;

  const RunNodeHeader({
    super.key,
    required this.node,
    required this.constraints,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool effectiveCompact = isCompact ||
        constraints.maxWidth < LayoutConstants.phoneBreakpoint ||
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final bool useCompactBadgeLabel = effectiveCompact ||
        constraints.maxWidth < SwarmConstants.stackExhaustedBadgesBreakpoint;
    final bool showPriorityBadge = !effectiveCompact ||
        (node.state == RunStateKind.running || node.state == RunStateKind.idle);
    final EdgeInsets badgePadding = effectiveCompact
        ? const EdgeInsets.symmetric(horizontal: 5.0, vertical: 1.5)
        : const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0);
    final Widget priorityBadge = Container(
      padding: badgePadding,
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Text(
        node.priority.label,
        style: const TextStyle(
          fontSize: 10.0,
          fontWeight: FontWeight.w500,
        ),
      ),
    );
    final (Color badgeBg, Color badgeFg) = _resolveStateColors(theme);
    final Widget stateBadge = Container(
      padding: badgePadding,
      decoration: BoxDecoration(
        color: badgeBg,
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Text(
        useCompactBadgeLabel ? node.state.compactLabel : node.state.label,
        style: TextStyle(
          fontSize: 10.0,
          fontWeight: FontWeight.w600,
          color: badgeFg,
        ),
      ),
    );
    final Widget roleTitle = FittedBox(
      fit: BoxFit.scaleDown,
      alignment: Alignment.centerLeft,
      child: Text(
        node.role,
        style: TextStyle(
          fontWeight: FontWeight.bold,
          fontSize: effectiveCompact ? 12.5 : null,
        ),
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
      ),
    );
    if (constraints.maxWidth < SwarmConstants.stackBadgesBreakpoint) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          roleTitle,
          const SizedBox(height: 4.0),
          Wrap(
            spacing: 6.0,
            runSpacing: 4.0,
            children: <Widget>[
              if (showPriorityBadge) priorityBadge,
              stateBadge,
            ],
          ),
        ],
      );
    }
    return Row(
      children: <Widget>[
        Expanded(child: roleTitle),
        SizedBox(width: effectiveCompact ? 4.0 : LayoutConstants.spacingSmall),
        if (showPriorityBadge) ...<Widget>[
          priorityBadge,
          SizedBox(width: effectiveCompact ? 4.0 : 6.0),
        ],
        stateBadge,
      ],
    );
  }

  (Color, Color) _resolveStateColors(ThemeData theme) {
    if (node.state.isRunning) {
      return (Colors.green.withValues(alpha: 0.15), Colors.green);
    }
    if (node.state.isError) {
      return (Colors.red.withValues(alpha: 0.15), Colors.red);
    }
    if (node.state.isWarning) {
      return (
        ThemeConstants.budgetAmberColor.withValues(alpha: 0.16),
        ThemeConstants.budgetAmberColor,
      );
    }
    return (
      theme.colorScheme.surfaceContainerHigh,
      theme.colorScheme.onSurfaceVariant,
    );
  }
}

/// Token budget consumption progress bar with color thresholds.
class RunNodeProgressBar extends StatelessWidget {
  final int tokensUsed;
  final int tokenBudget;
  final RunStateKind state;

  const RunNodeProgressBar({
    super.key,
    required this.tokensUsed,
    required this.tokenBudget,
    required this.state,
  });

  @override
  Widget build(BuildContext context) {
    if (tokenBudget <= 0) return const SizedBox.shrink();
    final double ratio = (tokensUsed / tokenBudget).clamp(0.0, 1.0);
    final Color progressColor =
        (state == RunStateKind.suspendedBudgetExhausted || ratio >= 1.0)
            ? Colors.red
            : ratio >= 0.8
                ? ThemeConstants.budgetAmberColor
                : Theme.of(context).colorScheme.primary;

    return Padding(
      padding: const EdgeInsets.only(top: 4.0),
      child: Semantics(
        label: SwarmConstants.subagentTokenConsumptionLabel,
        value: SwarmConstants.formatTokenConsumptionValue(
          ratio: ratio,
          tokensUsed: tokensUsed,
          tokenBudget: tokenBudget,
        ),
        child: LinearProgressIndicator(
          value: ratio,
          valueColor: AlwaysStoppedAnimation<Color>(progressColor),
          backgroundColor:
              Theme.of(context).colorScheme.surfaceContainerHighest,
        ),
      ),
    );
  }
}

/// Action buttons for a node in the swarm tree (Pause, Cancel, Steer, Grant Budget, Focus).
class RunNodeActionButtons extends StatelessWidget {
  final RunNodeModel node;
  final bool isCompact;
  final BoxConstraints constraints;
  final void Function(String runId)? onPause;
  final void Function(String runId) onCancel;
  final void Function(String runId) onSteer;
  final void Function(String runId, String note)? onSteerWithNote;
  final void Function(RunNodeModel node)? onTakeOver;
  final void Function(String runId)? onFocus;
  final Future<void> Function(BuildContext context, RunNodeModel node)
      onOpenBudgetDialog;

  const RunNodeActionButtons({
    super.key,
    required this.node,
    required this.isCompact,
    required this.constraints,
    required this.onPause,
    required this.onCancel,
    required this.onSteer,
    this.onSteerWithNote,
    this.onTakeOver,
    required this.onFocus,
    required this.onOpenBudgetDialog,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isActive = node.state.isActive;
    final bool canFocus = node.runId != SwarmConstants.rootSupervisorId;
    final bool hasBudget = node.tokenBudget != null && node.tokenBudget! > 0;
    if (!isActive && !canFocus && !hasBudget) {
      return const SizedBox.shrink();
    }
    final bool compactButtons = isCompact ||
        constraints.maxWidth < 440.0 ||
        constraints.maxWidth < SwarmConstants.compactButtonsBreakpoint;
    final bool ultraCompact =
        constraints.maxWidth < SwarmConstants.ultraCompactBreakpoint;
    final ButtonStyle actionButtonStyle = _buildActionButtonStyle(
      theme,
      compactButtons: compactButtons,
      ultraCompact: ultraCompact,
    );
    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
      child: Wrap(
        spacing: ultraCompact ? 1.0 : (compactButtons ? 2.0 : 6.0),
        runSpacing: 4.0,
        children: <Widget>[
          if (isActive)
            ..._buildActiveControlButtons(context, actionButtonStyle),
          if (hasBudget)
            _buildBudgetButton(
              context,
              theme: theme,
              actionButtonStyle: actionButtonStyle,
              compactButtons: compactButtons,
              ultraCompact: ultraCompact,
            ),
          if (canFocus) _buildFocusButton(context, actionButtonStyle),
        ],
      ),
    );
  }

  ButtonStyle _buildActionButtonStyle(
    ThemeData theme, {
    required bool compactButtons,
    required bool ultraCompact,
  }) {
    return TextButton.styleFrom(
      visualDensity: const VisualDensity(horizontal: -4, vertical: -4),
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      minimumSize: Size(0.0, ultraCompact ? 28.0 : 32.0),
      padding: EdgeInsets.symmetric(
        horizontal: ultraCompact ? 1.5 : (compactButtons ? 2.5 : 6.0),
        vertical: 2.0,
      ),
      textStyle: theme.textTheme.labelSmall?.copyWith(
        fontSize: ultraCompact
            ? 10.0
            : (compactButtons
                ? SwarmConstants.compactButtonFontSize
                : SwarmConstants.standardButtonFontSize),
        fontWeight: FontWeight.w500,
      ),
    );
  }

  List<Widget> _buildActiveControlButtons(
    BuildContext context,
    ButtonStyle actionButtonStyle,
  ) {
    return <Widget>[
      if (onPause != null && node.state.isRunning)
        TextButton.icon(
          key: Key(SwarmConstants.pauseChildButtonKey(node.runId)),
          style: actionButtonStyle,
          icon: const Icon(Icons.pause, size: SwarmConstants.actionIconSize),
          label: const Text(StringConstants.pause),
          onPressed: () => onPause!(node.runId),
        ),
      TextButton.icon(
        key: Key(SwarmConstants.cancelChildButtonKey(node.runId)),
        style: actionButtonStyle,
        icon: const Icon(Icons.stop, size: SwarmConstants.actionIconSize),
        label: const Text(StringConstants.cancel),
        onPressed: () => onCancel(node.runId),
      ),
      TextButton.icon(
        key: Key(SwarmConstants.steerChildButtonKey(node.runId)),
        style: actionButtonStyle,
        icon: const Icon(Icons.adjust, size: SwarmConstants.actionIconSize),
        label: const Text(StudioAndAttachmentStrings.steer),
        onPressed: () {
          final void Function(String runId, String note)? steerWithNote =
              onSteerWithNote;
          if (steerWithNote == null) {
            onSteer(node.runId);
            return;
          }
          unawaited(
            showSwarmSteerNoteDialog(
              context,
              runId: node.runId,
              role: node.role,
            ).then((String? note) {
              if (note != null && note.trim().isNotEmpty) {
                steerWithNote(node.runId, note.trim());
              }
            }),
          );
        },
      ),
    ];
  }

  Widget _buildBudgetButton(
    BuildContext context, {
    required ThemeData theme,
    required ButtonStyle actionButtonStyle,
    required bool compactButtons,
    required bool ultraCompact,
  }) {
    if (node.state == RunStateKind.suspendedBudgetExhausted) {
      return FilledButton.tonalIcon(
        key: Key(SwarmConstants.grantBudgetButtonKey(node.runId)),
        style: FilledButton.styleFrom(
          visualDensity: VisualDensity.compact,
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          minimumSize: Size(ultraCompact ? 28.0 : 36.0, 32.0),
          padding: EdgeInsets.symmetric(
            horizontal: ultraCompact ? 4.0 : (compactButtons ? 6.0 : 8.0),
            vertical: 2.0,
          ),
          textStyle: theme.textTheme.labelSmall?.copyWith(
            fontSize: compactButtons
                ? SwarmConstants.compactButtonFontSize
                : SwarmConstants.standardButtonFontSize,
            fontWeight: FontWeight.w600,
          ),
        ),
        icon: const Icon(
          Icons.generating_tokens_outlined,
          size: SwarmConstants.actionIconSize,
        ),
        label: Text(
          ultraCompact
              ? SwarmConstants.grantBudgetCompact
              : SwarmConstants.grantBudget,
        ),
        onPressed: () => onOpenBudgetDialog(context, node),
      );
    }
    return TextButton.icon(
      key: Key(SwarmConstants.grantBudgetButtonKey(node.runId)),
      style: actionButtonStyle,
      icon: const Icon(
        Icons.generating_tokens_outlined,
        size: SwarmConstants.actionIconSize,
      ),
      label: const Text(SwarmConstants.budget),
      onPressed: () => onOpenBudgetDialog(context, node),
    );
  }

  Widget _buildFocusButton(
      BuildContext context, ButtonStyle actionButtonStyle) {
    return TextButton.icon(
      key: Key(SwarmConstants.focusChildButtonKey(node.runId)),
      style: actionButtonStyle,
      icon: const Icon(Icons.search, size: SwarmConstants.actionIconSize),
      label: const Text(StringConstants.focus),
      onPressed: () {
        if (onFocus != null) {
          onFocus!(node.runId);
          return;
        }
        unawaited(
          ModalGate.show<void>(
            context: context,
            builder: (BuildContext sheetCtx) => Dialog(
              insetPadding: const EdgeInsets.symmetric(
                horizontal: 16.0,
                vertical: 24.0,
              ),
              clipBehavior: Clip.antiAlias,
              child: ConstrainedBox(
                constraints: BoxConstraints(
                  maxWidth: 640.0,
                  maxHeight: MediaQuery.sizeOf(sheetCtx).height *
                      SwarmConstants.childSheetHeightFraction,
                ),
                child: ChildFocusView(
                  childRunId: node.runId,
                  role: node.role,
                  liveTranscript: <String>[
                    '[${node.role}] state=${node.state.label} priority=${node.priority.label}',
                    if (node.latestActivitySnippet.isNotEmpty)
                      node.latestActivitySnippet,
                  ],
                  onSteer: (String note) {
                    final String trimmed = note.trim();
                    if (trimmed.isEmpty) return;
                    Navigator.of(sheetCtx).pop();
                    if (onSteerWithNote != null) {
                      onSteerWithNote!(node.runId, trimmed);
                    } else {
                      onSteer(node.runId);
                    }
                  },
                  onTakeOver: () {
                    Navigator.of(sheetCtx).pop();
                    if (onTakeOver != null) {
                      onTakeOver!(node);
                    } else if (node.state.isActive) {
                      onCancel(node.runId);
                    }
                  },
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}
