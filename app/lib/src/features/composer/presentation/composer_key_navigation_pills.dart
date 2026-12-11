import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'composer_overlay_types.dart';

/// Strongly-typed keyboard navigation action resolved by `Focus.onKeyEvent` (`L133.C.1`).
enum ComposerKeyNavDecision {
  moveUp,
  moveDown,
  acceptSelection,
  dismissPopup,
  cycleAgentProfile,
  exitInlineShellMode,
  exitQueueStepMode,
  unhandled,
}

/// Pure keyboard navigation resolver for `ChatComposer` (`L133.C.1`).
ComposerKeyNavDecision resolveComposerKeyNavigation({
  required KeyEvent event,
  required bool isPopupOpen,
  required bool isInlineShellMode,
  bool isQueueStepMode = false,
  bool isCaretCollapsedAtEnd = false,
  required bool isComposerTextEmpty,
  required bool isShiftPressed,
  required bool isControlPressed,
  required bool isAltPressed,
  required bool isMetaPressed,
}) {
  if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
    return ComposerKeyNavDecision.unhandled;
  }
  final LogicalKeyboardKey key = event.logicalKey;

  // Shift+Tab cycles Agent Profile (build -> plan -> verify)
  if (key == LogicalKeyboardKey.tab &&
      isShiftPressed &&
      !isControlPressed &&
      !isAltPressed &&
      !isMetaPressed) {
    return ComposerKeyNavDecision.cycleAgentProfile;
  }

  if (isPopupOpen) {
    return switch (key) {
      LogicalKeyboardKey.arrowUp
          when !isShiftPressed && !isControlPressed && !isAltPressed =>
        ComposerKeyNavDecision.moveUp,
      LogicalKeyboardKey.arrowDown
          when !isShiftPressed && !isControlPressed && !isAltPressed =>
        ComposerKeyNavDecision.moveDown,
      LogicalKeyboardKey.arrowRight
          when isCaretCollapsedAtEnd &&
              !isShiftPressed &&
              !isControlPressed &&
              !isAltPressed &&
              !isMetaPressed =>
        ComposerKeyNavDecision.acceptSelection,
      LogicalKeyboardKey.tab
          when !isShiftPressed && !isControlPressed && !isAltPressed =>
        ComposerKeyNavDecision.acceptSelection,
      LogicalKeyboardKey.enter ||
      LogicalKeyboardKey.numpadEnter
          when !isShiftPressed && !isControlPressed && !isAltPressed =>
        ComposerKeyNavDecision.acceptSelection,
      LogicalKeyboardKey.escape => ComposerKeyNavDecision.dismissPopup,
      _ => ComposerKeyNavDecision.unhandled,
    };
  }

  if (isInlineShellMode) {
    if (key == LogicalKeyboardKey.escape) {
      return ComposerKeyNavDecision.exitInlineShellMode;
    }
    if (key == LogicalKeyboardKey.backspace && isComposerTextEmpty) {
      return ComposerKeyNavDecision.exitInlineShellMode;
    }
  }

  if (isQueueStepMode) {
    if (key == LogicalKeyboardKey.escape) {
      return ComposerKeyNavDecision.exitQueueStepMode;
    }
    if (key == LogicalKeyboardKey.backspace && isComposerTextEmpty) {
      return ComposerKeyNavDecision.exitQueueStepMode;
    }
  }

  return ComposerKeyNavDecision.unhandled;
}

/// Shared inline mode-prefix pill (`! SHELL`, `+ STEP`, `EDIT STEP`) inside the composer input capsule.
class _ComposerModePrefixPill extends StatelessWidget {
  static const EdgeInsets _pillMargin = EdgeInsets.only(left: 6.0, right: 4.0);
  static const EdgeInsets _pillPadding = EdgeInsets.symmetric(
    horizontal: 8.0,
    vertical: 4.0,
  );
  static const double _leadIconSize = 13.0;
  static const double _closeIconSize = 12.0;
  static const double _labelFontSize = 11.0;

  final Key tapKey;
  final String semanticsLabel;
  final String badgeLabel;
  final OnboardingSvgGlyph? leadGlyph;
  final IconData leadIcon;
  final Color accentColor;
  final VoidCallback onExit;

  const _ComposerModePrefixPill({
    required this.tapKey,
    required this.semanticsLabel,
    required this.badgeLabel,
    this.leadGlyph,
    required this.leadIcon,
    required this.accentColor,
    required this.onExit,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Semantics(
      button: true,
      label: semanticsLabel,
      child: InkWell(
        key: tapKey,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: onExit,
        child: Container(
          margin: _pillMargin,
          padding: _pillPadding,
          decoration: BoxDecoration(
            color: accentColor.withValues(
              alpha: ThemeConstants.inlineShellBgAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              if (leadGlyph != null)
                OnboardingSvgIcon(
                  glyph: leadGlyph!,
                  fallbackIcon: leadIcon,
                  size: _leadIconSize,
                  color: accentColor,
                )
              else
                Icon(
                  leadIcon,
                  size: _leadIconSize,
                  color: accentColor,
                ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Text(
                badgeLabel,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: accentColor,
                  fontSize: _labelFontSize,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Icon(
                Icons.close_rounded,
                size: _closeIconSize,
                color: accentColor,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Inline queue-step mode pill rendered inside the composer input bar when adding or editing a queue step.
class ComposerQueueStepPill extends StatelessWidget {
  static const Key pillKey = Key('composer_queue_step_pill');
  static const Key pillTapKey = Key('composer_queue_step_pill_tap');
  static const String _addStepLabel = 'Queue step';
  static const String _editStepLabel = 'Edit step';

  final bool isEditing;
  final VoidCallback onExitQueueStepMode;

  const ComposerQueueStepPill({
    super.key = pillKey,
    this.isEditing = false,
    required this.onExitQueueStepMode,
  });

  @override
  Widget build(BuildContext context) {
    final String label = isEditing ? _editStepLabel : _addStepLabel;
    return _ComposerModePrefixPill(
      tapKey: pillTapKey,
      semanticsLabel: '$label mode active. Tap or press Escape to cancel.',
      badgeLabel: label,
      leadGlyph: isEditing ? OnboardingSvgGlyph.editPen : null,
      leadIcon:
          isEditing ? Icons.edit_outlined : Icons.forward_to_inbox_rounded,
      accentColor: ThemeConstants.primarySeedColor,
      onExit: onExitQueueStepMode,
    );
  }
}

/// Inline shell mode prefix pill rendered inside the composer input bar when `!` mode is toggled (`L133.C.1`).
class ComposerInlineShellPill extends StatelessWidget {
  static const Key pillKey =
      Key(ComposerAndCardActionConstants.composerInlineShellPillKey);
  static const String _shellBadgeLabel = 'Shell';
  static const String _shellSemanticsLabel =
      'Inline shell mode active. Tap or press Backspace to exit.';

  final VoidCallback onExitShellMode;

  const ComposerInlineShellPill({
    super.key = pillKey,
    required this.onExitShellMode,
  });

  @override
  Widget build(BuildContext context) {
    final bool isDark = Theme.of(context).brightness == Brightness.dark;
    return _ComposerModePrefixPill(
      tapKey: const Key(
          ComposerAndCardActionConstants.composerInlineShellPillTapKey),
      semanticsLabel: _shellSemanticsLabel,
      badgeLabel: _shellBadgeLabel,
      leadGlyph: OnboardingSvgGlyph.terminal,
      leadIcon: Icons.terminal_rounded,
      accentColor: isDark
          ? ThemeConstants.yoloAmber
          : ThemeConstants.decisionAccentLight,
      onExit: onExitShellMode,
    );
  }
}

/// Interactive pill displaying the active `ComposerAgentProfile` (`Build` -> `Plan` -> `Verify`) (`L133.C.1`).
class ComposerAgentProfilePill extends StatelessWidget {
  static const Key pillKey =
      Key(ComposerAndCardActionConstants.composerAgentProfilePillKey);

  final ComposerAgentProfile profile;
  final VoidCallback onCycleProfile;
  final bool? isCompact;

  const ComposerAgentProfilePill({
    super.key = pillKey,
    required this.profile,
    required this.onCycleProfile,
    this.isCompact,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color accent = profile.accentColor(theme.colorScheme);
    final bool effectiveCompact = isCompact ??
        (MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint);
    return Semantics(
      button: true,
      label: 'Agent profile: ${profile.displayName}. Shift+Tab to cycle.',
      child: Tooltip(
        message: '${profile.displayName}: ${profile.description} (Shift+Tab)',
        child: InkWell(
          key: const Key(
              ComposerAndCardActionConstants.composerAgentProfilePillTapKey),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          onTap: onCycleProfile,
          child: Container(
            padding: EdgeInsets.symmetric(
              horizontal: effectiveCompact ? 6.0 : 8.0,
              vertical: effectiveCompact ? 2.5 : 3.0,
            ),
            decoration: BoxDecoration(
              color: accent.withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  profile.icon,
                  size: effectiveCompact ? 11.5 : 13.0,
                  color: accent,
                ),
                SizedBox(width: effectiveCompact ? 3.0 : 4.0),
                Text(
                  profile.badgeLabel,
                  key: const Key(ComposerAndCardActionConstants
                      .composerAgentProfileLabelKey),
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: effectiveCompact ? 10.0 : 11.0,
                    fontWeight: FontWeight.w700,
                    color: accent,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
