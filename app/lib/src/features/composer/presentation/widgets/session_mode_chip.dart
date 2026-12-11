import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../rust/api/mirror/models.dart' as frb_models;
import '../../../chat/providers/chat_session_restore.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../settings/models/agent_config.dart';
import '../../../settings/providers/agent_config_provider.dart';

/// Maps UI [SessionExecutionMode] to the mirrored backend FFI enum.
frb_models.SessionExecutionMode toBackendSessionExecutionMode(
  SessionExecutionMode mode,
) =>
    switch (mode) {
      SessionExecutionMode.standard => frb_models.SessionExecutionMode.standard,
      SessionExecutionMode.anonymous =>
        frb_models.SessionExecutionMode.anonymous,
      SessionExecutionMode.yolo => frb_models.SessionExecutionMode.yolo,
      SessionExecutionMode.planReadOnly =>
        frb_models.SessionExecutionMode.planReadOnly,
    };

void _syncBackendSessionMode(
  WidgetRef ref, {
  required SessionExecutionMode defaultMode,
  required SessionExecutionMode effectiveMode,
}) {
  final frb_models.SessionExecutionMode? override = effectiveMode == defaultMode
      ? null
      : toBackendSessionExecutionMode(effectiveMode);
  unawaited(
    ChatSessionLifecycleHelpers.persistSessionModeOverride(
      ref.read(backendServiceProvider),
      override,
    ).then(
      (_) {},
      onError: (Object err, StackTrace st) {
        debugPrint(
          '[SessionModeChip] Failed syncing session mode ${effectiveMode.id}: $err\n$st',
        );
      },
    ),
  );
}

void _applyAndSyncPermissionMode(WidgetRef ref, SessionExecutionMode next) {
  final AgentConfigState prev = ref.read(agentConfigProvider);
  final SessionExecutionMode effective =
      ref.read(agentConfigProvider.notifier).setPermissionMode(next);
  _syncBackendSessionMode(
    ref,
    defaultMode: prev.config.defaultMode,
    effectiveMode: effective,
  );
}

void _toggleAndSyncEphemeralSession(WidgetRef ref) {
  final AgentConfigState prev = ref.read(agentConfigProvider);
  final SessionExecutionMode effective =
      ref.read(agentConfigProvider.notifier).toggleEphemeralSession();
  _syncBackendSessionMode(
    ref,
    defaultMode: prev.config.defaultMode,
    effectiveMode: effective,
  );
}

/// Visual identity of a [SessionExecutionMode] shared by the chip, banners and dialogs.
extension SessionExecutionModeVisuals on SessionExecutionMode {
  /// Short label shown inside the composer pill.
  String get chipLabel =>
      this == SessionExecutionMode.yolo ? displayName : descriptor.chipLabel;

  /// Vector SVG glyph representing the mode.
  OnboardingSvgGlyph get svgGlyph => switch (this) {
        SessionExecutionMode.standard => OnboardingSvgGlyph.shield,
        SessionExecutionMode.anonymous => OnboardingSvgGlyph.eyeOff,
        SessionExecutionMode.yolo => OnboardingSvgGlyph.bolt,
        SessionExecutionMode.planReadOnly => OnboardingSvgGlyph.bookMemory,
      };

  /// Fallback Material icon representing the mode.
  IconData get icon => switch (this) {
        SessionExecutionMode.standard => Icons.shield_outlined,
        SessionExecutionMode.anonymous => Icons.visibility_off_outlined,
        SessionExecutionMode.yolo => Icons.bolt_rounded,
        SessionExecutionMode.planReadOnly => Icons.menu_book_outlined,
      };

  static const Color _lightAnonymousViolet = Color(0xFF6D28D9);
  static const Color _lightYoloAmber = Color(0xFF92400E);
  static const Color _lightPlanTeal = Color(0xFF0369A1);

  /// Accent colour tuned for WCAG AA contrast on [brightness]; `null` inherits neutral chrome.
  Color? accentColorFor(Brightness brightness) {
    final bool isLight = brightness == Brightness.light;
    return switch (this) {
      SessionExecutionMode.standard => null,
      SessionExecutionMode.anonymous =>
        isLight ? _lightAnonymousViolet : ThemeConstants.chatThinkingPurple,
      SessionExecutionMode.yolo =>
        isLight ? _lightYoloAmber : ThemeConstants.yoloAmber,
      SessionExecutionMode.planReadOnly =>
        isLight ? _lightPlanTeal : ThemeConstants.ferrisCyanGlow,
    };
  }

  /// Dark-theme default accent colour; `null` means "inherit the neutral pill colour".
  Color? get accentColor => accentColorFor(Brightness.dark);

  /// Whether the mode weakens a default safety guarantee and must stay visible.
  bool get isElevatedRisk => descriptor.isElevatedRisk;

  /// Whether entering the mode requires explicit consent via [YoloConfirmDialog].
  bool get requiresConsent => descriptor.requiresConsent;
}

abstract final class _SessionModeMenuConstants {
  static const String permissionsHeader = 'PERMISSIONS';
  static const String privacyHeader = 'PRIVACY';
  static const String combinedTooltipSeparator = ' · ';
  static const String combinedEphemeralGlyphKey =
      'composer_session_mode_ephemeral_indicator';
  static const String privacyToggleKey = 'composer_session_privacy_toggle';
  static const String privacyToggleOnLabel = 'On';
  static const String privacyToggleOffLabel = 'Off';
  static const double sectionHeaderHeight = 26.0;
  static const double sectionHeaderLetterSpacing = 0.7;
  static const double sectionHeaderFontSize = 10.5;
  static const double privacyBadgeFontSize = 10.5;
  static const double privacyBadgeHorizontalPadding = 7.0;
  static const double privacyBadgeVerticalPadding = 2.5;
  static const double combinedGlyphSize = 13.0;
  static const double dividerHeight = 10.0;
  static const double itemHeight = 46.0;
  static const List<SessionExecutionMode> permissionModes =
      <SessionExecutionMode>[
    SessionExecutionMode.standard,
    SessionExecutionMode.yolo,
    SessionExecutionMode.planReadOnly,
  ];
}

class _SessionModeSectionHeader extends PopupMenuEntry<SessionExecutionMode> {
  final String title;

  const _SessionModeSectionHeader(this.title);

  @override
  double get height => _SessionModeMenuConstants.sectionHeaderHeight;

  @override
  bool represents(SessionExecutionMode? value) => false;

  @override
  State<_SessionModeSectionHeader> createState() =>
      _SessionModeSectionHeaderState();
}

class _SessionModeSectionHeaderState extends State<_SessionModeSectionHeader> {
  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingLarge,
        LayoutConstants.spacingTiny,
        LayoutConstants.spacingLarge,
        LayoutConstants.spacingMicro,
      ),
      child: Text(
        widget.title,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: _SessionModeMenuConstants.sectionHeaderFontSize,
          fontWeight: FontWeight.w700,
          letterSpacing: _SessionModeMenuConstants.sectionHeaderLetterSpacing,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

/// Composer pill that displays and switches the per-session safety mode.
///
/// This is the only interactive home for [SessionExecutionMode] in the chrome;
/// the persisted default lives in Settings › Security & Permissions.
class SessionModeChip extends ConsumerWidget {
  /// Semantics / test key of the pill.
  static const Key chipKey =
      Key(ComposerAndCardActionConstants.composerSessionModePillKey);

  /// Test key of the compact `eyeOff` glyph rendered when `Anonymous` is active
  /// alongside a non-standard permission mode (`Auto-Approve` or `Plan`).
  static const Key combinedEphemeralGlyphKey =
      Key(_SessionModeMenuConstants.combinedEphemeralGlyphKey);

  /// Test key of the borderless privacy toggle indicator inside the popup menu.
  static const Key privacyToggleKey =
      Key(_SessionModeMenuConstants.privacyToggleKey);

  /// When true, the chip is icon-only in every mode: the resting
  /// [SessionExecutionMode.standard] state is a borderless monochrome icon and
  /// active modes are a tinted glyph without a text label or chevron. The mode
  /// name stays available through the tooltip / semantics label.
  final bool compact;

  const SessionModeChip({super.key, this.compact = false});

  static String _formatTooltip({
    required SessionExecutionMode permissionMode,
    required bool isEphemeral,
  }) {
    if (!isEphemeral) {
      return '${StringConstants.executionModePrefix}${permissionMode.displayName}';
    }
    if (permissionMode == SessionExecutionMode.standard) {
      return '${StringConstants.executionModePrefix}${SessionExecutionMode.anonymous.displayName}';
    }
    return '${StringConstants.executionModePrefix}${permissionMode.displayName}'
        '${_SessionModeMenuConstants.combinedTooltipSeparator}'
        '${SessionExecutionMode.anonymous.displayName}';
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final SessionExecutionMode permissionMode = ref.watch(
      agentConfigProvider
          .select((AgentConfigState s) => s.activePermissionMode),
    );
    final bool isEphemeral = ref.watch(
      agentConfigProvider
          .select((AgentConfigState s) => s.effectiveIsEphemeral),
    );
    final bool isCombinedEphemeral =
        isEphemeral && permissionMode != SessionExecutionMode.standard;
    final SessionExecutionMode primaryDisplayMode =
        (isEphemeral && permissionMode == SessionExecutionMode.standard)
            ? SessionExecutionMode.anonymous
            : permissionMode;
    final Color accent = primaryDisplayMode.accentColorFor(theme.brightness) ??
        theme.colorScheme.onSurfaceVariant;
    final Color ephemeralAccent =
        SessionExecutionMode.anonymous.accentColorFor(theme.brightness) ??
            theme.colorScheme.primary;
    final bool isRestingStandard =
        primaryDisplayMode == SessionExecutionMode.standard && !isEphemeral;
    final bool isCompactStandard = compact && isRestingStandard;

    return PopupMenuButton<SessionExecutionMode>(
      key: chipKey,
      useRootNavigator: true,
      tooltip: _formatTooltip(
        permissionMode: permissionMode,
        isEphemeral: isEphemeral,
      ),
      onSelected: (SessionExecutionMode next) => _select(context, ref, next),
      itemBuilder: (BuildContext context) =>
          <PopupMenuEntry<SessionExecutionMode>>[
        const _SessionModeSectionHeader(
          _SessionModeMenuConstants.permissionsHeader,
        ),
        for (final SessionExecutionMode candidate
            in _SessionModeMenuConstants.permissionModes)
          _buildPermissionItem(theme, candidate, candidate == permissionMode),
        const PopupMenuDivider(height: _SessionModeMenuConstants.dividerHeight),
        const _SessionModeSectionHeader(
          _SessionModeMenuConstants.privacyHeader,
        ),
        _buildPrivacyToggleItem(theme, isEphemeral, ephemeralAccent),
      ],
      child: isCompactStandard
          ? SizedBox(
              width: LayoutConstants.minTouchTargetSize,
              height: LayoutConstants.minTouchTargetSize,
              child: Center(
                child: OnboardingSvgIcon(
                  glyph: primaryDisplayMode.svgGlyph,
                  fallbackIcon: primaryDisplayMode.icon,
                  size: LayoutConstants.iconSizeMedium,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            )
          : Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingCompact,
                vertical: LayoutConstants.spacingTiny,
              ),
              decoration: BoxDecoration(
                color: isRestingStandard
                    ? Colors.transparent
                    : accent.withValues(
                        alpha: ThemeConstants.tintOpacitySubtle,
                      ),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: primaryDisplayMode.svgGlyph,
                    fallbackIcon: primaryDisplayMode.icon,
                    size: LayoutConstants.iconSizeSmall,
                    color: accent,
                    isHighlighted: !isRestingStandard,
                  ),
                  if (!compact) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    Text(
                      primaryDisplayMode.chipLabel,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: accent,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                  if (isCombinedEphemeral) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    OnboardingSvgIcon(
                      key: combinedEphemeralGlyphKey,
                      glyph: SessionExecutionMode.anonymous.svgGlyph,
                      fallbackIcon: SessionExecutionMode.anonymous.icon,
                      size: _SessionModeMenuConstants.combinedGlyphSize,
                      color: ephemeralAccent,
                      isHighlighted: true,
                    ),
                  ],
                  if (!compact) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingMicro),
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.chevronDown,
                      fallbackIcon: Icons.arrow_drop_down_rounded,
                      size: LayoutConstants.iconSizeMini,
                      color: accent,
                    ),
                  ],
                ],
              ),
            ),
    );
  }

  PopupMenuItem<SessionExecutionMode> _buildPermissionItem(
    ThemeData theme,
    SessionExecutionMode candidate,
    bool isSelected,
  ) {
    final Color iconColor = isSelected
        ? (candidate.accentColorFor(theme.brightness) ??
            theme.colorScheme.primary)
        : theme.colorScheme.onSurfaceVariant;
    return PopupMenuItem<SessionExecutionMode>(
      value: candidate,
      height: _SessionModeMenuConstants.itemHeight,
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: candidate.svgGlyph,
            fallbackIcon: candidate.icon,
            size: LayoutConstants.iconSizeSmallMedium,
            color: iconColor,
            isHighlighted: isSelected,
          ),
          const SizedBox(width: LayoutConstants.spacingMedium),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  candidate.displayName,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
                  ),
                ),
                Text(
                  candidate.description,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
          if (isSelected) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.readyCheck,
              fallbackIcon: Icons.check_circle_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.primary,
              isHighlighted: true,
            ),
          ],
        ],
      ),
    );
  }

  PopupMenuItem<SessionExecutionMode> _buildPrivacyToggleItem(
    ThemeData theme,
    bool isEphemeral,
    Color ephemeralAccent,
  ) {
    const SessionExecutionMode candidate = SessionExecutionMode.anonymous;
    final Color iconColor =
        isEphemeral ? ephemeralAccent : theme.colorScheme.onSurfaceVariant;
    return PopupMenuItem<SessionExecutionMode>(
      value: candidate,
      height: _SessionModeMenuConstants.itemHeight,
      child: Semantics(
        toggled: isEphemeral,
        child: Row(
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: candidate.svgGlyph,
              fallbackIcon: candidate.icon,
              size: LayoutConstants.iconSizeSmallMedium,
              color: iconColor,
              isHighlighted: isEphemeral,
            ),
            const SizedBox(width: LayoutConstants.spacingMedium),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    candidate.displayName,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelLarge?.copyWith(
                      fontWeight:
                          isEphemeral ? FontWeight.w700 : FontWeight.w500,
                    ),
                  ),
                  Text(
                    candidate.description,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Container(
              key: privacyToggleKey,
              padding: const EdgeInsets.symmetric(
                horizontal:
                    _SessionModeMenuConstants.privacyBadgeHorizontalPadding,
                vertical: _SessionModeMenuConstants.privacyBadgeVerticalPadding,
              ),
              decoration: BoxDecoration(
                color: isEphemeral
                    ? ephemeralAccent.withValues(
                        alpha: ThemeConstants.tintOpacitySubtle,
                      )
                    : theme.colorScheme.surfaceContainerHighest.withValues(
                        alpha: 0.45,
                      ),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  if (isEphemeral) ...<Widget>[
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.readyCheck,
                      fallbackIcon: Icons.check_circle_rounded,
                      size: LayoutConstants.iconSizeMini,
                      color: ephemeralAccent,
                      isHighlighted: true,
                    ),
                    const SizedBox(width: LayoutConstants.spacingMicro),
                  ],
                  Text(
                    isEphemeral
                        ? _SessionModeMenuConstants.privacyToggleOnLabel
                        : _SessionModeMenuConstants.privacyToggleOffLabel,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: _SessionModeMenuConstants.privacyBadgeFontSize,
                      fontWeight:
                          isEphemeral ? FontWeight.w700 : FontWeight.w500,
                      color: isEphemeral
                          ? ephemeralAccent
                          : theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  void _select(BuildContext context, WidgetRef ref, SessionExecutionMode next) {
    if (next == SessionExecutionMode.anonymous) {
      _toggleAndSyncEphemeralSession(ref);
      return;
    }
    if (next.requiresConsent) {
      YoloConfirmDialog.show(context, ref);
      return;
    }
    _applyAndSyncPermissionMode(ref, next);
  }
}

/// Explicit consent dialog required before entering YOLO (auto-approve) mode.
///
/// [onConfirmed] receives [SessionExecutionMode.yolo] once the user consents;
/// it defaults to switching the current session only while preserving privacy.
class YoloConfirmDialog extends StatelessWidget {
  final ValueChanged<SessionExecutionMode> onConfirmed;

  const YoloConfirmDialog({super.key, required this.onConfirmed});

  /// Present the dialog; the mode is only changed on explicit confirmation.
  static Future<void> show(
    BuildContext context,
    WidgetRef ref, {
    ValueChanged<SessionExecutionMode>? onConfirmed,
  }) {
    final ValueChanged<SessionExecutionMode> apply =
        onConfirmed ?? ((mode) => _applyAndSyncPermissionMode(ref, mode));
    return showDialog<void>(
      context: context,
      builder: (_) => YoloConfirmDialog(onConfirmed: apply),
    );
  }

  @override
  Widget build(BuildContext context) {
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact = screenWidth < LayoutConstants.phoneBreakpoint;
    final bool isDark = Theme.of(context).brightness == Brightness.dark;
    final Color warningIconColor =
        isDark ? ThemeConstants.yoloAmber : const Color(0xFF9A3412);
    final Color confirmBg =
        isDark ? ThemeConstants.yoloAmberStrong : const Color(0xFF9A3412);
    final Color confirmFg = isDark ? const Color(0xFF1F1300) : Colors.white;

    return AlertDialog(
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? LayoutConstants.spacingLarge
            : LayoutConstants.dialogInsetPaddingWide,
        vertical: LayoutConstants.spacingXLarge,
      ),
      actionsOverflowDirection: VerticalDirection.up,
      actionsOverflowButtonSpacing: LayoutConstants.spacingSmall,
      title: Row(
        children: <Widget>[
          Icon(Icons.warning_amber_rounded, color: warningIconColor),
          const SizedBox(width: LayoutConstants.spacingSmall),
          const Flexible(
            child: Text(
              StringConstants.enableYoloMode,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
      content: const Text(StringConstants.yoloModeDescription),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          style: FilledButton.styleFrom(
            backgroundColor: confirmBg,
            foregroundColor: confirmFg,
          ),
          onPressed: () {
            onConfirmed(SessionExecutionMode.yolo);
            Navigator.of(context).pop();
          },
          child: const Text(StringConstants.yoloConfirmationButton),
        ),
      ],
    );
  }
}
