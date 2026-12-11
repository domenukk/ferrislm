import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../composer/presentation/widgets/session_mode_chip.dart';
import '../../data/settings_config_error.dart'
    show ConfigStoreUnavailable, SettingsConfigError;
import '../../models/agent_config.dart';
import '../../providers/agent_config_provider.dart';
import 'settings_card_header.dart';

/// Card persisting `[execution].default_mode` permission posture (`Standard`, `Auto-Approve`,
/// `Plan`) alongside the orthogonal `Anonymous` privacy toggle (matching Chat's shield menu).
class DefaultSessionModeCard extends ConsumerWidget {
  const DefaultSessionModeCard({
    super.key,
    this.initialMode,
    this.onChanged,
  });

  final SessionExecutionMode? initialMode;
  final ValueChanged<SessionExecutionMode>? onChanged;

  static const Key cardKey = Key(ToolActionConstants.defaultSessionModeCardKey);

  static Key modeTileKey(SessionExecutionMode mode) =>
      Key('${ToolActionConstants.defaultSessionModeTilePrefix}${mode.name}');

  static const List<SessionExecutionMode> _permissionModes =
      <SessionExecutionMode>[
    SessionExecutionMode.standard,
    SessionExecutionMode.yolo,
    SessionExecutionMode.planReadOnly,
  ];

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final SessionExecutionMode defaultMode = initialMode ??
        ref.watch(
          agentConfigProvider.select((s) => s.config.defaultMode),
        );
    final bool isAnonymousEnabled = initialMode != null
        ? initialMode == SessionExecutionMode.anonymous
        : ref.watch(
            agentConfigProvider.select(
              (AgentConfigState s) =>
                  s.effectiveIsEphemeral ||
                  s.config.defaultMode == SessionExecutionMode.anonymous,
            ),
          );
    final SessionExecutionMode selectedPermissionMode =
        defaultMode == SessionExecutionMode.anonymous
            ? SessionExecutionMode.standard
            : defaultMode;
    final AgentConfigNotifier notifier = ref.read(
      agentConfigProvider.notifier,
    );

    void applyPermissionMode(SessionExecutionMode selected) {
      if (onChanged != null) {
        onChanged!(selected);
        return;
      }
      if (selected == SessionExecutionMode.standard && isAnonymousEnabled) {
        unawaited(
          notifier.setDefaultExecutionMode(SessionExecutionMode.anonymous),
        );
        return;
      }
      unawaited(() async {
        final SettingsConfigError? err =
            await notifier.setDefaultExecutionMode(selected);
        if (isAnonymousEnabled &&
            (err == null || err is ConfigStoreUnavailable)) {
          notifier.setEphemeralSession(true);
        }
      }());
    }

    void toggleAnonymous(bool enabled) {
      if (onChanged != null) {
        onChanged!(
          enabled ? SessionExecutionMode.anonymous : selectedPermissionMode,
        );
        return;
      }
      if (selectedPermissionMode == SessionExecutionMode.standard) {
        if (enabled) {
          unawaited(
            notifier.setDefaultExecutionMode(SessionExecutionMode.anonymous),
          );
        } else {
          notifier.setEphemeralSession(false);
          if (defaultMode == SessionExecutionMode.anonymous) {
            unawaited(
              notifier.setDefaultExecutionMode(SessionExecutionMode.standard),
            );
          }
        }
        return;
      }
      notifier.setEphemeralSession(enabled);
    }

    return Card(
      key: cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.shield_outlined,
              title: StringConstants.defaultSessionModeTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              StringConstants.defaultSessionModeSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final SessionExecutionMode mode in _permissionModes)
              RadioListTile<SessionExecutionMode>(
                key: modeTileKey(mode),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: mode,
                groupValue: selectedPermissionMode,
                title: Text(mode.displayName),
                subtitle: Text(mode.description),
                onChanged: (SessionExecutionMode? selected) {
                  if (selected == null) {
                    return;
                  }
                  if (selected.requiresConsent) {
                    YoloConfirmDialog.show(
                      context,
                      ref,
                      onConfirmed: applyPermissionMode,
                    );
                  } else {
                    applyPermissionMode(selected);
                  }
                },
              ),
            const Divider(height: LayoutConstants.spacingLarge),
            SwitchListTile(
              key: modeTileKey(SessionExecutionMode.anonymous),
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(SessionExecutionMode.anonymous.displayName),
              subtitle: Text(SessionExecutionMode.anonymous.description),
              value: isAnonymousEnabled,
              onChanged: toggleAnonymous,
            ),
          ],
        ),
      ),
    );
  }
}
