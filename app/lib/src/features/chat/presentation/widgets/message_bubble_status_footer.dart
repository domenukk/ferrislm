import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/router/app_router.dart';
import '../../../../core/router/route_paths.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../../model/models/model_item.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../../settings/models/settings_category.dart';
import '../../../settings/providers/settings_category_provider.dart';
import '../../../settings/providers/settings_provider.dart';
import '../../models/chat_message.dart';

/// Actionable recovery CTA classification for a failed message turn.
enum FailedTurnPrimaryCta {
  configureApiKey,
  runLocally,
  configureRemoteBackend,
  selectOrDownloadLocalModel,
  none,
}

/// Renders the stopped and failed turn status badges and actionable recovery controls inside [MessageBubble].
class MessageBubbleStatusFooter extends ConsumerWidget {
  final ChatMessage message;
  final String content;
  final String? associatedUserPrompt;
  final VoidCallback? onRegenerate;
  final VoidCallback? onResendPrompt;
  final ValueChanged<String>? onEditPrompt;
  final VoidCallback? onMovePromptToComposer;

  const MessageBubbleStatusFooter({
    super.key,
    required this.message,
    required this.content,
    this.associatedUserPrompt,
    this.onRegenerate,
    this.onResendPrompt,
    this.onEditPrompt,
    this.onMovePromptToComposer,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (message.isStopped) _buildStoppedFooter(theme, ref),
        if (message.isFailed || message.isEmptyCompleted)
          _buildFailedFooter(theme, ref),
      ],
    );
  }

  Widget _buildStoppedFooter(ThemeData theme, WidgetRef ref) {
    return Padding(
      padding: EdgeInsets.only(
        top: content.trim().isNotEmpty ? LayoutConstants.spacingSmall : 0.0,
      ),
      child: Wrap(
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingTiny,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingCompact,
              vertical: LayoutConstants.spacingMicro,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.stopSquare,
                  fallbackIcon: Icons.stop_circle_outlined,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Text(
                  StringConstants.stoppedStatusBadge,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
          if (content.trim().isEmpty &&
              (onResendPrompt != null || onRegenerate != null))
            TextButton.icon(
              onPressed: onResendPrompt ?? onRegenerate,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.refreshCw,
                fallbackIcon: Icons.refresh,
                size: LayoutConstants.iconSizeMiniStandard,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              label: const Text(StringConstants.resendPrompt),
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.onSurfaceVariant,
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingSmall,
                ),
              ),
            ),
          if (content.trim().isEmpty &&
              (onMovePromptToComposer != null || onEditPrompt != null))
            TextButton.icon(
              onPressed: () => _movePromptToComposer(ref),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.editPen,
                fallbackIcon: Icons.edit_outlined,
                size: LayoutConstants.iconSizeMiniStandard,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              label: const Text(StringConstants.editPrompt),
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.onSurfaceVariant,
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingSmall,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildFailedFooter(ThemeData theme, WidgetRef ref) {
    final FailedTurnPrimaryCta primaryCta = _resolvePrimaryCta(ref);
    final bool hasRetryOrEdit = onResendPrompt != null ||
        onEditPrompt != null ||
        onMovePromptToComposer != null ||
        onRegenerate != null;
    final bool showActions =
        primaryCta != FailedTurnPrimaryCta.none || hasRetryOrEdit;

    return Semantics(
      container: true,
      liveRegion: true,
      child: Padding(
        padding: EdgeInsets.only(
          top: content.trim().isNotEmpty ? LayoutConstants.spacingSmall : 0.0,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingCompact,
                vertical: LayoutConstants.spacingMicro,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.error.withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Icon(
                    Icons.error_outline,
                    size: LayoutConstants.iconSizeSmall,
                    color: theme.colorScheme.error,
                  ),
                  const SizedBox(width: LayoutConstants.spacingTiny),
                  Text(
                    StringConstants.failedStatusBadge,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.error,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
            ),
            if (message.failureReason != null ||
                content.trim().isEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                message.failureReason ??
                    StringConstants.turnFailedDefaultMessage,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ],
            if (showActions) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Wrap(
                spacing: LayoutConstants.spacingSmall,
                runSpacing: LayoutConstants.spacingTiny,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: <Widget>[
                  if (primaryCta != FailedTurnPrimaryCta.none)
                    _buildPrimaryCtaButton(ref, primaryCta),
                  if (onResendPrompt != null || onRegenerate != null)
                    TextButton.icon(
                      onPressed: onResendPrompt ?? onRegenerate,
                      style: TextButton.styleFrom(
                        foregroundColor: theme.colorScheme.onSurfaceVariant,
                        visualDensity: VisualDensity.compact,
                      ),
                      icon: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.refreshCw,
                        fallbackIcon: Icons.refresh,
                        size: LayoutConstants.iconSizeMiniStandard,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      label: const Text(StringConstants.resendPrompt),
                    ),
                  if (onMovePromptToComposer != null || onEditPrompt != null)
                    TextButton.icon(
                      key: Key('edit_failed_prompt_${message.id}'),
                      onPressed: () => _movePromptToComposer(ref),
                      style: TextButton.styleFrom(
                        foregroundColor: theme.colorScheme.onSurfaceVariant,
                        visualDensity: VisualDensity.compact,
                      ),
                      icon: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.editPen,
                        fallbackIcon: Icons.edit_outlined,
                        size: LayoutConstants.iconSizeMiniStandard,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      label: const Text(StringConstants.editPrompt),
                    ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildPrimaryCtaButton(WidgetRef ref, FailedTurnPrimaryCta cta) {
    switch (cta) {
      case FailedTurnPrimaryCta.configureApiKey:
        return FilledButton.tonalIcon(
          key: Key('configure_api_key_for_failed_${message.id}'),
          onPressed: () => _openModelsAndBackendSettings(ref),
          icon: const Icon(
            Icons.vpn_key_outlined,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text('Configure API Key'),
          style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
        );
      case FailedTurnPrimaryCta.runLocally:
        return FilledButton.tonalIcon(
          key: Key('run_locally_for_failed_${message.id}'),
          onPressed: () async {
            await ref
                .read(settingsProvider.notifier)
                .toggleRemoteBackend(false);
            ref.read(composerProvider.notifier).setModelOverride(null);
            (onResendPrompt ?? onRegenerate)?.call();
          },
          icon: const Icon(
            Icons.memory_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text('Run Locally'),
          style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
        );
      case FailedTurnPrimaryCta.configureRemoteBackend:
        return FilledButton.tonalIcon(
          key: Key('configure_remote_backend_for_failed_${message.id}'),
          onPressed: () => _openModelsAndBackendSettings(ref),
          icon: const Icon(
            Icons.cloud_sync_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text('Configure Remote Backend'),
          style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
        );
      case FailedTurnPrimaryCta.selectOrDownloadLocalModel:
        return FilledButton.tonalIcon(
          key: Key('select_model_for_failed_${message.id}'),
          onPressed: () =>
              ref.read(routerProvider.notifier).navigateTo(AppRoute.models),
          icon: const Icon(
            Icons.cloud_download_outlined,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(ToolActionConstants.selectOrDownloadModel),
          style: FilledButton.styleFrom(visualDensity: VisualDensity.compact),
        );
      case FailedTurnPrimaryCta.none:
        return const SizedBox.shrink();
    }
  }

  void _openModelsAndBackendSettings(WidgetRef ref) {
    unawaited(
      ref
          .read(settingsCategoryProvider.notifier)
          .select(SettingsCategory.modelsAndBackend),
    );
    ref.read(routerProvider.notifier).navigateTo(AppRoute.settings);
  }

  FailedTurnPrimaryCta _resolvePrimaryCta(WidgetRef ref) {
    final String lower = (message.failureReason ?? '').toLowerCase();
    final String? bindingBackend = message.effectiveModelBinding?.backend;
    final bool isRemoteTurn = bindingBackend == 'cloud' ||
        bindingBackend == 'remote' ||
        (message.effectiveModelBinding?.modelId.startsWith('cloud:') ??
            false) ||
        ref.watch(
          settingsProvider
              .select((s) => s.isRemoteBackend || s.backendMode.isRemote),
        );
    final bool hasReadyLocalCatalogue = ref.watch(
      modelManagerProvider.select(
        (s) =>
            s.models.any((ModelItem m) => m.isReady && m.isLocalWeightsModel),
      ),
    );
    final bool hasVerifiedOpfsModel = ref.watch(
      hfBrowserDownloadProvider.select((s) => s.isVerifiedInOpfs),
    );
    final bool hasReadyLocal = hasReadyLocalCatalogue || hasVerifiedOpfsModel;

    final bool isAuthError = lower.contains('401') ||
        lower.contains('403') ||
        lower.contains('unauthorized') ||
        lower.contains('forbidden') ||
        lower.contains('api key') ||
        lower.contains('x-api-key');
    if (isAuthError) {
      return FailedTurnPrimaryCta.configureApiKey;
    }

    final bool isOfflineOrRateLimit = lower.contains('429') ||
        lower.contains('503') ||
        lower.contains('529') ||
        lower.contains('rate limit') ||
        lower.contains('socketexception') ||
        lower.contains('network error') ||
        lower.contains('timed out') ||
        lower.contains('unreachable') ||
        lower.contains('failed host lookup');
    if (isRemoteTurn && isOfflineOrRateLimit && hasReadyLocal) {
      return FailedTurnPrimaryCta.runLocally;
    }

    final bool isConfigOrMissingModel = message.isEmptyCompleted ||
        lower.contains('no model') ||
        lower.contains('mount') ||
        lower.contains('endpoint') ||
        lower.contains('not found');
    if (isConfigOrMissingModel) {
      return isRemoteTurn
          ? FailedTurnPrimaryCta.configureRemoteBackend
          : FailedTurnPrimaryCta.selectOrDownloadLocalModel;
    }
    return FailedTurnPrimaryCta.none;
  }

  void _movePromptToComposer(WidgetRef ref) {
    final String promptToMove = associatedUserPrompt ?? message.content;
    if (onMovePromptToComposer != null) {
      onMovePromptToComposer!();
    } else {
      ref.read(composerProvider.notifier).movePromptToInput(
            promptToMove,
            attachments: message.attachments,
          );
      onEditPrompt?.call(promptToMove);
    }
  }
}
