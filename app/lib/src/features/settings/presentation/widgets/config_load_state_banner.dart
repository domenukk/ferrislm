import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../providers/settings_load_state.dart';
import '../../providers/settings_provider.dart';

/// Centralized constants and keys for [ConfigLoadStateBanner].
abstract final class ConfigLoadStateBannerConstants {
  static const String loadingLabel = ToolActionConstants.configLoadLoadingLabel;
  static const String loadFailedTitle =
      ToolActionConstants.configLoadFailedTitle;
  static const String applyFailedTitle =
      ToolActionConstants.configLoadApplyFailedTitle;
  static const String retryLabel = ToolActionConstants.configLoadRetryAction;
  static const String dismissLabel =
      ToolActionConstants.configLoadDismissAction;

  static const String retryButtonKey =
      ToolActionConstants.configLoadRetryButtonKey;
  static const String loadFailedKey = ToolActionConstants.configLoadFailedKey;
  static const String applyFailedKey =
      ToolActionConstants.configLoadApplyFailedKey;
  static const String loadingKey = ToolActionConstants.configLoadLoadingKey;
}

/// Surfaces the lifecycle of the Rust configuration snapshot above every Settings page.
///
/// Renders nothing while a snapshot is live and healthy; a progress bar while the first
/// snapshot is being read; an error card with **Retry** when the store could not be read (on web
/// builds this is the documented "no native config store" state); and a dismissible warning
/// when Rust rejected the most recent change. Values on screen are never presented as saved
/// while this banner shows an error.
class ConfigLoadStateBanner extends ConsumerWidget {
  const ConfigLoadStateBanner({
    super.key,
    this.forcedState,
    this.onRetry,
    this.onDismiss,
  });

  final SettingsLoadState? forcedState;
  final VoidCallback? onRetry;
  final VoidCallback? onDismiss;

  /// Key of the retry button in the load-failed card.
  static const Key retryButtonKey =
      Key(ConfigLoadStateBannerConstants.retryButtonKey);

  /// Key of the load-failed card.
  static const Key loadFailedKey =
      Key(ConfigLoadStateBannerConstants.loadFailedKey);

  /// Key of the apply-failed card.
  static const Key applyFailedKey =
      Key(ConfigLoadStateBannerConstants.applyFailedKey);

  /// Key of the loading indicator.
  static const Key loadingKey = Key(ConfigLoadStateBannerConstants.loadingKey);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final SettingsLoadState loadState =
        forcedState ?? ref.watch(settingsLoadStateProvider);
    return switch (loadState) {
      SettingsLoading() => const Padding(
          key: loadingKey,
          padding: EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              LinearProgressIndicator(),
              SizedBox(height: LayoutConstants.spacingTiny),
              Text(ConfigLoadStateBannerConstants.loadingLabel),
            ],
          ),
        ),
      SettingsLoadFailed(:final error) => _StateCard(
          key: loadFailedKey,
          icon: Icons.error_outline,
          isError: true,
          title: ConfigLoadStateBannerConstants.loadFailedTitle,
          message: error.message,
          actionLabel: ConfigLoadStateBannerConstants.retryLabel,
          actionKey: retryButtonKey,
          onAction:
              onRetry ?? () => ref.read(settingsProvider.notifier).reload(),
        ),
      SettingsReady(:final lastApplyError) when lastApplyError != null =>
        _StateCard(
          key: applyFailedKey,
          icon: Icons.warning_amber_outlined,
          isError: false,
          title: ConfigLoadStateBannerConstants.applyFailedTitle,
          message: lastApplyError.message,
          actionLabel: ConfigLoadStateBannerConstants.dismissLabel,
          onAction: onDismiss ??
              () => ref
                  .read(settingsProvider.notifier)
                  .loadState
                  .clearApplyError(),
        ),
      SettingsReady() => const SizedBox.shrink(),
    };
  }
}

/// Error or warning card with a single action.
class _StateCard extends StatelessWidget {
  const _StateCard({
    super.key,
    required this.icon,
    required this.isError,
    required this.title,
    required this.message,
    required this.actionLabel,
    required this.onAction,
    this.actionKey,
  });

  final IconData icon;
  final bool isError;
  final String title;
  final String message;
  final String actionLabel;
  final VoidCallback onAction;
  final Key? actionKey;

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    final Color background =
        isError ? colors.errorContainer : colors.tertiaryContainer;
    final Color foreground =
        isError ? colors.onErrorContainer : colors.onTertiaryContainer;
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        0,
      ),
      child: Material(
        color: background,
        borderRadius: BorderRadius.circular(LayoutConstants.spacingMedium),
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              if (constraints.maxWidth <
                  LayoutConstants.bannerStackBreakpoint) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Row(
                      children: <Widget>[
                        Icon(icon, color: foreground),
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        Expanded(
                          child: Text(
                            title,
                            style: Theme.of(context)
                                .textTheme
                                .titleSmall
                                ?.copyWith(color: foreground),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: LayoutConstants.spacingSmall),
                    Text(message, style: TextStyle(color: foreground)),
                    const SizedBox(height: LayoutConstants.spacingSmall),
                    Align(
                      alignment: Alignment.centerRight,
                      child: TextButton(
                        key: actionKey,
                        onPressed: onAction,
                        style: TextButton.styleFrom(
                          foregroundColor: foreground,
                        ),
                        child: Text(actionLabel),
                      ),
                    ),
                  ],
                );
              }

              return Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(icon, color: foreground),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          title,
                          style: Theme.of(context)
                              .textTheme
                              .titleSmall
                              ?.copyWith(color: foreground),
                        ),
                        const SizedBox(height: LayoutConstants.spacingTiny),
                        Text(message, style: TextStyle(color: foreground)),
                      ],
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  TextButton(
                    key: actionKey,
                    onPressed: onAction,
                    style: TextButton.styleFrom(
                      foregroundColor: foreground,
                    ),
                    child: Text(actionLabel),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }
}
