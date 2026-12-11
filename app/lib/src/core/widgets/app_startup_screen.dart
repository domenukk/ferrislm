import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/layout_constants.dart';
import '../constants/string_constants.dart';
import '../startup/app_startup_controller.dart';
import 'brand_icon.dart';

/// Gate widget that displays [AppStartupScreen] while cold-start initialization
/// is running and transitions to [child] once [AppStartupPhase.ready] is reached.
class AppStartupGate extends ConsumerWidget {
  /// Primary application shell rendered once startup is ready.
  final Widget child;

  const AppStartupGate({
    super.key,
    required this.child,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final AppStartupState startupState = ref.watch(appStartupProvider);
    if (startupState.phase.isReady) {
      return child;
    }
    return AppStartupScreen(state: startupState);
  }
}

/// Optimal, lightweight startup loading screen rendered on Frame 1 while native
/// FFI and local store initialization complete in the background.
class AppStartupScreen extends ConsumerWidget {
  /// Current startup state to render.
  final AppStartupState state;

  const AppStartupScreen({
    super.key,
    required this.state,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colorScheme = theme.colorScheme;
    final bool isFailed = state.phase == AppStartupPhase.failed;

    return Scaffold(
      backgroundColor: theme.scaffoldBackgroundColor,
      body: SafeArea(
        // Short viewports (landscape phones, split-screen) cannot fit the
        // full card plus the failure actions, so the centered card scrolls
        // instead of overflowing while staying centered on tall screens.
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints viewport) {
            return SingleChildScrollView(
              child: ConstrainedBox(
                constraints: BoxConstraints(minHeight: viewport.maxHeight),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(
                      maxWidth: LayoutConstants.startupCardMaxWidth,
                    ),
                    child: Padding(
                      padding:
                          const EdgeInsets.all(LayoutConstants.spacingXLarge),
                      child:
                          _buildCardColumn(theme, colorScheme, isFailed, ref),
                    ),
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _buildCardColumn(
    ThemeData theme,
    ColorScheme colorScheme,
    bool isFailed,
    WidgetRef ref,
  ) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const BrandIcon(
          size: LayoutConstants.startupBrandIconSize,
          showGlow: true,
          useAnimatedMascot: false,
        ),
        const SizedBox(height: LayoutConstants.spacingLarge),
        Text(
          StringConstants.appTitle,
          style: theme.textTheme.headlineSmall?.copyWith(
            fontWeight: FontWeight.w700,
            color: colorScheme.onSurface,
          ),
          textAlign: TextAlign.center,
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          StringConstants.appTagline,
          style: theme.textTheme.bodySmall?.copyWith(
            color: colorScheme.onSurfaceVariant,
          ),
          textAlign: TextAlign.center,
        ),
        const SizedBox(height: LayoutConstants.spacingXLarge),
        ClipRRect(
          borderRadius: BorderRadius.circular(
            LayoutConstants.radiusPill,
          ),
          child: SizedBox(
            height: LayoutConstants.startupProgressBarHeight,
            child: LinearProgressIndicator(
              value: state.phase.progressFraction,
              backgroundColor: colorScheme.surfaceContainerHighest,
              valueColor: AlwaysStoppedAnimation<Color>(
                isFailed ? colorScheme.error : colorScheme.primary,
              ),
            ),
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        Text(
          state.phase.statusLabel,
          style: theme.textTheme.labelMedium?.copyWith(
            color: isFailed ? colorScheme.error : colorScheme.onSurfaceVariant,
          ),
          textAlign: TextAlign.center,
        ),
        if (isFailed) ..._buildFailedSection(theme, colorScheme, ref),
      ],
    );
  }

  List<Widget> _buildFailedSection(
    ThemeData theme,
    ColorScheme colorScheme,
    WidgetRef ref,
  ) {
    return <Widget>[
      if (state.errorMessage case final String errorMsg
          when errorMsg.isNotEmpty) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        Text(
          errorMsg,
          style: theme.textTheme.bodySmall?.copyWith(
            color: colorScheme.onSurfaceVariant,
          ),
          textAlign: TextAlign.center,
          maxLines: 3,
          overflow: TextOverflow.ellipsis,
        ),
      ],
      const SizedBox(height: LayoutConstants.spacingLarge),
      Wrap(
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingSmall,
        alignment: WrapAlignment.center,
        children: <Widget>[
          FilledButton.tonal(
            onPressed: () {
              ref.read(appStartupProvider.notifier).runBootstrap();
            },
            child: const Text(StudioAndAttachmentStrings.startupRetryAction),
          ),
          OutlinedButton(
            onPressed: () {
              ref.read(appStartupProvider.notifier).continueToWorkspace();
            },
            child: const Text(
              StudioAndAttachmentStrings.startupContinueAction,
            ),
          ),
        ],
      ),
    ];
  }
}
