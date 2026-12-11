import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/dto.dart';
import '../../command_palette/desktop_command_palette_dialog.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../terminal/widgets/terminal_scrollback_body.dart'
    show InlineTasksTerminalRegistry;
import '../providers/desktop_layout_provider.dart';

/// Minimal bottom status bar for the desktop workstation (`>= 1024 dp`).
///
/// Shows only non-redundant workstation controls: Engine status, Terminal toggle,
/// and Command Palette shortcut.
class DesktopStatusBar extends ConsumerWidget {
  const DesktopStatusBar({super.key});

  /// Threshold in milliseconds at which TTFT switches from `ms` to `s`.
  static const double ttftSecondsThresholdMs = 1000.0;

  /// Label while the capability probe has not answered yet.
  static const String engineProbingLabel = 'Starting…';

  /// Label when the capability probe failed; the tooltip carries the error.
  static const String engineProbeFailedLabel = 'Engine unavailable';

  static const String _cpuLabel = 'CPU';
  static const String _gpuCpuFallbackLabel = 'GPU / CPU';
  static const String _metalGpuLabel = 'Metal GPU';
  static const String _vulkanGpuLabel = 'Vulkan GPU';
  static const String _remoteLabel = 'Remote';
  static const String _webGpuLabel = 'WebGPU';
  static const String _previewLabel = 'Preview';

  /// Formats [ttftMs] concisely (`29.4s` when `>= 1000ms`, `142ms` otherwise).
  static String formatTtftLabel(double ttftMs) {
    if (ttftMs >= ttftSecondsThresholdMs) {
      return '${(ttftMs / ttftSecondsThresholdMs).toStringAsFixed(1)}s';
    }
    return '${ttftMs.toStringAsFixed(0)}ms';
  }

  /// Normalizes any raw accelerator descriptor into concise user-facing text.
  static String cleanAcceleratorLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed == 'Integrated Vulkan / CPU SIMD') {
      return _gpuCpuFallbackLabel;
    }
    if (trimmed == 'CPU SIMD') {
      return _cpuLabel;
    }
    return trimmed;
  }

  Widget _buildEngineButton(
    ThemeData theme,
    WidgetRef ref,
    AsyncValue<BackendCaps> capsAsync,
    String activeModelName,
    bool isInstalled,
  ) {
    final String tooltipModelSuffix =
        isInstalled && activeModelName.isNotEmpty ? ' ($activeModelName)' : '';
    return Tooltip(
      message:
          '${_engineTooltip(capsAsync)}$tooltipModelSuffix — Click to manage models',
      child: InkWell(
        key: const Key('status_bar_engine_button'),
        onTap: () => ref.read(routerProvider.notifier).openModels(),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.gpuSilicon,
                fallbackIcon: Icons.memory_rounded,
                size: 12.5,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 4.0),
              Text(
                _formatEngineState(capsAsync),
                key: const Key('status_bar_engine_label'),
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 10.5,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final DesktopLayoutState layout = ref.watch(desktopLayoutProvider);
    final AppRoute currentRoute = ref.watch(
      routerProvider.select((RouterState s) => s.currentRoute),
    );
    final modelState = ref.watch(modelManagerProvider);
    final AsyncValue<BackendCaps> capsAsync = ref.watch(backendCapsProvider);
    final activeModel = modelState.activeModel;

    return Container(
      height: 28.0,
      padding: const EdgeInsets.symmetric(horizontal: 10.0),
      color: theme.colorScheme.surfaceContainerLowest,
      child: Row(
        children: <Widget>[
          Expanded(
            child: Align(
              alignment: Alignment.centerLeft,
              child: _buildEngineButton(
                theme,
                ref,
                capsAsync,
                activeModel.name,
                activeModel.isInstalled,
              ),
            ),
          ),
          const SizedBox(width: 10.0),
          ValueListenableBuilder<bool>(
            valueListenable: InlineTasksTerminalRegistry.isMounted,
            builder: (
              BuildContext context,
              bool inlineTasksTerminalMounted,
              _,
            ) {
              final bool shellHiddenOnRoute =
                  InlineTasksTerminalRegistry.isBottomShellSuppressedForRoute(
                currentRoute,
                inlineTasksTerminalMounted: inlineTasksTerminalMounted,
              );
              return _StatusBarButton(
                buttonKey: const Key('status_bar_shell_button'),
                glyph: OnboardingSvgGlyph.terminal,
                icon: Icons.terminal_rounded,
                label: '',
                tooltip: 'Terminal (${PlatformUtils.formatShortcut('`')})',
                isActive: layout.isShellOpen && !shellHiddenOnRoute,
                onTap: () {
                  final DesktopLayoutNotifier layoutNotifier =
                      ref.read(desktopLayoutProvider.notifier);
                  if (shellHiddenOnRoute) {
                    ref.read(routerProvider.notifier).openChat();
                    if (!layout.isShellOpen) {
                      layoutNotifier.toggleShell();
                    }
                  } else {
                    layoutNotifier.toggleShell();
                  }
                },
              );
            },
          ),
          const SizedBox(width: 10.0),
          _StatusBarButton(
            buttonKey: const Key('status_bar_command_palette_button'),
            glyph: OnboardingSvgGlyph.keyboard,
            icon: Icons.keyboard_command_key_rounded,
            label: PlatformUtils.formatShortcut('K'),
            tooltip: 'Command Palette (${PlatformUtils.formatShortcut('K')})',
            onTap: () => DesktopCommandPaletteDialog.show(context),
          ),
        ],
      ),
    );
  }

  String _formatExecPath(ExecutionPath path) {
    return switch (path) {
      ExecutionPath.gpuVulkan =>
        PlatformUtils.isApple ? _metalGpuLabel : _vulkanGpuLabel,
      ExecutionPath.cpuReference => _cpuLabel,
      ExecutionPath.remote => _remoteLabel,
      ExecutionPath.webGpu => _webGpuLabel,
      ExecutionPath.mock => _previewLabel,
    };
  }

  String _formatEngineState(AsyncValue<BackendCaps> caps) {
    return switch (caps) {
      AsyncData(:final value) => _formatExecPath(value.executionPath),
      AsyncError() => engineProbeFailedLabel,
      _ => engineProbingLabel,
    };
  }

  String _engineTooltip(AsyncValue<BackendCaps> caps) {
    return switch (caps) {
      AsyncData(:final value) =>
        'Engine: ${_formatExecPath(value.executionPath)}',
      AsyncError(:final error) => '$engineProbeFailedLabel: $error',
      _ => engineProbingLabel,
    };
  }
}

class _StatusBarButton extends StatelessWidget {
  final Key? buttonKey;
  final OnboardingSvgGlyph glyph;
  final IconData icon;
  final String label;
  final String tooltip;
  final bool isActive;
  final VoidCallback onTap;

  const _StatusBarButton({
    this.buttonKey,
    required this.glyph,
    required this.icon,
    required this.label,
    required this.tooltip,
    required this.onTap,
    this.isActive = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color effectiveColor = isActive
        ? theme.colorScheme.primary
        : theme.colorScheme.onSurfaceVariant;

    return Tooltip(
      message: tooltip,
      child: InkWell(
        key: buttonKey,
        onTap: onTap,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: glyph,
                fallbackIcon: icon,
                size: 13.5,
                color: effectiveColor,
                isHighlighted: isActive,
              ),
              if (label.isNotEmpty) ...<Widget>[
                const SizedBox(width: 4.0),
                Text(
                  label,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 11.0,
                    fontWeight: isActive ? FontWeight.w600 : FontWeight.w500,
                    color: effectiveColor,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
