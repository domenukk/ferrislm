import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/models_backend_constants.dart';
import '../../data/wgpu_shader_bounds_option.dart';

/// Borderless inline selector for `[engine].wgpu_shader_bounds` (`L192.B`).
///
/// Uses a responsive segmented button that switches to concise labels on
/// compact viewports (320–360 dp) so it never overflows.
class WgpuShaderBoundsSelector extends StatelessWidget {
  const WgpuShaderBoundsSelector({
    super.key,
    required this.selected,
    required this.onSelected,
  });

  final WgpuShaderBoundsOption selected;
  final ValueChanged<WgpuShaderBoundsOption> onSelected;

  static const Key sectionKey =
      Key(ModelsBackendConstants.gpuShaderSafetySectionKey);
  static const Key selectorKey =
      Key(ModelsBackendConstants.gpuShaderSafetySelectorKey);

  static Key optionKey(WgpuShaderBoundsOption option) => Key(
        '${ModelsBackendConstants.gpuShaderSafetyOptionPrefix}${option.wireName}',
      );

  /// Only native Apple targets (macOS / iOS Metal) use configurable runtime
  /// shader bounds checks; Linux/Android/Windows use native Vulkan and Web
  /// always enforces checked bounds.
  static bool get isSupportedOnCurrentPlatform =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.iOS ||
          defaultTargetPlatform == TargetPlatform.macOS);

  ButtonStyle _buildButtonStyle(ThemeData theme, bool compact) {
    return ButtonStyle(
      visualDensity: compact ? VisualDensity.compact : VisualDensity.standard,
      padding: WidgetStateProperty.all(
        EdgeInsets.symmetric(
          horizontal: compact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingMedium,
        ),
      ),
      backgroundColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) {
          if (states.contains(WidgetState.selected)) {
            return theme.colorScheme.primaryContainer.withValues(
              alpha: LayoutConstants.selectedChipFillAlpha,
            );
          }
          return null;
        },
      ),
      foregroundColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) {
          if (states.contains(WidgetState.selected)) {
            return theme.colorScheme.primary;
          }
          return theme.colorScheme.onSurface;
        },
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    if (!isSupportedOnCurrentPlatform) {
      return const SizedBox.shrink();
    }
    final ThemeData theme = Theme.of(context);
    return Column(
      key: sectionKey,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          ModelsBackendConstants.gpuShaderSafetyTitle,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w500,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        Text(
          ModelsBackendConstants.gpuShaderSafetySubtitle,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool compact = constraints.maxWidth <
                LayoutConstants.engineMoeCompactWidthBreakpoint;
            return SizedBox(
              width: double.infinity,
              child: SegmentedButton<WgpuShaderBoundsOption>(
                key: selectorKey,
                showSelectedIcon: !compact,
                style: _buildButtonStyle(theme, compact),
                segments: <ButtonSegment<WgpuShaderBoundsOption>>[
                  for (final WgpuShaderBoundsOption option
                      in WgpuShaderBoundsOption.values)
                    ButtonSegment<WgpuShaderBoundsOption>(
                      value: option,
                      label: Text(
                        key: optionKey(option),
                        compact ? option.compactLabel : option.displayName,
                        maxLines: 1,
                        softWrap: false,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                ],
                selected: <WgpuShaderBoundsOption>{selected},
                onSelectionChanged: (Set<WgpuShaderBoundsOption> selection) {
                  if (selection.isEmpty) {
                    return;
                  }
                  final WgpuShaderBoundsOption chosen = selection.first;
                  if (chosen != selected) {
                    onSelected(chosen);
                  }
                },
              ),
            );
          },
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          selected.description,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}
