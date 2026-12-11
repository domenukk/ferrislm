import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';

/// Centralized constants and keys for [ContextWindowSelector].
abstract final class ContextWindowSelectorConstants {
  static const String cardKey =
      ToolActionConstants.contextWindowSelectorCardKey;
  static const String chipPrefix = ToolActionConstants.contextWindowChipPrefix;

  static const int kiloThreshold = 1024;
  static const int megaThreshold = 1048576;
}

/// Interactive selector for choosing maximum token context window size.
class ContextWindowSelector extends StatelessWidget {
  static const Key cardKey = Key(ContextWindowSelectorConstants.cardKey);

  static Key chipKey(int length) =>
      Key('${ContextWindowSelectorConstants.chipPrefix}$length');

  /// Currently configured `[backends.local].max_context`; `null` selects no chip.
  final int? selectedLength;
  final List<int> availableLengths;
  final ValueChanged<int> onSelectLength;

  const ContextWindowSelector({
    super.key,
    required this.selectedLength,
    required this.availableLengths,
    required this.onSelectLength,
  });

  String _formatLength(int length) {
    if (length >= ContextWindowSelectorConstants.megaThreshold) {
      return '${(length / ContextWindowSelectorConstants.megaThreshold).round()}M';
    }
    if (length >= ContextWindowSelectorConstants.kiloThreshold) {
      return '${length ~/ ContextWindowSelectorConstants.kiloThreshold}K';
    }
    return '$length';
  }

  int? get _effectiveSelectedLength {
    final int? target = selectedLength;
    if (target == null || availableLengths.isEmpty) {
      return null;
    }
    if (availableLengths.contains(target)) {
      return target;
    }
    int closest = availableLengths.first;
    int bestDiff = (closest - target).abs();
    for (final int candidate in availableLengths.skip(1)) {
      final int diff = (candidate - target).abs();
      if (diff < bestDiff || (diff == bestDiff && candidate < closest)) {
        closest = candidate;
        bestDiff = diff;
      }
    }
    return closest;
  }

  String get _description {
    if (availableLengths.isEmpty) {
      return StringConstants.contextWindowDesc;
    }
    final int maxLen = availableLengths.reduce((int a, int b) => a > b ? a : b);
    return 'Maximum token window for local conversations (up to ${_formatLength(maxLen)}).';
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final int? effectiveSelected = _effectiveSelectedLength;

    return Card(
      key: ContextWindowSelector.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.contextWindowSectionTitle,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              _description,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingSmall,
              children: availableLengths.map((length) {
                final bool isSelected = length == effectiveSelected;
                return ChoiceChip(
                  key: ContextWindowSelector.chipKey(length),
                  label: Text(
                    _formatLength(length),
                    style: const TextStyle(
                      fontFeatures: <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                  selected: isSelected,
                  onSelected: (selected) {
                    if (selected) {
                      onSelectLength(length);
                    }
                  },
                );
              }).toList(),
            ),
          ],
        ),
      ),
    );
  }
}
