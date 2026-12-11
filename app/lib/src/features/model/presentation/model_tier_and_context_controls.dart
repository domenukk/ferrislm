import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import 'cloud_tier_controls.dart';
import 'widgets/onboarding_svg_icons.dart';

/// Per-model routing tier selector (`Tiny`, `Small`, `Medium`, `Large`, `XLarge`,
/// `Cloud Small`, `Cloud Large`) rendered inline on each model card.
class ModelTierAndContextControls extends ConsumerWidget {
  final String modelId;
  final bool isCloud;

  const ModelTierAndContextControls({
    super.key,
    required this.modelId,
    this.isCloud = false,
  });

  static const String _tierPickerTooltip = 'Assign routing tier';
  static const List<FontFeature> _tabularFigures = <FontFeature>[
    FontFeature.tabularFigures(),
  ];

  Widget _buildTierTagPicker(
    ThemeData theme,
    UnifiedTierCatalogueNotifier notifier, {
    required bool effectiveIsCloud,
    required ModelTierSlotOption activeTier,
    required bool isActiveInSlot,
  }) {
    final Color pillColor = isActiveInSlot
        ? ThemeConstants.primarySeedColor.withValues(alpha: 0.16)
        : theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.55);
    final Color contentColor = isActiveInSlot
        ? theme.colorScheme.onSurface
        : theme.colorScheme.onSurfaceVariant;
    return PopupMenuButton<ModelTierSlotOption>(
      key: Key('model_tier_tag_picker_$modelId'),
      tooltip: _tierPickerTooltip,
      onSelected: (slot) {
        notifier.setModelSizeTierTag(modelId, slot);
      },
      itemBuilder: (ctx) => ModelTierSlotOption.values
          .where((slot) => slot.isCloud == effectiveIsCloud)
          .map(
            (slot) => PopupMenuItem<ModelTierSlotOption>(
              value: slot,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: slot.svgGlyph,
                    fallbackIcon: slot.isCloud
                        ? Icons.cloud_outlined
                        : Icons.memory_rounded,
                    size: 15.0,
                    color: slot == activeTier && isActiveInSlot
                        ? ThemeConstants.rustAccentGlow
                        : theme.colorScheme.onSurfaceVariant,
                    isHighlighted: slot == activeTier && isActiveInSlot,
                  ),
                  const SizedBox(width: 6.0),
                  Flexible(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        Text(
                          slot.isCloud
                              ? '${slot.shortTag} (${slot.rangeLabel})'
                              : slot.label,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontWeight: slot == activeTier
                                ? FontWeight.w700
                                : FontWeight.normal,
                            fontFeatures: _tabularFigures,
                          ),
                        ),
                        Text(
                          slot.bestFor,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          )
          .toList(growable: false),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 3.5),
        decoration: BoxDecoration(
          color: pillColor,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: activeTier.svgGlyph,
              fallbackIcon: activeTier.isCloud
                  ? Icons.cloud_outlined
                  : Icons.label_outline_rounded,
              size: 13.0,
              color: isActiveInSlot
                  ? ThemeConstants.rustAccentGlow
                  : theme.colorScheme.onSurfaceVariant,
              isHighlighted: isActiveInSlot,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                activeTier.shortTag,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: contentColor,
                  fontWeight:
                      isActiveInSlot ? FontWeight.w600 : FontWeight.w500,
                  fontFeatures: _tabularFigures,
                ),
              ),
            ),
            const SizedBox(width: 2.0),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronDown,
              fallbackIcon: Icons.arrow_drop_down_rounded,
              size: LayoutConstants.iconSizeTiny,
              color: contentColor,
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final bool effectiveIsCloud = isCloud || modelId.startsWith('cloud:');
    final (ModelTierSlotOption activeTier, bool isActiveInSlot) = ref.watch(
      unifiedTierCatalogueProvider.select((UnifiedTierCatalogueState s) {
        final ModelTierSlotOption tier =
            s.tierTagFor(modelId, isCloud: effectiveIsCloud);
        return (tier, s.activeTierRoster[tier] == modelId);
      }),
    );
    final notifier = ref.read(unifiedTierCatalogueProvider.notifier);
    final theme = Theme.of(context);

    return Wrap(
      key: Key('model_tier_and_context_controls_$modelId'),
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        _buildTierTagPicker(
          theme,
          notifier,
          effectiveIsCloud: effectiveIsCloud,
          activeTier: activeTier,
          isActiveInSlot: isActiveInSlot,
        ),
      ],
    );
  }
}
