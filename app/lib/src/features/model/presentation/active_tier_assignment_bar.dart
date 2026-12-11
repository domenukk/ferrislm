import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../models/providers/model_provider.dart';
import 'cloud_tier_controls.dart';
import 'widgets/onboarding_svg_icons.dart';

abstract final class _TierBarStrings {
  static const String title = 'Active Routing Tiers';
  static const String subtitle =
      'Auto picks the best installed model for each tier; tap any chip to pin.';
  static const String cloudSmallShort = 'Cloud S';
  static const String cloudLargeShort = 'Cloud L';
  static const String autoUnassigned = 'Auto / Unassigned';
  static const String notSet = 'Not set';
  static const String cloudPrefix = 'cloud:';
  static const String osPrefix = 'os/';
  static const String assignFailedPrefix = 'Failed to assign ';
  static const String assignFailedMid = ' tier: ';
  static const String dedupPrefix = 'tier-assign-failed:';
  static const String slotKeyPrefix = 'active_tier_slot_selector_';
  static const String barKey = 'model_manager_active_tier_assignment_bar';
  static const String subtitleKey = 'active_tier_assignment_bar_subtitle';
}

abstract final class _TierBarMetrics {
  static const double headerIconSize = 15.0;
  static const double headerGap = 6.0;
  static const double chipIconSize = 14.0;
  static const double chipWrapSpacing = 6.0;
  static const double chipWrapRunSpacing = 4.0;
  static const double chipMaxWidthInset = 112.0;
  static const double headerTitleGap = 2.0;
  static const double barSurfaceAlpha = 0.60;
  static const double warmChipAlpha = 0.22;
  static const double pinnedChipAlpha = 0.14;
  static const double autoChipAlpha = 0.45;
  static const double unsetChipAlpha = 0.28;
  static const double unsetIconAlpha = 0.62;
  static const double unsetLabelAlpha = 0.68;
}

/// Strongly-typed selection option for a tier slot menu in [ActiveTierAssignmentBar].
@immutable
class _TierSlotSelection {
  final String? modelId;

  const _TierSlotSelection.auto() : modelId = null;

  const _TierSlotSelection.model(String this.modelId);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is _TierSlotSelection && other.modelId == modelId);

  @override
  int get hashCode => modelId.hashCode;
}

/// 7-Slot Active Tier Selector Bar (`Tiny`, `Small`, `Medium`, `Large`, `XLarge`, `Cloud Small`, `Cloud Large`) (`L116.D.1`).
class ActiveTierAssignmentBar extends ConsumerWidget {
  const ActiveTierAssignmentBar({super.key});

  static String _shortModelName(String modelId) {
    final String stripped = modelId.startsWith(_TierBarStrings.cloudPrefix)
        ? modelId.substring(_TierBarStrings.cloudPrefix.length)
        : modelId;
    return stripped.split('/').last;
  }

  static String _shortSlotLabel(ModelTierSlotOption slot) => switch (slot) {
        ModelTierSlotOption.smallCloud => _TierBarStrings.cloudSmallShort,
        ModelTierSlotOption.largeCloud => _TierBarStrings.cloudLargeShort,
        _ => slot.shortTag,
      };

  String _candidateLabel(
    String id,
    UnifiedTierCatalogueState tierState,
    ModelManagerState modelState,
  ) {
    final String? cloudLabel = tierState.cloudCatalogueModels[id];
    if (cloudLabel != null && cloudLabel.trim().isNotEmpty) {
      return cloudLabel;
    }
    for (final m in modelState.models) {
      if (m.id == id && m.name.trim().isNotEmpty) {
        return m.name;
      }
    }
    if (id.startsWith(_TierBarStrings.cloudPrefix)) {
      return _shortModelName(id);
    }
    return id;
  }

  List<String> _resolveLocalCandidates(
    UnifiedTierCatalogueState tierState,
    ModelManagerState modelState,
    TargetPlatform platform,
  ) {
    final List<String> enabledOsModels = tierState.osSystemModelsEnabled.entries
        .where(
          (e) =>
              e.value &&
              isOsModelAvailableOnPlatform(e.key, platform) &&
              modelState.models.any((m) => m.id == e.key && m.isReady),
        )
        .map((e) => e.key)
        .toList(growable: false);

    return <String>{
      ...enabledOsModels,
      for (final m in modelState.models)
        if (m.isReady &&
            (!m.id.startsWith(_TierBarStrings.osPrefix) ||
                ((tierState.osSystemModelsEnabled[m.id] ?? true) &&
                    isOsModelAvailableOnPlatform(m.id, platform))) &&
            !m.id.startsWith(_TierBarStrings.cloudPrefix))
          m.id,
      for (final id in tierState.modelSizeTierTags.keys)
        if (!id.startsWith(_TierBarStrings.cloudPrefix) &&
            modelState.models.any((m) => m.id == id && m.isReady) &&
            (!id.startsWith(_TierBarStrings.osPrefix) ||
                ((tierState.osSystemModelsEnabled[id] ?? true) &&
                    isOsModelAvailableOnPlatform(id, platform))))
          id,
    }.toList(growable: false);
  }

  List<String> _resolveCloudCandidates(
    UnifiedTierCatalogueState tierState,
    ModelManagerState modelState,
  ) {
    return <String>{
      ...tierState.cloudCatalogueModels.keys,
      for (final m in modelState.models)
        if (m.id.startsWith(_TierBarStrings.cloudPrefix)) m.id,
    }.toList(growable: false);
  }

  static List<String> _rankedXLargeCandidates(
    UnifiedTierCatalogueState tierState,
    ModelManagerState modelState,
    List<String> candidates,
  ) {
    final Map<String, int> sizeById = <String, int>{
      for (final m in modelState.models) m.id: m.sizeBytes,
    };
    final List<String> xlarge = <String>[
      for (final String id in candidates)
        if (tierState.tierTagFor(id, isCloud: false) ==
            ModelTierSlotOption.xlarge)
          id,
    ];
    xlarge.sort((String a, String b) {
      final int sizeCmp = (sizeById[b] ?? 0).compareTo(sizeById[a] ?? 0);
      if (sizeCmp != 0) {
        return sizeCmp;
      }
      return a.compareTo(b);
    });
    return xlarge;
  }

  String? _resolveAutoModelId(
    ModelTierSlotOption slot,
    UnifiedTierCatalogueState tierState,
    ModelManagerState modelState,
    List<String> candidates,
  ) {
    if (slot == ModelTierSlotOption.xlarge) {
      final List<String> ranked =
          _rankedXLargeCandidates(tierState, modelState, candidates);
      return ranked.isEmpty ? null : ranked.first;
    }
    for (final String id in candidates) {
      if (tierState.tierTagFor(id, isCloud: slot.isCloud) == slot) {
        return id;
      }
    }
    if (slot == ModelTierSlotOption.large) {
      final List<String> ranked =
          _rankedXLargeCandidates(tierState, modelState, candidates);
      if (ranked.isEmpty) {
        return null;
      }
      final String? pinnedXLarge =
          tierState.activeTierRoster[ModelTierSlotOption.xlarge];
      final String occupiedXLarge =
          (pinnedXLarge != null && pinnedXLarge.isNotEmpty)
              ? pinnedXLarge
              : ranked.first;
      for (final String id in ranked) {
        if (id != occupiedXLarge) {
          return id;
        }
      }
      return ranked.first;
    }
    return null;
  }

  Future<void> _handleTierSlotSelection({
    required BuildContext context,
    required WidgetRef ref,
    required UnifiedTierCatalogueNotifier notifier,
    required ModelTierSlotOption slot,
    required String? resolvedModelId,
  }) async {
    try {
      await notifier.setActiveTierModel(slot, resolvedModelId);
      if (resolvedModelId != null && !slot.isCloud) {
        await ref.read(modelSelectionProvider.notifier).select(resolvedModelId);
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ActiveTierAssignmentBar] Failed assigning ${slot.slug} tier model: $err\n$stackTrace',
      );
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(
              '${_TierBarStrings.assignFailedPrefix}${slot.label}${_TierBarStrings.assignFailedMid}$err',
            ),
          ),
          dedupKey: '${_TierBarStrings.dedupPrefix}${slot.slug}',
          severity: NoticeSeverity.error,
        );
      }
    }
  }

  Widget _buildTierSlotChip(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    UnifiedTierCatalogueState tierState,
    UnifiedTierCatalogueNotifier notifier,
    ModelManagerState modelState,
    ModelTierSlotOption slot,
    List<String> localCandidates,
    List<String> cloudCandidates,
  ) {
    final String? activeId = tierState.activeTierRoster[slot];
    final bool isPinned = activeId != null && activeId.isNotEmpty;
    final bool isWarmModel = isPinned && modelState.activeModel.id == activeId;
    final List<String> candidates =
        slot.isCloud ? cloudCandidates : localCandidates;
    final String? autoModelId = isPinned
        ? null
        : _resolveAutoModelId(slot, tierState, modelState, candidates);
    final String shortSlot = _shortSlotLabel(slot);

    final String chipText;
    final String tooltipText;
    if (isPinned) {
      final String pinnedName = _shortModelName(activeId);
      chipText = '$shortSlot: $pinnedName';
      tooltipText = '${slot.label}: $pinnedName — ${slot.bestFor}';
    } else if (autoModelId != null) {
      final String autoShortName = _shortModelName(autoModelId);
      chipText = '$shortSlot · Auto ($autoShortName)';
      tooltipText = '${slot.label}: Auto → $autoShortName — ${slot.bestFor}';
    } else {
      chipText = '$shortSlot: ${_TierBarStrings.notSet}';
      tooltipText =
          '${slot.label}: ${_TierBarStrings.notSet} — ${slot.bestFor}';
    }

    final bool isUnset = !isPinned && autoModelId == null;
    final Color chipBackground = isPinned
        ? theme.colorScheme.primary.withValues(
            alpha: isWarmModel
                ? _TierBarMetrics.warmChipAlpha
                : _TierBarMetrics.pinnedChipAlpha,
          )
        : theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: isUnset
                ? _TierBarMetrics.unsetChipAlpha
                : _TierBarMetrics.autoChipAlpha,
          );
    final Color iconColor = isPinned
        ? theme.colorScheme.primary
        : (isUnset
            ? theme.colorScheme.onSurfaceVariant
                .withValues(alpha: _TierBarMetrics.unsetIconAlpha)
            : theme.colorScheme.onSurfaceVariant);
    final Color labelColor = isPinned
        ? theme.colorScheme.onSurface
        : (isUnset
            ? theme.colorScheme.onSurfaceVariant
                .withValues(alpha: _TierBarMetrics.unsetLabelAlpha)
            : theme.colorScheme.onSurfaceVariant);

    return PopupMenuButton<_TierSlotSelection>(
      key: Key('${_TierBarStrings.slotKeyPrefix}${slot.slug}'),
      tooltip: tooltipText,
      onSelected: (_TierSlotSelection selection) {
        unawaited(
          _handleTierSlotSelection(
            context: context,
            ref: ref,
            notifier: notifier,
            slot: slot,
            resolvedModelId: selection.modelId,
          ),
        );
      },
      itemBuilder: (ctx) => <PopupMenuEntry<_TierSlotSelection>>[
        PopupMenuItem<_TierSlotSelection>(
          enabled: false,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Text(
                slot.label,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: theme.colorScheme.onSurface,
                ),
              ),
              const SizedBox(height: _TierBarMetrics.headerTitleGap),
              Text(
                slot.bestFor,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
        const PopupMenuDivider(),
        ...candidates.map(
          (id) => PopupMenuItem<_TierSlotSelection>(
            value: _TierSlotSelection.model(id),
            child: Text(_candidateLabel(id, tierState, modelState)),
          ),
        ),
        const PopupMenuItem<_TierSlotSelection>(
          value: _TierSlotSelection.auto(),
          child: Text(_TierBarStrings.autoUnassigned),
        ),
      ],
      child: Chip(
        visualDensity: VisualDensity.compact,
        side: BorderSide.none,
        backgroundColor: chipBackground,
        avatar: OnboardingSvgIcon(
          glyph: slot.svgGlyph,
          fallbackIcon: slot.fallbackIcon,
          size: _TierBarMetrics.chipIconSize,
          color: iconColor,
          isHighlighted: isPinned,
        ),
        label: ConstrainedBox(
          constraints: BoxConstraints(
            maxWidth: MediaQuery.sizeOf(context).width -
                _TierBarMetrics.chipMaxWidthInset,
          ),
          child: Text(
            chipText,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: isPinned ? FontWeight.w600 : FontWeight.normal,
              color: labelColor,
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final tierState = ref.watch(unifiedTierCatalogueProvider);
    final notifier = ref.read(unifiedTierCatalogueProvider.notifier);
    final modelState = ref.watch(modelManagerProvider);
    final theme = Theme.of(context);
    final List<String> localCandidates = _resolveLocalCandidates(
      tierState,
      modelState,
      theme.platform,
    );
    final List<String> cloudCandidates = _resolveCloudCandidates(
      tierState,
      modelState,
    );
    final bool isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Container(
      key: const Key(_TierBarStrings.barKey),
      padding: EdgeInsets.symmetric(
        horizontal: isPhone
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow
            .withValues(alpha: _TierBarMetrics.barSurfaceAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.moeRouter,
                fallbackIcon: Icons.alt_route_rounded,
                size: _TierBarMetrics.headerIconSize,
                color: theme.colorScheme.onSurfaceVariant,
                isHighlighted: false,
              ),
              const SizedBox(width: _TierBarMetrics.headerGap),
              Expanded(
                child: Text(
                  _TierBarStrings.title,
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: _TierBarMetrics.headerTitleGap),
          Text(
            _TierBarStrings.subtitle,
            key: const Key(_TierBarStrings.subtitleKey),
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Wrap(
            spacing: _TierBarMetrics.chipWrapSpacing,
            runSpacing: _TierBarMetrics.chipWrapRunSpacing,
            children: ModelTierSlotOption.values
                .map(
                  (slot) => _buildTierSlotChip(
                    context,
                    ref,
                    theme,
                    tierState,
                    notifier,
                    modelState,
                    slot,
                    localCandidates,
                    cloudCandidates,
                  ),
                )
                .toList(growable: false),
          ),
        ],
      ),
    );
  }
}
