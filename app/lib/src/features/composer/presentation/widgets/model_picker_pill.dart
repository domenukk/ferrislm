import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show HapticFeedback;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/router/app_router.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../../rust/api/mirror/models.dart';
import '../../../model/models/model_item.dart';
import '../../../model/presentation/cloud_tier_controls.dart';
import '../../../model/presentation/widgets/model_delete_confirmation.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../models/providers/model_provider.dart';
import '../../chat_composer.dart';
import '../../providers/composer_provider.dart';

/// Composer model picker: `Auto`, every model that is ready to run, and `Manage models`.
///
/// Only runnable models are listed — downloaded local checkpoints, enabled on-device OS
/// models and configured cloud endpoints. Tiers appear as a hint next to the model they are
/// assigned to; downloading and tier assignment live behind `Manage models`.
class ModelPickerPill extends ConsumerWidget {
  const ModelPickerPill({super.key});

  static const Key missingModelIndicatorKey =
      Key('composer_model_missing_indicator');
  static const String missingModelLabel = 'Model missing';

  static const String _autoValue = '__auto__';
  static const String _manageValue = '__manage__';

  static const double _pillTextMaxWidthNarrow = 120.0;
  static const double _pillTextMaxWidthCompact = 150.0;
  static const double _pillTextMaxWidthWide = 220.0;
  static const double _narrowViewport = 360.0;
  static const double _compactViewport = 480.0;
  static const double _menuMinWidth = 240.0;
  static const double _menuMaxWidth = 380.0;
  static const double _menuIconSize = LayoutConstants.iconSizeSmallMedium;
  static const double _menuCheckIconSize = LayoutConstants.iconSizeSmall;
  static const double _pillIconSize = LayoutConstants.iconSizeMiniStandard;
  static const double _pillChevronSize = LayoutConstants.iconSizeMiniExtra;
  static const double _pillFontSize = LayoutConstants.fontSizeCaption;
  static const double _missingPillBgAlpha = 0.28;

  static double _pillTextMaxWidth(double viewportWidth) {
    if (viewportWidth <= _narrowViewport) return _pillTextMaxWidthNarrow;
    if (viewportWidth < _compactViewport) return _pillTextMaxWidthCompact;
    return _pillTextMaxWidthWide;
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final double viewportWidth = MediaQuery.sizeOf(context).width;
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final UnifiedTierCatalogueState tierState =
        ref.watch(unifiedTierCatalogueProvider);
    final String? selectedOverride =
        ref.watch(composerProvider.select((s) => s.selectedModelOverride));
    final String? routingPinnedModelId = ref.watch(
      composerRoutingOverrideProvider.select(
        (ComposerRoutingOverrideState s) =>
            s.policy == ComposerRoutingPolicy.pin ? s.pinnedModelId : null,
      ),
    );
    final String? effectivePinnedId =
        (selectedOverride != null && selectedOverride.trim().isNotEmpty)
            ? selectedOverride.trim()
            : (routingPinnedModelId != null &&
                    routingPinnedModelId.trim().isNotEmpty
                ? routingPinnedModelId.trim()
                : null);

    final _PickerModels models = _PickerModels.resolve(
      modelState: modelState,
      tierState: tierState,
      platform: theme.platform,
    );
    final ModelItem? pinned = models.find(effectivePinnedId);
    final _PillVisualState visualState = pinned != null
        ? _PillVisualState.pinned
        : (effectivePinnedId != null
            ? _PillVisualState.missing
            : _PillVisualState.auto);
    final String pillLabel = switch (visualState) {
      _PillVisualState.pinned => pinned!.name,
      _PillVisualState.missing => missingModelLabel,
      _PillVisualState.auto => ComposerAndCardActionConstants.autoModelLabel,
    };

    return PopupMenuButton<String>(
      key: const ValueKey<String>(
          ComposerAndCardActionConstants.composerModelPickerPillKey),
      useRootNavigator: true,
      tooltip: ComposerAndCardActionConstants.modelPickerTooltip,
      constraints: BoxConstraints(
        minWidth: _menuMinWidth,
        maxWidth: (viewportWidth - LayoutConstants.spacingLarge)
            .clamp(_menuMinWidth, _menuMaxWidth),
      ),
      onSelected: (String value) => unawaited(
        _onSelected(context, ref, value, models),
      ),
      itemBuilder: (BuildContext context) => <PopupMenuEntry<String>>[
        _optionItem(
          theme,
          key: const Key(ComposerAndCardActionConstants.composerAutoOptionKey),
          value: _autoValue,
          glyph: OnboardingSvgGlyph.moeRouter,
          fallbackIcon: Icons.auto_awesome_rounded,
          title: ComposerAndCardActionConstants.autoModelLabel,
          subtitle: ComposerAndCardActionConstants.autoModelDescription,
          selected: visualState == _PillVisualState.auto,
        ),
        ..._section(
          theme,
          ComposerAndCardActionConstants.onDeviceModelsSection,
          models.local,
          tierState,
          pinned,
          emptyLabel: ComposerAndCardActionConstants.noDownloadedModels,
        ),
        ..._section(
          theme,
          ComposerAndCardActionConstants.cloudModelsSection,
          models.cloud,
          tierState,
          pinned,
        ),
        const PopupMenuDivider(),
        _optionItem(
          theme,
          key: const Key(
              ComposerAndCardActionConstants.composerModelManagerEntryKey),
          value: _manageValue,
          glyph: OnboardingSvgGlyph.modelsCube,
          fallbackIcon: Icons.tune_rounded,
          title: ComposerAndCardActionConstants.manageModelsLabel,
          subtitle: ComposerAndCardActionConstants.manageModelsDescription,
          selected: false,
          accent: false,
        ),
      ],
      child: _Pill(
        label: pillLabel,
        visualState: visualState,
        pinnedFamily: pinned?.runtimeFamily,
        maxTextWidth: _pillTextMaxWidth(viewportWidth),
      ),
    );
  }

  Future<void> _onSelected(
    BuildContext context,
    WidgetRef ref,
    String value,
    _PickerModels models,
  ) async {
    switch (value) {
      case _manageValue:
        ref.read(routerProvider.notifier).openModels();
      case _autoValue:
        ref
            .read(composerRoutingOverrideProvider.notifier)
            .setPolicy(ComposerRoutingPolicy.auto);
        ref.read(composerProvider.notifier).setModelOverride(null);
      default:
        final bool isCloud = value.startsWith(_PickerModels.cloudPrefix);
        final bool isOsSystem = value.startsWith(_PickerModels._osPrefix);
        final String? currentActiveId =
            ref.read(modelManagerProvider).activeModelId;
        final bool isDifferentLocalModel = !isCloud &&
            !isOsSystem &&
            (currentActiveId == null ||
                !ModelManagerNotifier.matchesModelKey(currentActiveId, value));
        if (isDifferentLocalModel) {
          final String targetLabel = models.find(value)?.name ?? value;
          final bool proceed = await confirmSwitchModelIfStreaming(
            context,
            ref,
            targetLabel: targetLabel,
          );
          if (!proceed || !context.mounted) return;
        }
        if (Theme.of(context).platform == TargetPlatform.iOS ||
            Theme.of(context).platform == TargetPlatform.android) {
          unawaited(HapticFeedback.selectionClick());
        }
        ref.read(composerRoutingOverrideProvider.notifier).setPolicy(
              ComposerRoutingPolicy.pin,
              pinnedModelId: value,
            );
        ref.read(composerProvider.notifier).setModelOverride(value);
        if (!isCloud) {
          try {
            await ref.read(modelSelectionProvider.notifier).select(value);
          } on Object catch (err, stackTrace) {
            debugPrint(
              '[ModelPickerPill] select($value) failed: $err\n$stackTrace',
            );
          }
        }
    }
  }

  List<PopupMenuEntry<String>> _section(
    ThemeData theme,
    String title,
    List<ModelItem> models,
    UnifiedTierCatalogueState tierState,
    ModelItem? pinned, {
    String? emptyLabel,
  }) {
    if (models.isEmpty && emptyLabel == null) {
      return const <PopupMenuEntry<String>>[];
    }
    return <PopupMenuEntry<String>>[
      const PopupMenuDivider(),
      _sectionHeader(theme, title),
      if (models.isEmpty)
        _sectionHeader(theme, emptyLabel!, muted: true)
      else
        for (final ModelItem model in models)
          _modelOptionItem(theme, model, tierState, pinned),
    ];
  }

  static PopupMenuItem<String> _modelOptionItem(
    ThemeData theme,
    ModelItem model,
    UnifiedTierCatalogueState tierState,
    ModelItem? pinned,
  ) {
    final ModelTierSlotOption? tier = _assignedTier(model, tierState);
    final (OnboardingSvgGlyph glyph, IconData fallbackIcon) =
        _glyphFor(model, tier);
    return _optionItem(
      theme,
      key: Key(
          '${ComposerAndCardActionConstants.composerModelOptionPrefix}${model.id}'),
      value: model.id,
      glyph: glyph,
      fallbackIcon: fallbackIcon,
      title: model.name,
      subtitle: _subtitleFor(model, tier),
      selected: pinned?.id == model.id,
    );
  }

  static ModelTierSlotOption? _assignedTier(
    ModelItem model,
    UnifiedTierCatalogueState tierState,
  ) {
    return tierState.activeTierRoster.entries
        .where(
            (MapEntry<ModelTierSlotOption, String?> e) => e.value == model.id)
        .map((MapEntry<ModelTierSlotOption, String?> e) => e.key)
        .firstOrNull;
  }

  static (OnboardingSvgGlyph, IconData) _glyphFor(
    ModelItem model,
    ModelTierSlotOption? tier,
  ) {
    if (model.isCloudApiModel) {
      return (
        tier?.svgGlyph ?? OnboardingSvgGlyph.remoteServer,
        Icons.cloud_outlined,
      );
    }
    if (model.isOsSystemModel) {
      return (OnboardingSvgGlyph.gpuSilicon, Icons.developer_board_rounded);
    }
    return (
      tier?.svgGlyph ?? OnboardingSvgGlyph.memoryChip,
      Icons.memory_rounded,
    );
  }

  /// Size or provider, plus the assigned tier tag and shared Rust `bestFor` guidance.
  static String? _subtitleFor(
    ModelItem model,
    ModelTierSlotOption? tier,
  ) {
    final List<String> meta = <String>[
      if (!model.isCloudApiModel &&
          !model.isOsSystemModel &&
          model.sizeBytes > 0)
        FormattingUtils.formatBytes(model.sizeBytes)
      else if (model.providerLabel.isNotEmpty)
        model.providerLabel,
      if (tier != null)
        '${tier.shortTag}${ComposerAndCardActionConstants.tierSuffix}',
    ];
    if (tier == null) {
      return meta.isEmpty ? null : meta.join(' · ');
    }
    return meta.isEmpty ? tier.bestFor : '${meta.join(' · ')}\n${tier.bestFor}';
  }

  static PopupMenuItem<String> _sectionHeader(
    ThemeData theme,
    String label, {
    bool muted = false,
  }) {
    return PopupMenuItem<String>(
      enabled: false,
      height: LayoutConstants.minTouchTargetSize / 1.5,
      child: Text(
        muted ? label : label.toUpperCase(),
        style: theme.textTheme.labelSmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
          letterSpacing: muted ? null : 0.8,
          fontStyle: muted ? FontStyle.italic : null,
        ),
      ),
    );
  }

  static PopupMenuItem<String> _optionItem(
    ThemeData theme, {
    required Key key,
    required String value,
    required OnboardingSvgGlyph glyph,
    required IconData fallbackIcon,
    required String title,
    required String? subtitle,
    required bool selected,
    bool accent = false,
  }) {
    final bool highlighted = selected || accent;
    final Color iconColor = highlighted
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    return PopupMenuItem<String>(
      key: key,
      value: value,
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: glyph,
            fallbackIcon: fallbackIcon,
            size: _menuIconSize,
            color: iconColor,
            isHighlighted: highlighted,
          ),
          const SizedBox(width: LayoutConstants.spacingMedium),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                  ),
                ),
                if (subtitle != null)
                  Text(
                    subtitle,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
              ],
            ),
          ),
          if (selected)
            const OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.readyCheck,
              fallbackIcon: Icons.check_rounded,
              size: _menuCheckIconSize,
              color: ThemeConstants.primarySeedColor,
              isHighlighted: true,
            ),
        ],
      ),
    );
  }
}

/// Runnable models split into on-device and cloud groups.
class _PickerModels {
  static const String cloudPrefix = 'cloud:';
  static const String _osPrefix = 'os/';
  static const String _cloudProviderLabel = 'Cloud API';

  final List<ModelItem> local;
  final List<ModelItem> cloud;

  const _PickerModels(this.local, this.cloud);

  factory _PickerModels.resolve({
    required ModelManagerState modelState,
    required UnifiedTierCatalogueState tierState,
    required TargetPlatform platform,
  }) {
    bool isRunnableOnDevice(ModelItem m) {
      if (!m.isReady || m.isCloudApiModel) return false;
      if (!m.id.startsWith(_osPrefix)) return true;
      return (tierState.osSystemModelsEnabled[m.id] ?? true) &&
          isOsModelAvailableOnPlatform(m.id, platform);
    }

    final List<ModelItem> cloud = <ModelItem>[
      for (final ModelItem m in modelState.models)
        if (m.isCloudApiModel) m,
    ];
    for (final MapEntry<String, String> entry
        in tierState.cloudCatalogueModels.entries) {
      if (cloud.any((ModelItem m) => m.id == entry.key)) continue;
      cloud.add(
        ModelItem(
          id: entry.key,
          name: entry.value,
          description: entry.key,
          sizeBytes: 0,
          status: ModelStatus.ready,
          runtimeFamily: ModelRuntimeFamilyKind.cloudApi,
          providerLabel: _cloudProviderLabel,
          capabilities: const ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsTools: false,
            supportsThinking: false,
          ),
        ),
      );
    }
    final List<ModelItem> rawLocal =
        modelState.models.where(isRunnableOnDevice).toList(growable: false);
    final bool hasMacOsAppleEntry = platform == TargetPlatform.macOS &&
        rawLocal.any((ModelItem m) =>
            m.id.toLowerCase().contains('apple-foundation-models-macos'));
    final List<ModelItem> dedupedLocal = hasMacOsAppleEntry
        ? rawLocal
            .where((ModelItem m) =>
                m.id.toLowerCase() != 'os/apple-foundation-models')
            .toList(growable: false)
        : rawLocal;
    return _PickerModels(
      dedupedLocal,
      cloud,
    );
  }

  ModelItem? find(String? id) {
    final String? trimmed = id?.trim();
    if (trimmed == null || trimmed.isEmpty) return null;
    for (final ModelItem m in <ModelItem>[...local, ...cloud]) {
      if (m.id == trimmed || ModelManagerNotifier.matchesModelId(m, trimmed)) {
        return m;
      }
    }
    return null;
  }
}

enum _PillVisualState {
  auto,
  pinned,
  missing,
}

/// Compact toolbar pill showing the current model choice.
class _Pill extends StatelessWidget {
  final String label;
  final _PillVisualState visualState;
  final ModelRuntimeFamilyKind? pinnedFamily;
  final double maxTextWidth;

  const _Pill({
    required this.label,
    required this.visualState,
    this.pinnedFamily,
    required this.maxTextWidth,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final (Color fg, Color bg) = switch (visualState) {
      _PillVisualState.pinned => (
          theme.colorScheme.primary,
          theme.colorScheme.primary.withValues(
            alpha: ThemeConstants.fitnessBadgeBgAlpha,
          ),
        ),
      _PillVisualState.missing => (
          theme.colorScheme.error,
          theme.colorScheme.errorContainer.withValues(
            alpha: ModelPickerPill._missingPillBgAlpha,
          ),
        ),
      _PillVisualState.auto => (
          theme.colorScheme.onSurfaceVariant,
          Colors.transparent,
        ),
    };
    final Widget leadingIcon = switch (visualState) {
      _PillVisualState.missing => Icon(
          Icons.warning_amber_rounded,
          key: ModelPickerPill.missingModelIndicatorKey,
          size: ModelPickerPill._pillIconSize,
          color: fg,
        ),
      _PillVisualState.pinned => switch (pinnedFamily) {
          ModelRuntimeFamilyKind.osSystem => Icon(
              Icons.auto_awesome_rounded,
              size: ModelPickerPill._pillIconSize,
              color: fg,
            ),
          ModelRuntimeFamilyKind.cloudApi => Icon(
              Icons.cloud_outlined,
              size: ModelPickerPill._pillIconSize,
              color: fg,
            ),
          _ => OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.memoryChip,
              fallbackIcon: Icons.memory_rounded,
              size: ModelPickerPill._pillIconSize,
              color: fg,
              isHighlighted: true,
            ),
        },
      _PillVisualState.auto => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.moeRouter,
          fallbackIcon: Icons.auto_awesome_rounded,
          size: ModelPickerPill._pillIconSize,
          color: fg,
          isHighlighted: false,
        ),
    };
    return Container(
      key: const Key(
          ComposerAndCardActionConstants.composerModelSelectorPillKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingFine,
        vertical: LayoutConstants.badgeActionGap,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          leadingIcon,
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: ConstrainedBox(
              constraints: BoxConstraints(maxWidth: maxTextWidth),
              child: Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: ModelPickerPill._pillFontSize,
                  fontWeight: FontWeight.w600,
                  color: fg,
                ),
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingMicro),
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.chevronDown,
            fallbackIcon: Icons.arrow_drop_down_rounded,
            size: ModelPickerPill._pillChevronSize,
            color: fg,
          ),
        ],
      ),
    );
  }
}
