import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/markdown/flm_markdown_view.dart';
import '../../models/settings_state.dart';
import 'settings_card_header.dart';

/// Read-only view of the canonical Rust `agent.toml` with per-key provenance chips
/// and `[ext]` table entries.
class RustConfigOverviewCard extends StatelessWidget {
  const RustConfigOverviewCard({
    super.key,
    required this.configPath,
    required this.storeDescription,
    required this.provenance,
    required this.toml,
    this.extEntries = const <ConfigExtEntryUiModel>[],
  });

  final String configPath;
  final String storeDescription;
  final Map<String, String> provenance;
  final String toml;
  final List<ConfigExtEntryUiModel> extEntries;

  static const Key cardKey = Key(ToolActionConstants.rustConfigOverviewCardKey);
  static const Key storeDescriptionKey =
      Key(ToolActionConstants.rustConfigStoreDescriptionKey);
  static const Key extTableKey = Key(ToolActionConstants.rustConfigExtTableKey);
  static const Key tomlPreviewKey =
      Key(ToolActionConstants.rustConfigTomlPreviewKey);
  static const Key inspectTomlTileKey = Key('rust_config_inspect_toml_tile');

  static Key provenanceBadgeKey(String key) =>
      Key('${ToolActionConstants.rustConfigProvenancePrefix}$key');
  static Key extRowKey(String key) =>
      Key('${ToolActionConstants.rustConfigExtRowKeyPrefix}$key');
  static Key extUndeclaredBadgeKey(String key) =>
      Key('${ToolActionConstants.rustConfigExtUndeclaredPrefix}$key');

  static bool _isDefaultLayer(String layer) {
    return layer == StringConstants.rustConfigDefaultLayerName ||
        layer == StringConstants.rustConfigDefaultLayerLegacyName ||
        layer == StringConstants.rustConfigDefaultLayerWire;
  }

  Widget _buildStoreBanner(ThemeData theme) {
    final String trimmed = storeDescription.trimLeft();
    final String bannerText =
        trimmed.startsWith(RustConfigOverviewCardConstants.storePrefixMatch)
            ? trimmed
            : '${StringConstants.storePrefix}$storeDescription';
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingFine,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.borderOpacityMedium,
        ),
        borderRadius: BorderRadius.circular(
          LayoutConstants.spacingSmall,
        ),
      ),
      child: SelectableText(
        bannerText,
        key: RustConfigOverviewCard.storeDescriptionKey,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }

  Widget _buildDefaultsExpansionTile(
    ThemeData theme,
    List<MapEntry<String, String>> defaultEntries, {
    required bool initiallyExpanded,
  }) {
    return Theme(
      data: theme.copyWith(dividerColor: Colors.transparent),
      child: ExpansionTile(
        tilePadding: EdgeInsets.zero,
        childrenPadding: const EdgeInsets.only(
          bottom: LayoutConstants.spacingSmall,
        ),
        maintainState: true,
        initiallyExpanded: initiallyExpanded,
        title: Text(
          '${RustConfigOverviewCardConstants.defaultsTitle} (${defaultEntries.length})',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        children: <Widget>[
          Align(
            alignment: Alignment.centerLeft,
            child: Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingFine,
              children: defaultEntries
                  .map(
                    (MapEntry<String, String> entry) => _buildProvenanceBadge(
                      theme,
                      entry,
                      isOverride: false,
                    ),
                  )
                  .toList(),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildExtEntryTile(
    ThemeData theme,
    ConfigExtEntryUiModel entry, {
    required bool isCompact,
  }) {
    final Widget? undeclaredBadge = !entry.isDeclared
        ? Container(
            key: RustConfigOverviewCard.extUndeclaredBadgeKey(
              entry.key,
            ),
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
              vertical: LayoutConstants.spacingFine,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.errorContainer,
              borderRadius: BorderRadius.circular(LayoutConstants.spacingSmall),
            ),
            child: Text(
              RustConfigOverviewCardConstants.extUndeclaredBadge,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
                fontWeight: FontWeight.bold,
              ),
            ),
          )
        : null;

    final Widget keyText = Text(
      entry.key,
      style: const TextStyle(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        fontWeight: FontWeight.w600,
      ),
    );

    return ListTile(
      key: RustConfigOverviewCard.extRowKey(entry.key),
      dense: true,
      title: isCompact && undeclaredBadge != null
          ? Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingFine,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: <Widget>[
                keyText,
                undeclaredBadge,
              ],
            )
          : keyText,
      subtitle: Text(
        entry.valueDisplay,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      ),
      trailing: isCompact ? null : undeclaredBadge,
    );
  }

  Widget _buildExtTableSection(ThemeData theme) {
    return Container(
      key: RustConfigOverviewCard.extTableKey,
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(
          LayoutConstants.spacingSmall,
        ),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool isCompact = constraints.maxWidth <
              LayoutConstants.rustConfigExtCompactBreakpoint;
          return Column(
            children: extEntries
                .map(
                  (ConfigExtEntryUiModel entry) => _buildExtEntryTile(
                    theme,
                    entry,
                    isCompact: isCompact,
                  ),
                )
                .toList(),
          );
        },
      ),
    );
  }

  Widget _buildTomlPreview(ThemeData theme) {
    return Theme(
      data: theme.copyWith(dividerColor: Colors.transparent),
      child: ExpansionTile(
        key: RustConfigOverviewCard.inspectTomlTileKey,
        tilePadding: EdgeInsets.zero,
        childrenPadding: const EdgeInsets.only(
          top: LayoutConstants.spacingExtraSmall,
        ),
        maintainState: true,
        title: Text(
          RustConfigOverviewCardConstants.inspectTomlTitle,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        children: <Widget>[
          Container(
            key: RustConfigOverviewCard.tomlPreviewKey,
            width: double.infinity,
            padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: ThemeConstants.borderOpacityStrong,
              ),
              borderRadius: BorderRadius.circular(
                LayoutConstants.spacingSmall,
              ),
            ),
            child: FlmHighlightedCodeView(
              filenameOrLang: 'agent.toml',
              code: toml,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final sortedEntries = provenance.entries.toList()
      ..sort((a, b) => a.key.compareTo(b.key));
    final activeOverrides =
        sortedEntries.where((entry) => !_isDefaultLayer(entry.value)).toList();
    final defaultEntries =
        sortedEntries.where((entry) => _isDefaultLayer(entry.value)).toList();

    return Card(
      key: RustConfigOverviewCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.settings_suggest_outlined,
              title: RustConfigOverviewCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildStoreBanner(theme),
            if (activeOverrides.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              Text(
                '${RustConfigOverviewCardConstants.activeOverridesTitle} (${activeOverrides.length})',
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Wrap(
                spacing: LayoutConstants.spacingSmall,
                runSpacing: LayoutConstants.spacingFine,
                children: activeOverrides
                    .map(
                      (MapEntry<String, String> entry) => _buildProvenanceBadge(
                        theme,
                        entry,
                        isOverride: true,
                      ),
                    )
                    .toList(),
              ),
            ],
            if (defaultEntries.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildDefaultsExpansionTile(
                theme,
                defaultEntries,
                initiallyExpanded: activeOverrides.isEmpty,
              ),
            ],
            if (extEntries.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              Text(
                RustConfigOverviewCardConstants.extTableTitle,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildExtTableSection(theme),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildTomlPreview(theme),
          ],
        ),
      ),
    );
  }

  Widget _buildProvenanceBadge(
    ThemeData theme,
    MapEntry<String, String> entry, {
    required bool isOverride,
  }) {
    final Color bg = isOverride
        ? theme.colorScheme.secondaryContainer
        : theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: ThemeConstants.configProvenanceAlpha,
          );
    final Color fg = isOverride
        ? theme.colorScheme.onSecondaryContainer
        : theme.colorScheme.onSurfaceVariant;

    return Container(
      key: RustConfigOverviewCard.provenanceBadgeKey(entry.key),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingCompact,
        vertical: LayoutConstants.spacingIntermediate,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        '${entry.key}: ${entry.value}',
        softWrap: true,
        style: theme.textTheme.labelSmall?.copyWith(
          color: fg,
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontWeight: isOverride ? FontWeight.w600 : FontWeight.w400,
        ),
      ),
    );
  }
}

/// Centralized layout strings and constants for [RustConfigOverviewCard].
abstract final class RustConfigOverviewCardConstants {
  static const String cardTitle = 'Configuration File';
  static const String cardSubtitle =
      'Export, import, or inspect your settings file';
  static const String inspectTomlTitle = 'View raw config';
  static const String activeOverridesTitle =
      StringConstants.rustConfigActiveOverridesTitle;
  static const String defaultsTitle = StringConstants.rustConfigDefaultsTitle;
  static const String extTableTitle = StringConstants.extTableTitle;
  static const String extUndeclaredBadge = StringConstants.extUndeclaredBadge;
  static const String storePrefixMatch = 'Store:';
}
