import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/agent_settings_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../chat/presentation/empty_chat_onboarding_coordinator.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/settings_category.dart';
import '../models/settings_search_entry.dart';
import '../providers/settings_category_provider.dart';
import 'pages/appearance_settings_page.dart';
import 'pages/assistant_settings_page.dart';
import 'pages/developer_settings_page.dart';
import 'pages/models_backend_settings_page.dart';
import 'pages/security_settings_page.dart';
import 'pages/tools_settings_page.dart';
import '../state_export_import_modal.dart';
import 'widgets/config_load_state_banner.dart';

export '../models/settings_search_entry.dart' show SettingsSearchEntry;

/// Settings shell: a category pane plus the selected category's page.
///
/// At or above [LayoutConstants.phoneBreakpoint] both are shown side by side;
/// below it the pane is the whole screen and a category pushes its page.
class SettingsScreen extends ConsumerWidget {
  const SettingsScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final SettingsCategory selected = ref.watch(settingsCategoryProvider);
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final MediaQueryData mediaQuery = MediaQuery.of(context);
    final bool isPhone =
        mediaQuery.size.width < LayoutConstants.phoneBreakpoint;

    return Scaffold(
      appBar: _buildAppBar(context, ref, isPhone),
      body: LayoutBuilder(
        builder: (context, constraints) {
          final bool isTwoPane =
              constraints.maxWidth >= LayoutConstants.phoneBreakpoint ||
                  (posture.hasHinge &&
                      constraints.maxWidth >=
                          LayoutConstants.foldableTwoPaneMinWidth);
          if (!isTwoPane) {
            return SettingsCategoryPane(
              selected: null,
              onSelect: (category) {
                ref.read(settingsCategoryProvider.notifier).state = category;
                Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) => SettingsCategoryScreen(category: category),
                  ),
                );
              },
            );
          }
          final bool isCompactTwoColumn =
              constraints.maxWidth < LayoutConstants.desktopBreakpoint;
          final double paneWidth = isCompactTwoColumn
              ? LayoutConstants.settingsCategoryPaneCompactWidth
              : LayoutConstants.settingsCategoryPaneWidth;
          final double containerGlobalLeft = resolveRightAnchoredGlobalLeft(
            mediaQuery,
            constraints.maxWidth,
          );

          return FoldableVerticalSplit(
            leftPaneKey: const Key(
              AgentSettingsConstants.settingsCategoryLeftPaneKey,
            ),
            fallbackLeftWidth: paneWidth,
            containerWidth: constraints.maxWidth,
            containerGlobalLeft: containerGlobalLeft,
            verticalHingeRect: posture.preferredVerticalDivision,
            isActiveFold: posture.isBookFolded,
            leftChild: SettingsCategoryPane(
              selected: selected,
              isCompact: isCompactTwoColumn,
              onSelect: (category) =>
                  ref.read(settingsCategoryProvider.notifier).state = category,
            ),
            rightChild: SettingsCategoryPage(category: selected),
          );
        },
      ),
    );
  }

  static const double _appBarActionIconSize = 20.0;

  PreferredSizeWidget _buildAppBar(
    BuildContext context,
    WidgetRef ref,
    bool isPhone,
  ) {
    final Color monochromeIconColor =
        Theme.of(context).colorScheme.onSurfaceVariant;
    return AppBar(
      automaticallyImplyLeading: false,
      leading: isPhone && ref.watch(routerProvider).history.isNotEmpty
          ? IconButton(
              key: const Key(AgentSettingsConstants.settingsBackButtonKey),
              tooltip: AgentSettingsConstants.settingsBackTooltip,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.arrowBack,
                fallbackIcon: Icons.arrow_back_rounded,
                size: _appBarActionIconSize,
                color: monochromeIconColor,
              ),
              onPressed: () => ref.read(routerProvider.notifier).pop(),
            )
          : null,
      title: Text(
        isPhone
            ? AgentSettingsConstants.settingsScreenCompactTitle
            : StringConstants.settingsTitle,
      ),
      actions: <Widget>[
        IconButton(
          key: const Key(AgentSettingsConstants.settingsOpenModelsButtonKey),
          tooltip: StringConstants.modelsTitle,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.modelsCube,
            fallbackIcon: Icons.hub_outlined,
            size: _appBarActionIconSize,
            color: monochromeIconColor,
          ),
          onPressed: () => ref.read(routerProvider.notifier).openModels(),
        ),
        IconButton(
          key: const Key(AgentSettingsConstants.settingsExportImportButtonKey),
          tooltip: AgentSettingsConstants.settingsExportImportTooltip,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.transferArrows,
            fallbackIcon: Icons.import_export,
            size: _appBarActionIconSize,
            color: monochromeIconColor,
          ),
          onPressed: () => StateExportImportModal.show(context),
        ),
        IconButton(
          key: const Key(
            AgentSettingsConstants.settingsLaunchOnboardingButtonKey,
          ),
          tooltip: AgentSettingsConstants.settingsLaunchOnboardingTooltip,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.compass,
            fallbackIcon: Icons.auto_fix_high_outlined,
            size: _appBarActionIconSize,
            color: monochromeIconColor,
          ),
          onPressed: () => unawaited(showOnboardingWizardDialog(context, ref)),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
      ],
    );
  }
}

/// Scrollable list of [SettingsCategory] entries with real-time dynamic search.
class SettingsCategoryPane extends ConsumerStatefulWidget {
  const SettingsCategoryPane({
    super.key,
    required this.selected,
    required this.onSelect,
    this.isCompact = false,
  });

  /// Highlighted category, or `null` when the pane is the whole screen.
  final SettingsCategory? selected;
  final ValueChanged<SettingsCategory> onSelect;
  final bool isCompact;

  @override
  ConsumerState<SettingsCategoryPane> createState() =>
      _SettingsCategoryPaneState();
}

class _SettingsCategoryPaneState extends ConsumerState<SettingsCategoryPane> {
  String _searchQuery = '';

  bool _matchesCategory(
    SettingsCategory category,
    String query,
    List<SettingsSearchEntry> dynamicCatalog,
  ) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    if (category.title.toLowerCase().contains(normalized) ||
        category.subtitle.toLowerCase().contains(normalized)) {
      return true;
    }
    return dynamicCatalog.any(
      (entry) =>
          entry.category == category &&
          (entry.title.toLowerCase().contains(normalized) ||
              entry.description.toLowerCase().contains(normalized)),
    );
  }

  void _handleSearchQueryChanged(String q) {
    setState(() => _searchQuery = q);
    if (widget.selected != null && q.trim().isNotEmpty) {
      final catalogForQuery = SettingsSearchEntry.buildDynamicCatalog(ref);
      final matching = SettingsCategory.values
          .where((cat) => _matchesCategory(cat, q, catalogForQuery))
          .toList(growable: false);
      if (matching.isNotEmpty && !matching.contains(widget.selected)) {
        widget.onSelect(matching.first);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String normalized = _searchQuery.trim().toLowerCase();
    final List<SettingsSearchEntry> dynamicCatalog = normalized.isEmpty
        ? const <SettingsSearchEntry>[]
        : SettingsSearchEntry.buildDynamicCatalog(ref);
    final List<SettingsCategory> filteredCategories = normalized.isEmpty
        ? SettingsCategory.values
        : SettingsCategory.values
            .where((cat) => _matchesCategory(cat, _searchQuery, dynamicCatalog))
            .toList(growable: false);
    final List<SettingsSearchEntry> matchingEntries = normalized.isEmpty
        ? const <SettingsSearchEntry>[]
        : dynamicCatalog
            .where(
              (e) =>
                  e.title.toLowerCase().contains(normalized) ||
                  e.description.toLowerCase().contains(normalized) ||
                  e.category.title.toLowerCase().contains(normalized),
            )
            .toList(growable: false);

    return ListView(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingSmall,
            0,
            LayoutConstants.spacingSmall,
            LayoutConstants.spacingSmall,
          ),
          child: UiSearchBar(
            searchFieldKey:
                const Key(AgentSettingsConstants.settingsSearchFieldKey),
            clearButtonKey:
                const Key(AgentSettingsConstants.settingsSearchClearButtonKey),
            hintText: widget.selected != null
                ? AgentSettingsConstants.settingsSearchTwoPaneHint
                : StringConstants.searchSettingsPlaceholder,
            query: _searchQuery,
            onQueryChanged: _handleSearchQueryChanged,
            matchCount: filteredCategories.length,
            totalCount: SettingsCategory.values.length,
            dense: true,
          ),
        ),
        if (filteredCategories.isEmpty)
          Padding(
            key: const Key(AgentSettingsConstants.settingsSearchEmptyKey),
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: Text(
              StringConstants.searchNoMatchingItems,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        for (final SettingsCategory category in filteredCategories)
          _buildCategoryTile(theme, category),
        if (matchingEntries.isNotEmpty)
          ..._buildMatchingEntriesSection(theme, matchingEntries),
      ],
    );
  }

  static const double _chevronIconSize = 18.0;

  Widget _buildCategoryLeadingIcon(
    ThemeData theme,
    SettingsCategory category,
    bool isSelected,
    double iconSize,
  ) {
    final IconData fallback =
        isSelected ? category.selectedIcon : category.icon;
    final Color iconColor = isSelected
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    return switch (category) {
      SettingsCategory.appearance => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.palette,
          fallbackIcon: fallback,
          size: iconSize,
          color: iconColor,
          isHighlighted: isSelected,
        ),
      SettingsCategory.modelsAndBackend => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.gpuSilicon,
          fallbackIcon: fallback,
          size: iconSize,
          color: iconColor,
          isHighlighted: isSelected,
        ),
      SettingsCategory.assistant => FlmNavIcon(
          glyph: FlmNavGlyph.chats,
          fallbackIcon: fallback,
          isSelected: isSelected,
          size: iconSize,
        ),
      SettingsCategory.toolsAndAgents => FlmNavIcon(
          glyph: FlmNavGlyph.agents,
          fallbackIcon: fallback,
          isSelected: isSelected,
          size: iconSize,
        ),
      SettingsCategory.securityAndPrivacy => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.shield,
          fallbackIcon: fallback,
          size: iconSize,
          color: iconColor,
          isHighlighted: isSelected,
        ),
      SettingsCategory.developer => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.memoryChip,
          fallbackIcon: fallback,
          size: iconSize,
          color: iconColor,
          isHighlighted: isSelected,
        ),
    };
  }

  Widget _buildCategoryTile(ThemeData theme, SettingsCategory category) {
    final bool isSelected = category == widget.selected;
    final double iconSize = widget.isCompact
        ? LayoutConstants.iconSizeMedium
        : LayoutConstants.iconSizeLarge;
    return ListTile(
      key: category.tileKey,
      dense: widget.isCompact,
      visualDensity:
          widget.isCompact ? VisualDensity.compact : VisualDensity.standard,
      contentPadding: widget.isCompact
          ? const EdgeInsets.symmetric(horizontal: LayoutConstants.spacingSmall)
          : null,
      selected: isSelected,
      selectedTileColor: theme.colorScheme.primary.withValues(
        alpha: ThemeConstants.tintOpacitySubtle,
      ),
      leading: _buildCategoryLeadingIcon(theme, category, isSelected, iconSize),
      title: Text(
        category.title,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: widget.isCompact ? theme.textTheme.bodyMedium : null,
      ),
      subtitle: widget.isCompact
          ? null
          : Text(
              category.subtitle,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontSize: LayoutConstants.fontSizeCaption,
                height: 1.25,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
      trailing: widget.selected == null
          ? OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronRight,
              fallbackIcon: Icons.chevron_right,
              size: _chevronIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            )
          : null,
      onTap: () => widget.onSelect(category),
    );
  }

  List<Widget> _buildMatchingEntriesSection(
    ThemeData theme,
    List<SettingsSearchEntry> matchingEntries,
  ) {
    return <Widget>[
      const Divider(height: LayoutConstants.spacingMedium),
      Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingMicro,
        ),
        child: Text(
          AgentSettingsConstants.matchingSettingsHeader(matchingEntries.length),
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.primary,
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
      for (final SettingsSearchEntry entry in matchingEntries)
        ListTile(
          dense: true,
          leading: Icon(
            entry.category.icon,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          title: Text(
            entry.title,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w600,
              height: 1.25,
            ),
          ),
          subtitle: Text(
            '${entry.category.title} • ${entry.description}',
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              height: 1.25,
            ),
          ),
          onTap: () => widget.onSelect(entry.category),
        ),
    ];
  }
}

/// Renders the page belonging to a [SettingsCategory] under the config store state banner.
class SettingsCategoryPage extends StatelessWidget {
  const SettingsCategoryPage({super.key, required this.category});

  final SettingsCategory category;

  @override
  Widget build(BuildContext context) {
    final Widget page = switch (category) {
      SettingsCategory.appearance => const AppearanceSettingsPage(),
      SettingsCategory.modelsAndBackend => const ModelsBackendSettingsPage(),
      SettingsCategory.assistant => const AssistantSettingsPage(),
      SettingsCategory.toolsAndAgents => const ToolsSettingsPage(),
      SettingsCategory.securityAndPrivacy => const SecuritySettingsPage(),
      SettingsCategory.developer => const DeveloperSettingsPage(),
    };
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        const ConfigLoadStateBanner(),
        Expanded(child: page),
      ],
    );
  }
}

/// Full-screen category page used on phones (pushed from the pane).
class SettingsCategoryScreen extends ConsumerStatefulWidget {
  const SettingsCategoryScreen({super.key, required this.category});

  final SettingsCategory category;

  @override
  ConsumerState<SettingsCategoryScreen> createState() =>
      _SettingsCategoryScreenState();
}

class _SettingsCategoryScreenState
    extends ConsumerState<SettingsCategoryScreen> {
  late SettingsCategory _activeCategory = widget.category;

  @override
  void didUpdateWidget(covariant SettingsCategoryScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.category != oldWidget.category) {
      _activeCategory = widget.category;
    }
  }

  @override
  Widget build(BuildContext context) {
    ref.listen<SettingsCategory>(settingsCategoryProvider, (previous, next) {
      if (previous != next && mounted) {
        setState(() => _activeCategory = next);
      }
    });
    return Scaffold(
      appBar: AppBar(
        leading: IconButton(
          tooltip: AgentSettingsConstants.settingsBackTooltip,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.arrowBack,
            fallbackIcon: Icons.arrow_back_rounded,
            size: SettingsScreen._appBarActionIconSize,
            color: Theme.of(context).colorScheme.onSurfaceVariant,
          ),
          onPressed: () => Navigator.of(context).maybePop(),
        ),
        title: Text(_activeCategory.title),
      ),
      body: SettingsCategoryPage(category: _activeCategory),
    );
  }
}

/// Typed Dart mirror of Rust `ConnectionSnippet` (`L114.E.2`).
///
/// Ensures "no API key exists" is represented as [ConnectionSnippetNeedsApiKey]
/// rather than a placeholder string (`flm_sk_token`).
sealed class ConnectionSnippet {
  const ConnectionSnippet();

  static const String defaultCreateKeyAction = 'Create API Key';

  factory ConnectionSnippet.fromConfiguredKey({
    required String url,
    required String? keyName,
  }) {
    if (keyName == null || keyName.trim().isEmpty) {
      return const ConnectionSnippetNeedsApiKey();
    }
    return ConnectionSnippetReady(url: url, keyName: keyName.trim());
  }
}

/// Connection snippet when at least one named API key is configured (`L114.E.2`).
final class ConnectionSnippetReady extends ConnectionSnippet {
  const ConnectionSnippetReady({required this.url, required this.keyName});

  final String url;
  final String keyName;
}

/// Connection snippet state when zero API keys exist (`L114.E.2`).
final class ConnectionSnippetNeedsApiKey extends ConnectionSnippet {
  const ConnectionSnippetNeedsApiKey({
    this.createKeyAction = ConnectionSnippet.defaultCreateKeyAction,
  });

  final String createKeyAction;
}

/// Renders [ConnectionSnippetNeedsApiKey] as an actionable `Create API Key` affordance
/// instead of a copy-paste snippet with a non-authenticating token (`L114.E.2`).
class ConnectionSnippetView extends StatelessWidget {
  const ConnectionSnippetView({
    super.key,
    required this.snippet,
    this.onCreateApiKey,
  });

  final ConnectionSnippet snippet;
  final VoidCallback? onCreateApiKey;

  static String _normalizeCreateActionLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.startsWith('[+') && trimmed.endsWith(']')) {
      return trimmed.substring(2, trimmed.length - 1).trim();
    }
    return trimmed;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return switch (snippet) {
      ConnectionSnippetReady(:final String url, :final String keyName) =>
        ListTile(
          key: const Key(AgentSettingsConstants.connectionSnippetReadyKey),
          leading: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.shield,
            fallbackIcon: Icons.vpn_key_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          title: Text(
            AgentSettingsConstants.connectionSnippetReadyTitle(keyName),
          ),
          subtitle: SelectableText(
            AgentSettingsConstants.connectionSnippetExportCommand(url),
          ),
        ),
      ConnectionSnippetNeedsApiKey(:final String createKeyAction) =>
        LayoutBuilder(
          key: const Key(AgentSettingsConstants.connectionSnippetNeedsKeyKey),
          builder: (BuildContext context, BoxConstraints constraints) {
            final Widget actionButton = FilledButton.tonalIcon(
              key: const Key(
                AgentSettingsConstants.connectionSnippetCreateKeyActionKey,
              ),
              onPressed: onCreateApiKey,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.plus,
                fallbackIcon: Icons.add_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.onSecondaryContainer,
              ),
              label: Text(_normalizeCreateActionLabel(createKeyAction)),
            );
            if (constraints.maxWidth < LayoutConstants.heartbeatBreakpoint) {
              return Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    const Row(
                      children: <Widget>[
                        OnboardingSvgIcon(
                          glyph: OnboardingSvgGlyph.shield,
                          fallbackIcon: Icons.key_off_outlined,
                          size: LayoutConstants.iconSizeMedium,
                        ),
                        SizedBox(width: LayoutConstants.spacingSmall),
                        Expanded(
                          child: Text(
                            AgentSettingsConstants
                                .connectionSnippetNeedsKeyTitle,
                            style: TextStyle(fontWeight: FontWeight.w600),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Text(
                      AgentSettingsConstants.connectionSnippetNeedsKeySubtitle,
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                    const SizedBox(height: LayoutConstants.spacingSmall),
                    actionButton,
                  ],
                ),
              );
            }
            return ListTile(
              leading: const OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.shield,
                fallbackIcon: Icons.key_off_outlined,
                size: LayoutConstants.iconSizeMedium,
              ),
              title: const Text(
                AgentSettingsConstants.connectionSnippetNeedsKeyTitle,
              ),
              subtitle: const Text(
                AgentSettingsConstants.connectionSnippetNeedsKeySubtitle,
              ),
              trailing: actionButton,
            );
          },
        ),
    };
  }
}
