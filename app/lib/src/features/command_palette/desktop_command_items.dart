import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/command_palette_constants.dart';
import '../../core/notifications/modal_gate.dart';
import '../../core/router/app_router.dart';
import '../../core/router/route_paths.dart';
import '../../core/theme/theme_provider.dart';
import '../../core/utils/platform_utils.dart';
import '../chat/presentation/search_modal.dart';
import '../chat/providers/chat_provider.dart';
import '../composer/models/thinking_mode.dart';
import '../composer/providers/composer_provider.dart';
import '../layout/providers/desktop_layout_provider.dart';
import '../settings/presentation/tune_assistant_sheet.dart';
import '../terminal/widgets/terminal_scrollback_body.dart'
    show InlineTasksTerminalRegistry;
import 'goal_setup_sheet.dart';

/// Categorized action item in the Desktop Command Palette.
class DesktopCommandItem {
  final String id;
  final String title;
  final String subtitle;
  final String category;
  final String? shortcutBadge;
  final IconData icon;
  final bool isDestructive;
  final List<String> keywords;
  final VoidCallback onExecute;

  const DesktopCommandItem({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.category,
    required this.icon,
    required this.onExecute,
    this.shortcutBadge,
    this.isDestructive = false,
    this.keywords = const <String>[],
  });

  /// Whether the category badge adds non-redundant context next to [title].
  bool get shouldShowCategoryBadge =>
      !(title.startsWith(CommandPaletteConstants.workbenchTitlePrefix) &&
          category == CommandPaletteConstants.categoryWorkbench);

  bool matches(String query) {
    if (query.isEmpty) return true;
    final tokens = query
        .split(RegExp(r'\s+'))
        .where((t) => t.isNotEmpty)
        .map((t) => t.replaceAll(RegExp(r'[^\w/]'), ''))
        .where((t) => t.isNotEmpty)
        .toList();

    if (tokens.isEmpty) return true;

    final lowerTitle = title.toLowerCase();
    final lowerSub = subtitle.toLowerCase();
    final lowerCat = category.toLowerCase();
    final lowerKw = keywords.map((k) => k.toLowerCase()).toList();

    for (final token in tokens) {
      final tokenSingular = (token.length > 3 && token.endsWith('s'))
          ? token.substring(0, token.length - 1)
          : token;
      final tokenPlural = token.endsWith('s') ? token : '${token}s';

      final tokenMatches = lowerTitle.contains(token) ||
          lowerTitle.contains(tokenSingular) ||
          lowerSub.contains(token) ||
          lowerSub.contains(tokenSingular) ||
          lowerCat.contains(token) ||
          lowerCat.contains(tokenSingular) ||
          lowerKw.any(
            (k) =>
                k.contains(token) ||
                k.contains(tokenSingular) ||
                k.contains(tokenPlural) ||
                token.contains(k) ||
                tokenSingular.contains(k),
          );

      if (!tokenMatches) {
        return false;
      }
    }
    return true;
  }
}

/// Builds the full catalog of desktop command palette items.
List<DesktopCommandItem> buildDesktopCommandItems(
  BuildContext context,
  WidgetRef ref,
) {
  final layoutNotifier = ref.read(desktopLayoutProvider.notifier);
  final composerNotifier = ref.read(composerProvider.notifier);
  final currentThinking = ref.watch(
    composerProvider.select((s) => s.thinkingMode),
  );
  final chatNotifier = ref.read(chatProvider.notifier);
  final routerNotifier = ref.read(routerProvider.notifier);

  return <DesktopCommandItem>[
    ..._buildWorkbenchTabItems(context, ref, layoutNotifier, routerNotifier),
    ..._buildSlashCommandItems(
      context,
      layoutNotifier,
      chatNotifier,
      routerNotifier,
      currentThinking,
    ),
    ..._buildModelControlItems(
      context,
      composerNotifier,
      currentThinking,
      routerNotifier,
    ),
    ..._buildWorkspaceLayoutItems(
      context,
      ref,
      layoutNotifier,
      routerNotifier,
    ),
  ];
}

List<DesktopCommandItem> _buildWorkbenchTabItems(
  BuildContext context,
  WidgetRef ref,
  DesktopLayoutNotifier layoutNotifier,
  AppRouterNotifier routerNotifier,
) {
  return <DesktopCommandItem>[
    for (final tab in DesktopWorkbenchTab.values)
      DesktopCommandItem(
        id: 'tab_${tab.name}',
        title: 'Workbench: ${tab.label}',
        subtitle: tab.tooltip.replaceAll(' (${tab.shortcutLabel})', ''),
        category: CommandPaletteConstants.categoryWorkbench,
        shortcutBadge: tab.shortcutLabel,
        icon: tab.icon,
        keywords: _workbenchTabKeywords(tab),
        onExecute: () {
          Navigator.of(context).pop();
          routerNotifier.openChat();
          layoutNotifier.selectTab(tab);
        },
      ),
    DesktopCommandItem(
      id: 'toggle_workspace_shell',
      title: 'Workbench: Toggle Shell',
      subtitle: 'Open or close the dockable resizable workspace shell',
      category: CommandPaletteConstants.categoryWorkbench,
      shortcutBadge: PlatformUtils.formatShortcut('`'),
      icon: Icons.terminal_rounded,
      keywords: const <String>[
        'shell',
        'terminal',
        'bash',
        'sh',
        'cli',
        'console',
        'repl',
        'python',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        final AppRoute currentRoute = ref.read(routerProvider).currentRoute;
        final bool shellHiddenOnRoute =
            InlineTasksTerminalRegistry.isBottomShellSuppressedForRoute(
          currentRoute,
        );
        if (shellHiddenOnRoute) {
          routerNotifier.openChat();
          if (!ref.read(desktopLayoutProvider).isShellOpen) {
            layoutNotifier.toggleShell();
          }
        } else {
          layoutNotifier.toggleShell();
        }
      },
    ),
  ];
}

List<String> _workbenchTabKeywords(DesktopWorkbenchTab tab) {
  return switch (tab) {
    DesktopWorkbenchTab.studio => const <String>[
        'studio',
        'artifacts',
        'overview',
        'pane',
        'panel',
      ],
    DesktopWorkbenchTab.files => const <String>[
        'files',
        'file',
        'explorer',
        'workspace',
        'browser',
        'tree',
        'pins',
        'context',
      ],
    DesktopWorkbenchTab.diffReview => const <String>[
        'diff',
        'diffs',
        'review',
        'changes',
        'patch',
        'git',
        'inspect',
      ],
    DesktopWorkbenchTab.timeline => const <String>[
        'timeline',
        'branch',
        'tree',
        'history',
        'checkpoints',
        'graph',
      ],
    DesktopWorkbenchTab.swarm => const <String>[
        'swarm',
        'agents',
        'agent',
        'supervisor',
        'subagents',
        'workers',
      ],
    DesktopWorkbenchTab.telemetry => const <String>[
        'telemetry',
        'stats',
        'moe',
        'gpu',
        'routing',
        'heatmap',
        'mcp',
        'metrics',
        'performance',
      ],
  };
}

List<DesktopCommandItem> _buildSlashCommandItems(
  BuildContext context,
  DesktopLayoutNotifier layoutNotifier,
  ChatNotifier chatNotifier,
  AppRouterNotifier routerNotifier,
  ThinkingMode currentThinking,
) {
  return <DesktopCommandItem>[
    ..._buildReviewSlashCommandItems(
      context,
      layoutNotifier,
      chatNotifier,
      routerNotifier,
      currentThinking,
    ),
    ..._buildExecutionSlashCommandItems(
      context,
      chatNotifier,
      routerNotifier,
      currentThinking,
    ),
  ];
}

List<DesktopCommandItem> _buildReviewSlashCommandItems(
  BuildContext context,
  DesktopLayoutNotifier layoutNotifier,
  ChatNotifier chatNotifier,
  AppRouterNotifier routerNotifier,
  ThinkingMode currentThinking,
) {
  return <DesktopCommandItem>[
    DesktopCommandItem(
      id: CommandPaletteConstants.slashDiffCommandId,
      title: '/diff — Inspect Agent Code Diffs',
      subtitle: 'Open the Diffs & Review workbench panel',
      category: CommandPaletteConstants.categoryCommands,
      shortcutBadge: PlatformUtils.formatShortcut('3'),
      icon: Icons.difference_outlined,
      keywords: const <String>[
        'diff',
        'diffs',
        'inspect',
        'code',
        'patch',
        'review',
        'changes',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.selectTab(DesktopWorkbenchTab.diffReview);
      },
    ),
    DesktopCommandItem(
      id: 'slash_review',
      title: '/review — AI Code & Turn Review',
      subtitle: 'Run automated review diff analysis on recent turns',
      category: CommandPaletteConstants.categoryCommands,
      icon: Icons.rate_review_outlined,
      keywords: const <String>[
        'review',
        'diff',
        'diffs',
        'code',
        'analysis',
        'turns',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.selectTab(DesktopWorkbenchTab.diffReview);
        chatNotifier.sendMessage(
          '/review',
          const [],
          thinkingMode: currentThinking,
        );
      },
    ),
    DesktopCommandItem(
      id: CommandPaletteConstants.slashAgentsCommandId,
      title: '/agents — Multi-Agent Swarm Supervisor',
      subtitle: 'Inspect active sub-agent tree, token budgets, and controls',
      category: CommandPaletteConstants.categoryCommands,
      shortcutBadge: PlatformUtils.formatShortcut('5'),
      icon: Icons.hub_outlined,
      keywords: const <String>[
        'agents',
        'agent',
        'swarm',
        'supervisor',
        'subagent',
        'budget',
        'workers',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.selectTab(DesktopWorkbenchTab.swarm);
      },
    ),
  ];
}

List<DesktopCommandItem> _buildExecutionSlashCommandItems(
  BuildContext context,
  ChatNotifier chatNotifier,
  AppRouterNotifier routerNotifier,
  ThinkingMode currentThinking,
) {
  return <DesktopCommandItem>[
    DesktopCommandItem(
      id: 'slash_goal',
      title: '/goal — Configure Autonomous Goal & Budget',
      subtitle: 'Set token/time budgets for unattended multi-turn execution',
      category: CommandPaletteConstants.categoryCommands,
      icon: Icons.flag_outlined,
      keywords: const <String>[
        'goal',
        'budget',
        'tokens',
        'timeout',
        'autonomous',
        'unattended',
      ],
      onExecute: () {
        final NavigatorState nav = Navigator.of(context);
        final BuildContext hostCtx = nav.context;
        nav.pop();
        routerNotifier.openChat();
        if (!hostCtx.mounted) return;
        ModalGate.show<void>(
          context: hostCtx,
          builder: (ctx) => Align(
            alignment: Alignment.bottomCenter,
            child: GoalSetupSheet(
              onSubmit: (tokens, mins, stop) {
                Navigator.of(ctx).pop();
                routerNotifier.openChat();
                chatNotifier.sendMessage(
                  CommandPaletteConstants.formatGoalSetSlashCommand(
                    tokens: tokens,
                    mins: mins,
                    stop: stop,
                  ),
                  const [],
                  thinkingMode: currentThinking,
                );
              },
            ),
          ),
        );
      },
    ),
    DesktopCommandItem(
      id: 'slash_compact',
      title: '/compact — Compact Conversation Context',
      subtitle: 'Summarize older messages to free up context space',
      category: CommandPaletteConstants.categoryCommands,
      icon: Icons.compress_rounded,
      isDestructive: true,
      keywords: const <String>[
        'compact',
        'summarize',
        'context',
        'kv',
        'cache',
        'memory',
        'clean',
        'evict',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        chatNotifier.sendMessage(
          '/compact',
          const [],
          thinkingMode: currentThinking,
        );
      },
    ),
  ];
}

List<DesktopCommandItem> _buildModelControlItems(
  BuildContext context,
  ComposerNotifier composerNotifier,
  ThinkingMode currentThinking,
  AppRouterNotifier routerNotifier,
) {
  return <DesktopCommandItem>[
    DesktopCommandItem(
      id: 'cycle_thinking',
      title: 'Cycle Thinking Mode (Current: ${currentThinking.displayName})',
      subtitle: 'Switch between Fast, Auto, and Deep thinking',
      category: CommandPaletteConstants.categoryModel,
      icon: Icons.psychology_outlined,
      keywords: const <String>[
        'thinking',
        'think',
        'reasoning',
        'auto',
        'deep',
        'fast',
        'budget',
        'mode',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        composerNotifier.setThinkingMode(currentThinking.next);
      },
    ),
    DesktopCommandItem(
      id: 'tune_assistant',
      title: CommandPaletteConstants.tuneAssistantTitle,
      subtitle: 'Configure active model, temperature, and system prompt',
      category: CommandPaletteConstants.categoryModel,
      icon: Icons.tune_rounded,
      keywords: const <String>[
        'tune',
        'assistant',
        'model',
        'models',
        'settings',
        'temperature',
        'system',
        'prompt',
        'config',
        'preferences',
      ],
      onExecute: () {
        final NavigatorState nav = Navigator.of(context);
        final BuildContext hostCtx = nav.context;
        nav.pop();
        if (!hostCtx.mounted) return;
        TuneAssistantSheet.show(hostCtx);
      },
    ),
    DesktopCommandItem(
      id: 'open_model_hub',
      title: 'Open Model Manager Hub',
      subtitle: 'Download, quantize, or inspect local & remote checkpoints',
      category: CommandPaletteConstants.categoryModel,
      icon: Icons.storage_rounded,
      keywords: const <String>[
        'models',
        'model',
        'hub',
        'manager',
        'download',
        'checkpoints',
        'weights',
        'quantize',
        'hf',
        'huggingface',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.navigateTo(AppRoute.models);
      },
    ),
  ];
}

List<DesktopCommandItem> _buildWorkspaceLayoutItems(
  BuildContext context,
  WidgetRef ref,
  DesktopLayoutNotifier layoutNotifier,
  AppRouterNotifier routerNotifier,
) {
  return <DesktopCommandItem>[
    ..._buildSidebarToggleItems(context, layoutNotifier, routerNotifier),
    ..._buildWorkspaceUtilityItems(context, ref),
  ];
}

List<DesktopCommandItem> _buildSidebarToggleItems(
  BuildContext context,
  DesktopLayoutNotifier layoutNotifier,
  AppRouterNotifier routerNotifier,
) {
  return <DesktopCommandItem>[
    DesktopCommandItem(
      id: 'toggle_focus_mode',
      title: 'Toggle Focus Mode (Zen View)',
      subtitle: 'Collapse or restore both left and right sidebars',
      category: CommandPaletteConstants.categoryWorkspace,
      icon: Icons.fullscreen_rounded,
      keywords: const <String>[
        'focus',
        'zen',
        'fullscreen',
        'distraction',
        'hide',
        'sidebars',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.toggleFocusMode();
      },
    ),
    DesktopCommandItem(
      id: 'toggle_left_rail',
      title: 'Toggle Left Conversation Sidebar',
      subtitle: 'Show or hide the conversation history rail',
      category: CommandPaletteConstants.categoryWorkspace,
      shortcutBadge: PlatformUtils.formatShortcut('B'),
      icon: Icons.view_sidebar_outlined,
      keywords: const <String>[
        'left',
        'sidebar',
        'rail',
        'conversations',
        'history',
        'toggle',
        'chats',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.toggleLeft();
      },
    ),
    DesktopCommandItem(
      id: 'toggle_right_workbench',
      title: 'Toggle Right Desktop Workbench',
      subtitle: 'Show or hide the right inspector & Studio panel',
      category: CommandPaletteConstants.categoryWorkspace,
      shortcutBadge: PlatformUtils.formatShortcut('J'),
      icon: Icons.vertical_split_outlined,
      keywords: const <String>[
        'right',
        'workbench',
        'inspector',
        'sidebar',
        'toggle',
        'studio',
        'pane',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        routerNotifier.openChat();
        layoutNotifier.toggleRight();
      },
    ),
  ];
}

List<DesktopCommandItem> _buildWorkspaceUtilityItems(
  BuildContext context,
  WidgetRef ref,
) {
  return <DesktopCommandItem>[
    DesktopCommandItem(
      id: 'search_conversations',
      title: 'Search Conversations & Messages',
      subtitle: 'Full-text search across all chat transcripts',
      category: CommandPaletteConstants.categoryWorkspace,
      shortcutBadge: PlatformUtils.formatShortcut('F'),
      icon: Icons.search_rounded,
      keywords: const <String>[
        'search',
        'find',
        'conversations',
        'messages',
        'transcripts',
        'history',
        'query',
      ],
      onExecute: () {
        final NavigatorState nav = Navigator.of(context);
        final BuildContext hostCtx = nav.context;
        nav.pop();
        if (!hostCtx.mounted) return;
        SearchModal.show(hostCtx);
      },
    ),
    DesktopCommandItem(
      id: 'toggle_theme',
      title: 'Toggle Dark / Light Theme',
      subtitle: 'Switch between dark and light theme',
      category: CommandPaletteConstants.categoryWorkspace,
      icon: Icons.brightness_6_outlined,
      keywords: const <String>[
        'theme',
        'dark',
        'light',
        'mode',
        'color',
        'brightness',
        'appearance',
        'oxblood',
      ],
      onExecute: () {
        Navigator.of(context).pop();
        ref.read(themeModeProvider.notifier).toggleTheme();
      },
    ),
  ];
}
