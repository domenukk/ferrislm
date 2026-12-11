part of 'desktop_inspector.dart';

/// Tab content coordinator and telemetry tab builder for [DesktopInspector].
extension _DesktopInspectorTabsExt on _DesktopInspectorState {
  Widget _buildActiveTabContent(
    BuildContext context,
    ThemeData theme,
    DesktopWorkbenchTab activeTab,
    StudioState studio,
    List<ChatMessage> messages,
  ) {
    switch (activeTab) {
      case DesktopWorkbenchTab.studio:
        // The tab strip already says Studio, so this action is the only thing
        // the workbench adds. StudioScreen draws a header with room for it;
        // the embedded artifact workbench does not, and gets a band.
        final Widget openFullScreenButton = TextButton.icon(
          key: const Key('desktop_inspector_open_fullscreen_studio_button'),
          icon: const Icon(Icons.open_in_full_rounded, size: 14.0),
          label: const Text(StringConstants.openFullScreen),
          style: TextButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: const EdgeInsets.symmetric(horizontal: 4.0),
          ),
          onPressed: () => ref.read(routerProvider.notifier).openStudio(),
        );
        final openArtifact = studio.activeArtifact;
        if (openArtifact == null) {
          return StudioScreen(trailingAction: openFullScreenButton);
        }
        return StudioWorkbench(
          artifact: openArtifact,
          onTriggerRepair: (String prompt) {
            final thinking = ref.read(composerProvider).thinkingMode;
            ref.read(chatProvider.notifier).sendMessage(
                  prompt,
                  const [],
                  thinkingMode: thinking,
                );
            if (ref.read(routerProvider).isSecondaryRoute) {
              ref.read(routerProvider.notifier).openChat();
            }
          },
          onClose: () {
            ref.read(studioProvider.notifier).closeStudio();
            ref
                .read(desktopLayoutProvider.notifier)
                .selectTab(DesktopWorkbenchTab.files);
          },
        );

      case DesktopWorkbenchTab.files:
        final bool shellOpen = ref.watch(
          desktopLayoutProvider.select((DesktopLayoutState s) => s.isShellOpen),
        );
        return WorkspaceBrowser(
          embeddedInInspector: true,
          externalTerminalActive: shellOpen,
          onToggleTerminalOverride: () =>
              ref.read(desktopLayoutProvider.notifier).toggleShell(),
        );

      case DesktopWorkbenchTab.diffReview:
        return _buildDiffReviewTab(context, theme, messages);

      case DesktopWorkbenchTab.timeline:
        return _buildTimelineTab(context, theme, messages);

      case DesktopWorkbenchTab.swarm:
        return _buildSwarmTab(context, theme);

      case DesktopWorkbenchTab.telemetry:
        return _buildTelemetryTab(theme);
    }
  }

  Widget _buildTelemetryTab(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: 0.25,
          ),
          child: Row(
            children: <Widget>[
              Expanded(
                child: SegmentedButton<bool>(
                  showSelectedIcon: false,
                  segments: const <ButtonSegment<bool>>[
                    ButtonSegment<bool>(
                      value: false,
                      icon: Icon(Icons.analytics_outlined, size: 13.0),
                      label: Text(
                        'Engine & MoE',
                        style: TextStyle(fontSize: 11.0),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    ButtonSegment<bool>(
                      value: true,
                      icon: Icon(Icons.sync_alt_rounded, size: 13.0),
                      label: Text(
                        'MCP Traffic',
                        style: TextStyle(fontSize: 11.0),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ],
                  selected: <bool>{_showMcpTrafficInTelemetry},
                  onSelectionChanged: (set) {
                    _setShowMcpTrafficInTelemetry(set.first);
                  },
                  style: ButtonStyle(
                    visualDensity: VisualDensity.compact,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    padding: WidgetStateProperty.all(
                      const EdgeInsets.symmetric(
                        horizontal: 6.0,
                        vertical: 2.0,
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        const Divider(height: 1.0),
        Expanded(
          child: _showMcpTrafficInTelemetry
              ? McpTrafficInspectorSheet(
                  logs: ref.watch(mcpTrafficLogsProvider).value ??
                      const <McpRpcLogEntry>[],
                )
              : const NerdStatsPanel(),
        ),
      ],
    );
  }
}
