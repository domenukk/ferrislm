import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart' show kDebugMode;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/developer_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/router/app_router.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../chat/models/chat_message.dart';
import '../../../chat/models/message_stats.dart';
import '../../../chat/presentation/empty_chat_onboarding_coordinator.dart';
import '../../../chat/providers/chat_provider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../nerd_stats/presentation/turn_nerd_stats_modal.dart';
import '../../../nerd_stats/widgets/inference_speed_pill.dart';
import '../../../project/presentation/storage_analyzer_workbench.dart';
import '../../models/settings_state.dart';
import '../../providers/settings_load_state.dart';
import '../../providers/settings_provider.dart';
import '../../state_export_import_modal.dart';
import '../widgets/rust_config_overview_card.dart';
import '../widgets/settings_page_list.dart';
import '../widgets/storage_retention_card.dart';
import '../widgets/system_diagnostics_card.dart';
import '../widgets/trajectory_maintenance_card.dart';

/// Settings › Developer — live configuration file inspector, turn profiler &
/// expert heatmap, activity & alerts, storage retention, backups, and (in debug
/// builds) the demo backend switch.
class DeveloperSettingsPage extends ConsumerWidget {
  const DeveloperSettingsPage({super.key});

  static const MessageStats _unmeasuredTurnStats = MessageStats(
    tokensPerSecond: 0.0,
    totalDuration: Duration.zero,
  );

  static MessageStats? _resolveLatestMeasuredStats(List<ChatMessage> messages) {
    for (int i = messages.length - 1; i >= 0; i--) {
      final stats = messages[i].stats;
      if (stats != null) {
        return stats;
      }
    }
    return null;
  }

  static const double _maxDesktopDialogWidth = 680.0;

  static void _openStorageAnalyzerSheet(BuildContext context) {
    ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext sheetContext) {
        final ThemeData theme = Theme.of(sheetContext);
        return Dialog(
          backgroundColor: theme.colorScheme.surface,
          surfaceTintColor: Colors.transparent,
          insetPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingLarge,
          ),
          clipBehavior: Clip.antiAlias,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: _maxDesktopDialogWidth,
              maxHeight: MediaQuery.sizeOf(sheetContext).height *
                  LayoutConstants.modalSheetMaxHeightFraction,
            ),
            child: Scaffold(
              backgroundColor: theme.colorScheme.surface,
              appBar: AppBar(
                toolbarHeight: LayoutConstants.appBarCompactHeight,
                title: const Text(StorageAnalyzerConstants.workbenchTitle),
                leading: IconButton(
                  icon: const Icon(Icons.close_rounded),
                  onPressed: () => Navigator.of(sheetContext).pop(),
                ),
              ),
              body: const StorageAnalyzerWorkbench(),
            ),
          ),
        );
      },
    );
  }

  static void _openNotificationHistorySheet(BuildContext context) {
    ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext sheetContext) {
        final ThemeData theme = Theme.of(sheetContext);
        return Dialog(
          backgroundColor: theme.colorScheme.surface,
          surfaceTintColor: Colors.transparent,
          insetPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingLarge,
          ),
          clipBehavior: Clip.antiAlias,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: _maxDesktopDialogWidth,
              maxHeight: MediaQuery.sizeOf(sheetContext).height *
                  DeveloperSettingsConstants
                      .notificationHistorySheetHeightFraction,
            ),
            child: const NotificationHistoryDrawer(),
          ),
        );
      },
    );
  }

  static InferenceTelemetryEvent? _buildTelemetryEvent(
    MessageStats? latestStats,
    SettingsState settings,
  ) {
    if (latestStats == null) {
      return null;
    }
    return InferenceTelemetryEvent(
      prefillTokensPerSec: 0.0,
      timeToFirstTokenMs: latestStats.ttftMs,
      decodeTokensPerSec: latestStats.tokensPerSecond,
      msPerToken: latestStats.tokensPerSecond > 0
          ? 1000.0 / latestStats.tokensPerSecond
          : 0.0,
      vramUsedBytes: latestStats.peakVramBytes ?? 0,
      ramUsedBytes: latestStats.peakRssBytes ?? 0,
      backendLabel: settings.backendMode.compactDisplayName,
      expertCacheHitRate: null,
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final SettingsState settings = ref.watch(settingsProvider);
    final SettingsLoadState loadState = ref.watch(settingsLoadStateProvider);
    final notifier = ref.read(settingsProvider.notifier);
    final MessageStats? latestStats = ref.watch(
      chatProvider.select((s) => _resolveLatestMeasuredStats(s.messages)),
    );
    final notificationState = ref.watch(notificationCoordinatorProvider);
    final bool isEffectiveDemoMode = settings.demoMode ||
        ref.watch(backendServiceProvider) is SandboxCapableBackendService;
    final MessageStats modalStats = latestStats ?? _unmeasuredTurnStats;
    final InferenceTelemetryEvent? telemetryEvent = _buildTelemetryEvent(
      latestStats,
      settings,
    );

    return SettingsPageList(
      children: <Widget>[
        // Demo mode is a developer aid backed by a fake backend; it is never reachable in
        // release builds (see ConfigProjectionNotifier.toggleDemoMode).
        if (kDebugMode)
          Card(
            child: SwitchListTile(
              key: const Key(DeveloperSettingsConstants.demoModeSwitchKey),
              secondary: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.reasoningSpark,
                fallbackIcon: Icons.science_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
              title: const Text(StringConstants.demoModeTitle),
              subtitle: Text(
                isEffectiveDemoMode
                    ? StringConstants.demoModeActiveSubtitle
                    : StringConstants.demoModeDisabledSubtitle,
              ),
              value: isEffectiveDemoMode,
              onChanged: notifier.toggleDemoMode,
            ),
          ),
        _buildDeveloperToolsCard(
          context,
          ref,
          telemetryEvent,
          modalStats,
          notificationState.history.length,
        ),
        const SystemDiagnosticsCard(),
        const TrajectoryMaintenanceCard(),
        const StorageRetentionCard(),
        _buildQuickActionsCard(context, ref),
        // The canonical TOML rendering comes from Rust; until the first snapshot is in, the
        // ConfigLoadStateBanner above this page reports loading / failure instead.
        switch (loadState) {
          SettingsReady() => RustConfigOverviewCard(
              configPath: settings.rustConfigPath,
              storeDescription: settings.rustConfigStoreDescription,
              provenance: settings.rustConfigProvenance,
              toml: settings.rustConfigToml,
              extEntries: settings.extEntries,
            ),
          SettingsLoading() || SettingsLoadFailed() => const SizedBox.shrink(
              key: Key(DeveloperSettingsConstants.rustConfigOverviewPendingKey),
            ),
        },
      ],
    );
  }

  Widget _buildDeveloperToolsCard(
    BuildContext context,
    WidgetRef ref,
    InferenceTelemetryEvent? telemetryEvent,
    MessageStats modalStats,
    int notificationCount,
  ) {
    final Color mono = Theme.of(context).colorScheme.onSurfaceVariant;
    return Card(
      child: Column(
        children: <Widget>[
          ListTile(
            key: const Key(
              DeveloperSettingsConstants.openTurnNerdStatsButtonKey,
            ),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.moeRouter,
              fallbackIcon: Icons.grid_on_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: mono,
            ),
            title: const Text(
              DeveloperSettingsConstants.turnNerdStatsTitle,
            ),
            subtitle: telemetryEvent != null
                ? Padding(
                    padding: const EdgeInsets.only(
                      top: LayoutConstants.spacingTiny,
                    ),
                    child: Align(
                      alignment: Alignment.centerLeft,
                      child: InferenceSpeedPill(
                        telemetry: telemetryEvent,
                        onTap: () => TurnNerdStatsModal.show(
                          context,
                          modalStats,
                        ),
                      ),
                    ),
                  )
                : const Text(
                    DeveloperSettingsConstants.turnNerdStatsSubtitleEmpty,
                  ),
            trailing: const Icon(
              Icons.open_in_new_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onTap: () => TurnNerdStatsModal.show(context, modalStats),
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(
              DeveloperSettingsConstants.openNotificationHistoryButtonKey,
            ),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.bell,
              fallbackIcon: Icons.notifications_none_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: mono,
            ),
            title: Text(
              DeveloperSettingsConstants.notificationHistoryTitle(
                notificationCount,
              ),
              style: const TextStyle(
                fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
            subtitle: const Text(
              DeveloperSettingsConstants.notificationHistorySubtitle,
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => _openNotificationHistorySheet(context),
          ),
        ],
      ),
    );
  }

  Widget _buildQuickActionsCard(BuildContext context, WidgetRef ref) {
    final Color mono = Theme.of(context).colorScheme.onSurfaceVariant;
    return Card(
      key: const Key(DeveloperSettingsConstants.quickActionsCardKey),
      child: Column(
        children: <Widget>[
          ListTile(
            key: const Key(
              DeveloperSettingsConstants.exportImportStateButtonKey,
            ),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.transferArrows,
              fallbackIcon: Icons.import_export_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: mono,
            ),
            title: const Text(
              DeveloperSettingsConstants.exportImportStateTitle,
            ),
            subtitle: const Text(
              DeveloperSettingsConstants.exportImportStateSubtitle,
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => StateExportImportModal.show(context),
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(
              DeveloperSettingsConstants.openStorageAnalyzerButtonKey,
            ),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.memoryChip,
              fallbackIcon: Icons.pie_chart_outline_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: mono,
            ),
            title: const Text(
              DeveloperSettingsConstants.storageAnalyzerTitle,
            ),
            subtitle: const Text(
              DeveloperSettingsConstants.storageAnalyzerSubtitle,
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => _openStorageAnalyzerSheet(context),
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(
              DeveloperSettingsConstants.openOnboardingButtonKey,
            ),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.reasoningSpark,
              fallbackIcon: Icons.auto_fix_high_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: mono,
            ),
            title: const Text(
              DeveloperSettingsConstants.onboardingWizardTitle,
            ),
            subtitle: const Text(
              DeveloperSettingsConstants.onboardingWizardSubtitle,
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: () {
              final BuildContext rootContext =
                  Navigator.of(context, rootNavigator: true).context;
              final NavigatorState navigator = Navigator.of(context);
              if (navigator.canPop()) {
                navigator.pop();
              }
              ref.read(routerProvider.notifier).openChat(clearHistory: true);
              if (rootContext.mounted) {
                unawaited(showOnboardingWizardDialog(rootContext, ref));
              }
            },
          ),
        ],
      ),
    );
  }
}
