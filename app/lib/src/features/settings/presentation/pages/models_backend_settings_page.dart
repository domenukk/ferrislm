import 'dart:async' show unawaited;
import 'dart:math' as math;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/models_backend_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/router/app_router.dart';
import '../../../../rust/api/mirror/models.dart';
import '../../../../rust/api/system.dart' as frb_system;
import '../../../benchmark/presentation/model_benchmark_sheet.dart';
import '../../../model/models/model_item.dart';
import '../../../model/presentation/cloud_tier_controls.dart';
import '../../../model/presentation/model_training_studio_sheet.dart';
import '../../../model/presentation/widgets/model_delete_confirmation.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../providers/settings_provider.dart';
import '../adapters_screen.dart';
import '../backend_picker.dart';
import '../context_window_selector.dart';
import '../memory_budget_card.dart';
import '../storage_gauge.dart';
import '../widgets/adapters_and_placement_card.dart';
import '../widgets/cpu_execution_config_card.dart';
import '../widgets/engine_moe_config_card.dart';
import '../widgets/generation_sampling_card.dart';
import '../widgets/hub_config_card.dart';
import '../widgets/orchestrator_subagent_mode_card.dart';
import '../widgets/scheduling_config_card.dart';
import '../widgets/settings_page_list.dart';
import '../widgets/speculative_decoding_card.dart';

/// Settings › Models & Hardware — unified local & remote model list, inference backend picker,
/// per-model tier tags (`Tiny`, `Small`, `Large`, `Remote Small`, `Remote Large`),
/// per-model context windows, unified hardware/memory budgets, Hugging Face Hub mirror & parallelism (`[hub]`),
/// LoRA adapters, fine-tuning studio, hardware TPS benchmark, allowed-model governance, and storage analyzer.
class ModelsBackendSettingsPage extends ConsumerStatefulWidget {
  const ModelsBackendSettingsPage({super.key});

  @override
  ConsumerState<ModelsBackendSettingsPage> createState() =>
      _ModelsBackendSettingsPageState();
}

typedef _UnifiedModelEntry = ({
  String id,
  String name,
  String subtitle,
  bool isRemote,
  bool isOsSystem,
});

class _ModelsBackendSettingsPageState
    extends ConsumerState<ModelsBackendSettingsPage> {
  bool _showAllTierModels = true;
  frb_system.DeviceTelemetrySnapshot? _deviceTelemetry;

  @override
  void initState() {
    super.initState();
    unawaited(_hydrateDeviceTelemetry());
  }

  Future<void> _hydrateDeviceTelemetry() async {
    try {
      final frb_system.DeviceTelemetrySnapshot snapshot =
          await frb_system.refreshDeviceTelemetry();
      if (mounted) {
        setState(() {
          _deviceTelemetry = snapshot;
        });
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ModelsBackendSettingsPage] refreshDeviceTelemetry skipped: $err\n$stackTrace',
      );
    }
  }

  Future<void> _handleRemoveRemoteModel(
    BuildContext context,
    _UnifiedModelEntry entry,
  ) async {
    final ModelManagerState catalogue = ref.read(modelManagerProvider);
    final ModelItem target =
        catalogue.models.where((ModelItem m) => m.id == entry.id).firstOrNull ??
            ModelItem(
              id: entry.id,
              name: entry.name,
              description: entry.subtitle,
              sizeBytes: 0,
              status: ModelStatus.ready,
              runtimeFamily: ModelRuntimeFamilyKind.cloudApi,
              capabilities: const ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsThinking: false,
                supportsTools: false,
              ),
            );
    await confirmAndDeleteModels(context, ref, <ModelItem>[target]);
  }

  void _openAddRemoteModelDialog(BuildContext context) {
    AddCloudModelDialog.show(context);
  }

  List<_UnifiedModelEntry> _buildUnifiedModels(ThemeData theme) {
    final catalogue = ref.watch(modelManagerProvider);
    final tierState = ref.watch(unifiedTierCatalogueProvider);
    return <_UnifiedModelEntry>[
      for (final m in catalogue.models)
        if ((m.isInstalled || m.isReady || m.id.startsWith('cloud:')) &&
            (!m.id.startsWith('os/') ||
                (tierState.osSystemModelsEnabled[m.id] ?? true)) &&
            isOsModelAvailableOnPlatform(m.id, theme.platform))
          (
            id: m.id,
            name: tierState.cloudCatalogueModels[m.id] ?? m.name,
            subtitle: m.description,
            isRemote: m.id.startsWith('cloud:'),
            isOsSystem: m.id.startsWith('os/'),
          ),
      for (final entry in tierState.cloudCatalogueModels.entries)
        if (!catalogue.models.any((m) => m.id == entry.key))
          (
            id: entry.key,
            name: entry.value,
            subtitle:
                ModelsBackendConstants.remoteApiEndpointSubtitle(entry.key),
            isRemote: true,
            isOsSystem: false,
          ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final settings = ref.watch(settingsProvider);
    final notifier = ref.read(settingsProvider.notifier);
    final catalogue = ref.watch(modelManagerProvider);
    final ThemeData theme = Theme.of(context);

    final int installedModelBytes = catalogue.models
        .where((m) => m.isInstalled || m.isReady)
        .fold<int>(0, (int sum, m) => sum + m.sizeBytes);
    final int effectiveUsedBytes = installedModelBytes > 0
        ? installedModelBytes
        : (catalogue.usedDiskBytes > 0
            ? catalogue.usedDiskBytes
            : settings.storageUsageBytes);

    final List<_UnifiedModelEntry> unifiedModels = _buildUnifiedModels(theme);

    return SettingsPageList(
      children: <Widget>[
        _buildModelsQuickHubCard(context, theme, unifiedModels),
        _buildUnifiedModelTierListCard(context, theme, unifiedModels),
        const OrchestratorSubagentModeCard(
          collapsible: true,
          initiallyExpanded: false,
        ),
        BackendPicker(
          isRemote: settings.isRemoteBackend,
          selectedMode: settings.backendMode,
          remoteUrl: settings.remoteUrl,
          bearerToken: settings.bearerToken,
          remoteModel: settings.remoteDefaultModel,
          remoteProvider: settings.remoteProvider,
          onToggleRemote: notifier.toggleRemoteBackend,
          onSelectMode: notifier.setBackendMode,
          onUrlChanged: notifier.setRemoteUrl,
          onTokenChanged: notifier.setBearerToken,
          onProviderChanged: notifier.setRemoteProvider,
          onModelChanged: (String modelId) {
            final String trimmed = modelId.trim();
            unawaited(notifier.setRemoteDefaultModel(trimmed));
            if (trimmed.isNotEmpty &&
                catalogue.models.any((m) => m.id == trimmed && m.isReady)) {
              ref.read(modelManagerProvider.notifier).selectActiveModel(
                    trimmed,
                  );
            }
          },
        ),
        _buildMemoryBudgetCard(),
        const SchedulingConfigCard(
          collapsible: true,
          initiallyExpanded: false,
        ),
        const HubConfigCard(),
        const EngineMoeConfigCard(
          collapsible: true,
          initiallyExpanded: false,
        ),
        if (!kIsWeb) ...<Widget>[
          const CpuExecutionConfigCard(
            collapsible: true,
            initiallyExpanded: false,
          ),
          const SpeculativeDecodingCard(
            collapsible: true,
            initiallyExpanded: false,
          ),
          const AdaptersAndPlacementCard(
            collapsible: true,
            initiallyExpanded: false,
          ),
        ],
        const GenerationSamplingCard(),
        ContextWindowSelector(
          selectedLength: settings.maxContextLength,
          availableLengths: ModelsBackendConstants.standardContextLengths,
          onSelectLength: notifier.setMaxContextLength,
        ),
        StorageGauge(
          usedBytes: effectiveUsedBytes,
          onClearCache: () {
            unawaited(() async {
              await notifier.clearCache();
              if (context.mounted) {
                NotificationCoordinator.notifyFromSnackBar(
                  context,
                  const SnackBar(
                    content: Text(ModelsBackendConstants.cacheClearedToast),
                  ),
                  dedupKey: 'settings-cache-cleared',
                );
              }
            }());
          },
        ),
      ],
    );
  }

  static const String _benchmarkDisabledSubtitle =
      'Download or connect a model first to run benchmarks';

  Widget _buildModelsQuickHubCard(
    BuildContext context,
    ThemeData theme,
    List<_UnifiedModelEntry> unifiedModels,
  ) {
    final catalogue = ref.watch(modelManagerProvider);
    final String? benchmarkModelId = catalogue.activeModelOrNull?.id ??
        (unifiedModels.isNotEmpty ? unifiedModels.first.id : null);
    final String? benchmarkModelName = catalogue.activeModelOrNull?.name ??
        (unifiedModels.isNotEmpty ? unifiedModels.first.name : null);
    return Card(
      key: const Key(ModelsBackendConstants.modelsQuickHubCardKey),
      child: Column(
        children: <Widget>[
          ListTile(
            key: const Key(ModelsBackendConstants.manageModelsEntryKey),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.download,
              fallbackIcon: Icons.download_for_offline_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            title: const Text(StringConstants.manageModelsTitle),
            subtitle: const Text(StringConstants.manageModelsSubtitle),
            trailing: const Icon(Icons.chevron_right),
            onTap: () {
              if (Navigator.of(context).canPop()) {
                Navigator.of(context).pop();
              }
              ref.read(routerProvider.notifier).openModels();
            },
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(ModelsBackendConstants.openLoraAdaptersEntryKey),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.loraLayers,
              fallbackIcon: Icons.extension_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            title: const Text(ModelsBackendConstants.loraAdaptersTitle),
            subtitle: const Text(ModelsBackendConstants.loraAdaptersSubtitle),
            trailing: const Icon(Icons.chevron_right),
            onTap: () {
              final String? activeConvId =
                  ref.read(routerProvider).selectedConversationId;
              Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) =>
                      activeConvId != null && activeConvId.isNotEmpty
                          ? AdaptersScreen(conversationId: activeConvId)
                          : const AdaptersScreen(),
                ),
              );
            },
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(ModelsBackendConstants.openTrainingStudioEntryKey),
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.reasoningSpark,
              fallbackIcon: Icons.model_training_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            title: const Text(ModelsBackendConstants.trainingStudioTitle),
            subtitle: const Text(ModelsBackendConstants.trainingStudioSubtitle),
            trailing: const Icon(
              Icons.open_in_new_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onTap: () => showModelTrainingStudioSheet(context),
          ),
          const Divider(height: 1),
          ListTile(
            key: const Key(ModelsBackendConstants.openModelBenchmarkEntryKey),
            enabled: benchmarkModelId != null,
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.gpuSilicon,
              fallbackIcon: Icons.speed_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            title: const Text(ModelsBackendConstants.modelBenchmarkTitle),
            subtitle: Text(
              benchmarkModelName != null
                  ? ModelsBackendConstants.modelBenchmarkSubtitle(
                      benchmarkModelName,
                    )
                  : _benchmarkDisabledSubtitle,
            ),
            trailing: const Icon(
              Icons.open_in_new_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onTap: benchmarkModelId == null
                ? null
                : () => showModelBenchmarkSheet(
                      context,
                      modelId: benchmarkModelId,
                    ),
          ),
        ],
      ),
    );
  }

  Widget _buildUnifiedModelTierListCard(
    BuildContext context,
    ThemeData theme,
    List<_UnifiedModelEntry> unifiedModels,
  ) {
    final int visibleCount = _showAllTierModels
        ? unifiedModels.length
        : (unifiedModels.length > ModelsBackendConstants.previewModelCount
            ? ModelsBackendConstants.previewModelCount
            : unifiedModels.length);

    return Card(
      key: const Key(ModelsBackendConstants.unifiedModelTierListCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildModelsAndTiersHeader(context, theme),
            if (unifiedModels.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              const ActiveTierAssignmentBar(),
            ],
            const SizedBox(height: LayoutConstants.spacingMedium),
            if (unifiedModels.isEmpty)
              Text(
                ModelsBackendConstants.noModelsConfiguredLabel,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            for (int i = 0; i < visibleCount; i++) ...<Widget>[
              if (i > 0) const Divider(height: LayoutConstants.spacingMedium),
              _buildUnifiedModelRow(context, theme, unifiedModels[i]),
            ],
            if (unifiedModels.length >
                ModelsBackendConstants.previewModelCount) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton.icon(
                  key: const Key(
                    ModelsBackendConstants.toggleAllTierModelsButtonKey,
                  ),
                  icon: Icon(
                    _showAllTierModels
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  label: Text(
                    _showAllTierModels
                        ? ModelsBackendConstants.showFewerModelsLabel(
                            ModelsBackendConstants.previewModelCount,
                            unifiedModels.length,
                          )
                        : ModelsBackendConstants.showAllModelsLabel(
                            unifiedModels.length,
                          ),
                  ),
                  onPressed: () => setState(
                    () => _showAllTierModels = !_showAllTierModels,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildModelsAndTiersHeader(BuildContext context, ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints headerBox) {
        final bool isCompactHeader =
            headerBox.maxWidth < LayoutConstants.phoneBreakpoint;
        final Widget titleColumn = Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              ModelsBackendConstants.modelsAndTiersCardTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMicro),
            Text(
              ModelsBackendConstants.modelsAndTiersCardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        );
        final Widget addRemoteBtn = FilledButton.tonalIcon(
          key: const Key(ModelsBackendConstants.addRemoteModelButtonKey),
          icon: const Icon(
            Icons.add_link_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(ModelsBackendConstants.addRemoteModelButtonLabel),
          onPressed: () => _openAddRemoteModelDialog(context),
        );
        if (isCompactHeader) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              titleColumn,
              const SizedBox(height: LayoutConstants.spacingSmall),
              addRemoteBtn,
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: titleColumn),
            const SizedBox(width: LayoutConstants.spacingSmall),
            addRemoteBtn,
          ],
        );
      },
    );
  }

  Widget _buildUnifiedModelRow(
    BuildContext context,
    ThemeData theme,
    _UnifiedModelEntry model,
  ) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Icon(
          model.isRemote
              ? Icons.cloud_done_outlined
              : (model.isOsSystem
                  ? Icons.developer_board_rounded
                  : Icons.offline_bolt_outlined),
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Flexible(
                    child: Text(
                      model.name,
                      style: theme.textTheme.bodyMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingExtraSmall),
                  _buildModelOriginBadge(theme, model),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingMicro),
              Text(
                model.subtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingExtraSmall),
              ModelTierAndContextControls(
                modelId: model.id,
                isCloud: model.isRemote,
              ),
            ],
          ),
        ),
        if (model.isRemote)
          IconButton(
            key: Key(ModelsBackendConstants.removeRemoteModelKey(model.id)),
            tooltip: ModelsBackendConstants.removeRemoteModelTooltip,
            icon: Icon(
              Icons.delete_outline_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.error,
            ),
            onPressed: () => unawaited(
              _handleRemoveRemoteModel(context, model),
            ),
          ),
      ],
    );
  }

  Widget _buildModelOriginBadge(ThemeData theme, _UnifiedModelEntry model) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: 1.5,
      ),
      decoration: BoxDecoration(
        color: model.isRemote
            ? theme.colorScheme.primaryContainer
            : theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        model.isRemote
            ? ModelsBackendConstants.remoteBadgeLabel
            : (model.isOsSystem
                ? ModelsBackendConstants.osNpuBadgeLabel
                : ModelsBackendConstants.localBadgeLabel),
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: 10.0,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }

  Widget _buildMemoryBudgetCard() {
    final settings = ref.watch(settingsProvider);
    final notifier = ref.read(settingsProvider.notifier);

    final int configuredRssGib = settings.maxRssGib.clamp(
      ModelsBackendConstants.minRssGib,
      ModelsBackendConstants.maxRssGib,
    );
    final int configuredCapBytes =
        configuredRssGib * ModelsBackendConstants.bytesPerGib;
    final int fallbackTotalRamBytes = (configuredRssGib * 2).clamp(16, 64) *
        ModelsBackendConstants.bytesPerGib;
    final frb_system.DeviceTelemetrySnapshot? telemetry = _deviceTelemetry;
    final int totalRamBytes =
        (telemetry != null && telemetry.totalMemoryBytes > 0)
            ? telemetry.totalMemoryBytes
            : fallbackTotalRamBytes;
    final int minCeilingBytes = math.min(
      ModelsBackendConstants.bytesPerGib,
      totalRamBytes,
    );
    final int reclaimableCeilingBytes =
        ((totalRamBytes * 3) ~/ 4).clamp(minCeilingBytes, totalRamBytes);
    final int effectiveCapBytes =
        (settings.customMaxRamBytes ?? configuredCapBytes)
            .clamp(minCeilingBytes, reclaimableCeilingBytes);
    final int instantAvailableBytes = (telemetry != null &&
            telemetry.availableMemoryBytes > 0 &&
            telemetry.availableMemoryBytes <= totalRamBytes)
        ? telemetry.availableMemoryBytes
        : ((totalRamBytes * 2) ~/ 3).clamp(minCeilingBytes, totalRamBytes);

    return MemoryBudgetCard(
      activeMode: settings.memoryCoexistenceMode,
      totalRamBytes: totalRamBytes,
      instantAvailableBytes: instantAvailableBytes,
      reclaimableCeilingBytes: reclaimableCeilingBytes,
      maxTotalCapBytes: effectiveCapBytes,
      onModeChanged: notifier.setMemoryCoexistenceMode,
      onMaxRamBytesChanged: notifier.setCustomMaxRamBytes,
    );
  }
}
