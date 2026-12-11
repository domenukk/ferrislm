import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/system.dart';
import 'settings_card_header.dart';

/// Environment and Vulkan accelerator diagnostic card (`flm doctor`, `L150.D.3`).
///
/// Surfaces live host GPU/Vulkan readiness, VRAM budget, system RAM, CPU model/cores,
/// hardware tier classification, storage writability, and actionable Vulkan ICD remediation.
class SystemDiagnosticsCard extends StatefulWidget {
  const SystemDiagnosticsCard({
    super.key,
    this.telemetryOverride,
  });

  final DeviceTelemetrySnapshot Function()? telemetryOverride;

  static const Key cardKey = Key(ToolActionConstants.systemDiagnosticsCardKey);
  static const Key runCheckButtonKey =
      Key(ToolActionConstants.systemDiagnosticsRunCheckButtonKey);
  static const Key vulkanStatusBadgeKey =
      Key(ToolActionConstants.systemDiagnosticsVulkanStatusBadgeKey);
  static const Key storageStatusBadgeKey =
      Key(ToolActionConstants.systemDiagnosticsStorageStatusBadgeKey);
  static const Key vulkanWarningBannerKey =
      Key(ToolActionConstants.systemDiagnosticsVulkanWarningBannerKey);
  static const Key gpuRowKey =
      Key(ToolActionConstants.systemDiagnosticsGpuRowKey);
  static const Key cpuRamRowKey =
      Key(ToolActionConstants.systemDiagnosticsCpuRamRowKey);
  static const Key tierRowKey =
      Key(ToolActionConstants.systemDiagnosticsTierRowKey);

  static const String headerTitle =
      'Environment & Vulkan Accelerator Diagnostics';
  static const String headerTitleWeb = 'Browser & WebGPU Diagnostics';
  static const String headerTitleCompact = 'System Diagnostics';
  static const String runCheckButtonLabel = 'Run System Check';
  static const String vulkanReadyLabel = 'Vulkan GPU: Ready';
  static const String vulkanMissingLabel = 'Vulkan GPU: Missing / Fallback';
  static const String vulkanCheckingLabel = 'Vulkan GPU: Checking…';
  static const String webGpuReadyLabel = 'WebGPU: Ready';
  static const String webGpuMissingLabel = 'WebGPU: Unavailable';
  static const String webGpuCheckingLabel = 'WebGPU: Checking…';
  static const String storageWritableLabel = 'Storage: Writable';
  static const String storageReadOnlyLabel = 'Storage: Read-only';
  static const String storageCheckingLabel = 'Storage: Checking…';
  static const String unmeasuredLabel = 'Unmeasured';
  static const String unmeasuredAcceleratorValue =
      'Measuring host accelerator…';
  static const String unmeasuredCpuRamValue = 'Measuring host memory & CPU…';
  static const String unmeasuredTierPresetValue = 'Awaiting host telemetry…';
  static const String acceleratorRowTitle = 'Accelerator & VRAM';
  static const String cpuRamRowTitle = 'System RAM & CPU';
  static const String tierPresetRowTitle = 'Hardware Tier & Preset';

  static const double _kMibPerGib = 1024.0;
  static const int _kDecimalPlaces = 1;

  static String formatMemoryMib(int mib) {
    final String gbFormatted =
        (mib / _kMibPerGib).toStringAsFixed(_kDecimalPlaces);
    return '$gbFormatted GB';
  }

  static String formatModelPreset(String rawPreset) {
    final String trimmed = rawPreset.trim();
    if (trimmed.isEmpty) return unmeasuredLabel;
    return trimmed
        .replaceAll(RegExp(r'-q[0-9]+$', caseSensitive: false), '')
        .replaceAll(RegExp(r'-streaming$', caseSensitive: false), '')
        .replaceAll(RegExp(r'-preview$', caseSensitive: false), '');
  }

  static String formatHardwareTier(String rawTier) {
    final String trimmed = rawTier.trim();
    if (trimmed.isEmpty) return unmeasuredLabel;
    return switch (trimmed.toLowerCase()) {
      'class_r_resident' => 'Resident GPU',
      'class_s_streaming' => 'Streamed MoE',
      _ => trimmed,
    };
  }

  @override
  State<SystemDiagnosticsCard> createState() => _SystemDiagnosticsCardState();
}

class _SystemDiagnosticsCardState extends State<SystemDiagnosticsCard> {
  SystemDiagnosticsDto? _diagnostics;

  @override
  void initState() {
    super.initState();
    _diagnostics = widget.telemetryOverride != null
        ? SystemDiagnosticsDto.fromTelemetry(widget.telemetryOverride!())
        : null;
    unawaited(_hydrateAsyncDiagnostics());
  }

  Future<void> _hydrateAsyncDiagnostics() async {
    final SystemDiagnosticsDto refreshed = await refreshSystemDiagnostics(
      providerOverride: widget.telemetryOverride,
    );
    if (mounted) {
      setState(() {
        _diagnostics = refreshed;
      });
    }
  }

  @override
  void didUpdateWidget(covariant SystemDiagnosticsCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.telemetryOverride != oldWidget.telemetryOverride) {
      unawaited(_hydrateAsyncDiagnostics());
    }
  }

  Future<void> _handleRunCheck() async {
    final SystemDiagnosticsDto refreshed = await refreshSystemDiagnostics(
      providerOverride: widget.telemetryOverride,
    );
    if (mounted) {
      setState(() {
        _diagnostics = refreshed;
      });
    }
  }

  Widget _buildHeaderSection() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.systemDiagnosticsCompactBreakpoint;
        final Widget header = SettingsCardHeader(
          icon: Icons.health_and_safety_outlined,
          title: isCompact
              ? SystemDiagnosticsCard.headerTitleCompact
              : (kIsWeb
                  ? SystemDiagnosticsCard.headerTitleWeb
                  : SystemDiagnosticsCard.headerTitle),
        );
        final Widget runBtn = OutlinedButton.icon(
          key: SystemDiagnosticsCard.runCheckButtonKey,
          onPressed: _handleRunCheck,
          icon: const Icon(
            Icons.refresh_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(SystemDiagnosticsCard.runCheckButtonLabel),
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              header,
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerLeft,
                child: runBtn,
              ),
            ],
          );
        }

        return Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(child: header),
            const SizedBox(width: LayoutConstants.spacingSmall),
            runBtn,
          ],
        );
      },
    );
  }

  Widget _buildStatusBadges(
    ColorScheme colorScheme,
    SystemDiagnosticsDto? diagnostics,
  ) {
    if (diagnostics == null) {
      return Wrap(
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingFine,
        children: <Widget>[
          _StatusBadgeChip(
            chipKey: SystemDiagnosticsCard.vulkanStatusBadgeKey,
            icon: Icons.hourglass_empty_rounded,
            label: kIsWeb
                ? SystemDiagnosticsCard.webGpuCheckingLabel
                : SystemDiagnosticsCard.vulkanCheckingLabel,
            backgroundColor: colorScheme.surfaceContainerHighest,
            foregroundColor: colorScheme.onSurfaceVariant,
          ),
          _StatusBadgeChip(
            chipKey: SystemDiagnosticsCard.storageStatusBadgeKey,
            icon: Icons.hourglass_empty_rounded,
            label: SystemDiagnosticsCard.storageCheckingLabel,
            backgroundColor: colorScheme.surfaceContainerHighest,
            foregroundColor: colorScheme.onSurfaceVariant,
          ),
        ],
      );
    }
    final String accelLabel = kIsWeb
        ? (diagnostics.vulkanReady
            ? SystemDiagnosticsCard.webGpuReadyLabel
            : SystemDiagnosticsCard.webGpuMissingLabel)
        : (diagnostics.vulkanReady
            ? SystemDiagnosticsCard.vulkanReadyLabel
            : SystemDiagnosticsCard.vulkanMissingLabel);
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingFine,
      children: <Widget>[
        _StatusBadgeChip(
          chipKey: SystemDiagnosticsCard.vulkanStatusBadgeKey,
          icon: diagnostics.vulkanReady
              ? Icons.verified_rounded
              : Icons.warning_amber_rounded,
          label: accelLabel,
          backgroundColor: diagnostics.vulkanReady
              ? colorScheme.secondaryContainer
              : colorScheme.errorContainer,
          foregroundColor: diagnostics.vulkanReady
              ? colorScheme.onSecondaryContainer
              : colorScheme.onErrorContainer,
        ),
        _StatusBadgeChip(
          chipKey: SystemDiagnosticsCard.storageStatusBadgeKey,
          icon: diagnostics.storageWritable
              ? Icons.folder_open_rounded
              : Icons.lock_outline_rounded,
          label: diagnostics.storageWritable
              ? SystemDiagnosticsCard.storageWritableLabel
              : SystemDiagnosticsCard.storageReadOnlyLabel,
          backgroundColor: diagnostics.storageWritable
              ? colorScheme.surfaceContainerHighest
              : colorScheme.errorContainer,
          foregroundColor: diagnostics.storageWritable
              ? colorScheme.onSurfaceVariant
              : colorScheme.onErrorContainer,
        ),
      ],
    );
  }

  Widget _buildVulkanWarningBanner(
    ThemeData theme,
    ColorScheme colorScheme,
    String warningText,
  ) {
    return Container(
      key: SystemDiagnosticsCard.vulkanWarningBannerKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusSmall,
        ),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(
            Icons.warning_amber_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: colorScheme.onErrorContainer,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              warningText,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colorScheme.onErrorContainer,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDiagnosticRowsContainer(SystemDiagnosticsDto? diagnostics) {
    if (diagnostics == null) {
      return const Column(
        children: <Widget>[
          _DiagnosticDetailRow(
            rowKey: SystemDiagnosticsCard.gpuRowKey,
            icon: Icons.memory_rounded,
            title: SystemDiagnosticsCard.acceleratorRowTitle,
            value: SystemDiagnosticsCard.unmeasuredAcceleratorValue,
          ),
          Divider(height: LayoutConstants.resizeDividerWidth),
          _DiagnosticDetailRow(
            rowKey: SystemDiagnosticsCard.cpuRamRowKey,
            icon: Icons.developer_board_rounded,
            title: SystemDiagnosticsCard.cpuRamRowTitle,
            value: SystemDiagnosticsCard.unmeasuredCpuRamValue,
          ),
          Divider(height: LayoutConstants.resizeDividerWidth),
          _DiagnosticDetailRow(
            rowKey: SystemDiagnosticsCard.tierRowKey,
            icon: Icons.layers_outlined,
            title: SystemDiagnosticsCard.tierPresetRowTitle,
            value: SystemDiagnosticsCard.unmeasuredTierPresetValue,
          ),
        ],
      );
    }
    final String gpuDisplay =
        kIsWeb && diagnostics.gpuName == kDefaultAcceleratorName
            ? 'WebGPU Compute'
            : diagnostics.gpuName;
    final String cleanPreset = SystemDiagnosticsCard.formatModelPreset(
      diagnostics.recommendedModelPreset,
    );
    final String memoryDetail = diagnostics.vramMib > 0
        ? 'VRAM: ${SystemDiagnosticsCard.formatMemoryMib(diagnostics.vramMib)}'
        : (diagnostics.totalRamMib > 0
            ? 'Unified Memory (${SystemDiagnosticsCard.formatMemoryMib(diagnostics.totalRamMib)} shared)'
            : (kIsWeb ? 'Browser GPU memory' : 'Memory: Unavailable'));
    final String cpuSummary = diagnostics.cpuCores > 0
        ? '${diagnostics.cpuModel} (${diagnostics.cpuCores} cores)'
        : (kIsWeb ? 'Not reported by browser' : diagnostics.cpuModel);
    final String ramSummary = diagnostics.totalRamMib > 0
        ? 'RAM: ${SystemDiagnosticsCard.formatMemoryMib(diagnostics.availableRamMib)} available / ${SystemDiagnosticsCard.formatMemoryMib(diagnostics.totalRamMib)} total'
        : (kIsWeb ? 'RAM: Not reported by browser' : 'RAM: Unavailable');
    return Column(
      children: <Widget>[
        _DiagnosticDetailRow(
          rowKey: SystemDiagnosticsCard.gpuRowKey,
          icon: Icons.memory_rounded,
          title: SystemDiagnosticsCard.acceleratorRowTitle,
          value: '$gpuDisplay · $memoryDetail',
        ),
        const Divider(height: LayoutConstants.resizeDividerWidth),
        _DiagnosticDetailRow(
          rowKey: SystemDiagnosticsCard.cpuRamRowKey,
          icon: Icons.developer_board_rounded,
          title: SystemDiagnosticsCard.cpuRamRowTitle,
          value: '$cpuSummary · $ramSummary',
        ),
        const Divider(height: LayoutConstants.resizeDividerWidth),
        _DiagnosticDetailRow(
          rowKey: SystemDiagnosticsCard.tierRowKey,
          icon: Icons.layers_outlined,
          title: SystemDiagnosticsCard.tierPresetRowTitle,
          value:
              '${SystemDiagnosticsCard.formatHardwareTier(diagnostics.hardwareTier)} · Preset: $cleanPreset',
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colorScheme = theme.colorScheme;
    final SystemDiagnosticsDto? diagnostics = _diagnostics;
    final bool showVulkanWarning = !kIsWeb &&
        diagnostics != null &&
        (!diagnostics.vulkanReady ||
            (diagnostics.remediationHint != null &&
                diagnostics.remediationHint!.trim().isNotEmpty));
    final String warningText =
        diagnostics?.remediationHint ?? kMissingVulkanRemediationHint;

    return Card(
      key: SystemDiagnosticsCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderSection(),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildStatusBadges(colorScheme, diagnostics),
            if (showVulkanWarning) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildVulkanWarningBanner(theme, colorScheme, warningText),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildDiagnosticRowsContainer(diagnostics),
          ],
        ),
      ),
    );
  }
}

class _StatusBadgeChip extends StatelessWidget {
  const _StatusBadgeChip({
    required this.chipKey,
    required this.icon,
    required this.label,
    required this.backgroundColor,
    required this.foregroundColor,
  });

  final Key chipKey;
  final IconData icon;
  final String label;
  final Color backgroundColor;
  final Color foregroundColor;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: chipKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: foregroundColor,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: foregroundColor,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }
}

class _DiagnosticDetailRow extends StatelessWidget {
  const _DiagnosticDetailRow({
    required this.rowKey,
    required this.icon,
    required this.title,
    required this.value,
  });

  final Key rowKey;
  final IconData icon;
  final String title;
  final String value;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return ListTile(
      key: rowKey,
      dense: true,
      contentPadding: EdgeInsets.zero,
      leading: Icon(
        icon,
        size: LayoutConstants.iconSizeMedium,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      title: Text(
        title,
        style: theme.textTheme.bodySmall?.copyWith(
          fontWeight: FontWeight.bold,
        ),
      ),
      subtitle: Text(
        value,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }
}
