import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../rust/api/state_bundle.dart';
import '../../data/state_bundle_file_saver.dart';
import 'state_export_import_types.dart';

/// Tab for configuring and exporting portable `.flmstate` state archives.
class StateExportTab extends StatefulWidget {
  final Future<List<int>> Function(StateExportOptions options)? onExport;
  final Future<bool> Function(Uint8List bytes)? onSaveExportedBytes;
  final ValueChanged<List<int>>? onExportSuccess;

  const StateExportTab({
    super.key,
    this.onExport,
    this.onSaveExportedBytes,
    this.onExportSuccess,
  });

  @override
  State<StateExportTab> createState() => _StateExportTabState();
}

class _StateExportTabState extends State<StateExportTab>
    with AutomaticKeepAliveClientMixin {
  @override
  bool get wantKeepAlive => true;

  TrajectoryWindowPreset _selectedWindow = TrajectoryWindowPreset.last7Days;
  int _customDays = StateExportImportConstants.defaultCustomDays;
  bool _includeAttachments = true;
  bool _includeWorkspace = true;
  bool _includeSecrets = false;
  bool _isExporting = false;
  String? _exportSuccessMessage;
  String? _exportErrorMessage;

  int? get _resolvedTrajectoryDays {
    switch (_selectedWindow) {
      case TrajectoryWindowPreset.all:
        return null;
      case TrajectoryWindowPreset.last1Day:
        return StateExportImportConstants.preset1Day;
      case TrajectoryWindowPreset.last7Days:
        return StateExportImportConstants.preset7Days;
      case TrajectoryWindowPreset.last30Days:
        return StateExportImportConstants.preset30Days;
      case TrajectoryWindowPreset.settingsOnly:
        return StateExportImportConstants.presetSettingsOnlyDays;
      case TrajectoryWindowPreset.custom:
        return _customDays;
    }
  }

  Future<void> _handleExport() async {
    setState(() {
      _isExporting = true;
      _exportSuccessMessage = null;
      _exportErrorMessage = null;
    });

    final options = StateExportOptions(
      trajectoryDays: _resolvedTrajectoryDays,
      includeAttachments: _includeAttachments,
      includeBoxVfsWorkspace: _includeWorkspace,
      includeSecrets: _includeSecrets,
    );

    try {
      final exportFn = widget.onExport ??
          (StateExportOptions opts) => exportAppStateBundle(options: opts);
      final bytes = await exportFn(options);
      final Uint8List byteBuffer = Uint8List.fromList(bytes);
      bool saved = true;
      if (widget.onSaveExportedBytes != null) {
        saved = await widget.onSaveExportedBytes!(byteBuffer);
      } else if (widget.onExport == null) {
        saved = await StateBundleFileSaver.saveExportedArchive(byteBuffer);
      }
      if (!saved) {
        return;
      }
      if (mounted) {
        setState(() {
          _exportSuccessMessage =
              StateExportImportConstants.exportSuccessText(bytes.length);
        });
        widget.onExportSuccess?.call(bytes);
      }
    } catch (e, stackTrace) {
      debugPrint('[StateExportTab] Export failed: $e\n$stackTrace');
      if (mounted) {
        setState(() {
          _exportErrorMessage = StateExportImportConstants.exportErrorText(e);
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isExporting = false;
        });
      }
    }
  }

  ChoiceChip _buildPresetChip({
    required String chipKey,
    required String label,
    required TrajectoryWindowPreset preset,
  }) {
    return ChoiceChip(
      key: Key(chipKey),
      label: Text(label, style: const TextStyle(fontSize: 12.5)),
      selected: _selectedWindow == preset,
      visualDensity: VisualDensity.compact,
      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
      labelPadding: const EdgeInsets.symmetric(horizontal: 4.0),
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
      onSelected: (bool selected) {
        if (selected) {
          setState(() => _selectedWindow = preset);
        }
      },
    );
  }

  Widget _buildWindowChips(bool isCompact) {
    final List<Widget> chips = <Widget>[
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindowAllKey,
        label: StateExportImportConstants.chipAllLabel,
        preset: TrajectoryWindowPreset.all,
      ),
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindow1dKey,
        label: StateExportImportConstants.chip1dLabel,
        preset: TrajectoryWindowPreset.last1Day,
      ),
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindow7dKey,
        label: StateExportImportConstants.chip7dLabel,
        preset: TrajectoryWindowPreset.last7Days,
      ),
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindow30dKey,
        label: StateExportImportConstants.chip30dLabel,
        preset: TrajectoryWindowPreset.last30Days,
      ),
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindow0dKey,
        label: isCompact
            ? StateExportImportConstants.chip0dCompactLabel
            : StateExportImportConstants.chip0dLabel,
        preset: TrajectoryWindowPreset.settingsOnly,
      ),
      _buildPresetChip(
        chipKey: StateExportImportConstants.chipWindowCustomKey,
        label: StateExportImportConstants.chipCustomLabel,
        preset: TrajectoryWindowPreset.custom,
      ),
    ];

    return FittedBox(
      fit: BoxFit.scaleDown,
      alignment: Alignment.centerLeft,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (int i = 0; i < chips.length; i++) ...<Widget>[
            if (i > 0) const SizedBox(width: 6.0),
            chips[i],
          ],
        ],
      ),
    );
  }

  Widget _buildCustomDaysRow() {
    return Row(
      children: <Widget>[
        const Text(StateExportImportConstants.customDaysPrefix),
        SizedBox(
          width: StateExportImportConstants.customDaysFieldWidth,
          child: TextFormField(
            key: const Key(
              StateExportImportConstants.customDaysInputKey,
            ),
            initialValue: '$_customDays',
            keyboardType: TextInputType.number,
            decoration: const InputDecoration(
              isDense: true,
              contentPadding: EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: LayoutConstants.spacingSmall,
              ),
            ),
            onChanged: (String val) {
              final int? n = int.tryParse(val);
              if (n != null && n >= 0) {
                setState(() => _customDays = n);
              }
            },
          ),
        ),
      ],
    );
  }

  List<Widget> _buildComponentSwitches() {
    return <Widget>[
      SwitchListTile(
        key: const Key(
          StateExportImportConstants.includeAttachmentsSwitchKey,
        ),
        contentPadding: EdgeInsets.zero,
        dense: true,
        title: const Text(
          StateExportImportConstants.includeAttachmentsTitle,
        ),
        subtitle: const Text(
          StateExportImportConstants.includeAttachmentsSubtitle,
        ),
        value: _includeAttachments,
        onChanged: (bool v) => setState(() => _includeAttachments = v),
      ),
      SwitchListTile(
        key: const Key(
          StateExportImportConstants.includeWorkspaceSwitchKey,
        ),
        contentPadding: EdgeInsets.zero,
        dense: true,
        title: const Text(
          StateExportImportConstants.includeWorkspaceTitle,
        ),
        subtitle: const Text(
          StateExportImportConstants.includeWorkspaceSubtitle,
        ),
        value: _includeWorkspace,
        onChanged: (bool v) => setState(() => _includeWorkspace = v),
      ),
      SwitchListTile(
        key: const Key(
          StateExportImportConstants.includeSecretsSwitchKey,
        ),
        contentPadding: EdgeInsets.zero,
        dense: true,
        title: const Text(
          StateExportImportConstants.includeSecretsTitle,
        ),
        subtitle: const Text(
          StateExportImportConstants.includeSecretsSubtitle,
        ),
        value: _includeSecrets,
        onChanged: (bool v) => setState(() => _includeSecrets = v),
      ),
    ];
  }

  Widget _buildStatusBanner({
    required Key bannerKey,
    required String message,
    required Color color,
  }) {
    return Container(
      key: bannerKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: color.withValues(
          alpha: StateExportImportConstants.bannerFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusMedium,
        ),
      ),
      child: Text(
        message,
        style: TextStyle(color: color),
      ),
    );
  }

  Widget _buildBodyContent(ThemeData theme, bool isCompact) {
    final Color successColor =
        ThemeConstants.statusSuccessColorFor(theme.brightness);
    final Color errorColor = theme.colorScheme.error;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        const Text(
          StateExportImportConstants.trajectoryWindowTitle,
          style: TextStyle(
            fontWeight: FontWeight.w600,
            fontSize: StateExportImportConstants.sectionTitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          StateExportImportConstants.trajectoryWindowSubtitle,
          style: TextStyle(
            color: theme.colorScheme.onSurfaceVariant,
            fontSize: StateExportImportConstants.subtitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildWindowChips(isCompact),
        if (_selectedWindow == TrajectoryWindowPreset.custom) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildCustomDaysRow(),
        ],
        const Divider(height: LayoutConstants.spacingLarge),
        const Text(
          StateExportImportConstants.includedComponentsTitle,
          style: TextStyle(
            fontWeight: FontWeight.w600,
            fontSize: StateExportImportConstants.sectionTitleFontSize,
          ),
        ),
        ..._buildComponentSwitches(),
        if (_exportSuccessMessage != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildStatusBanner(
            bannerKey: const Key(
              StateExportImportConstants.exportSuccessBannerKey,
            ),
            message: _exportSuccessMessage!,
            color: successColor,
          ),
        ],
        if (_exportErrorMessage != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildStatusBanner(
            bannerKey: const Key(
              StateExportImportConstants.exportErrorBannerKey,
            ),
            message: _exportErrorMessage!,
            color: errorColor,
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            StateExportImportConstants.compactChipBreakpoint;
        final Widget bodyContent = _buildBodyContent(theme, isCompact);

        return Column(
          mainAxisSize: constraints.hasBoundedHeight
              ? MainAxisSize.max
              : MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (constraints.hasBoundedHeight)
              Expanded(child: SingleChildScrollView(child: bodyContent))
            else
              bodyContent,
            const SizedBox(height: LayoutConstants.spacingSmall),
            FilledButton.icon(
              key: const Key(StateExportImportConstants.exportButtonKey),
              icon: _isExporting
                  ? const SizedBox(
                      width: StateExportImportConstants.progressIndicatorSize,
                      height: StateExportImportConstants.progressIndicatorSize,
                      child: CircularProgressIndicator(
                        strokeWidth:
                            StateExportImportConstants.progressStrokeWidth,
                      ),
                    )
                  : const Icon(Icons.file_download),
              label: Text(
                _isExporting
                    ? StateExportImportConstants.exportingLabel
                    : StateExportImportConstants.exportButtonLabel,
              ),
              onPressed: _isExporting ? null : _handleExport,
            ),
          ],
        );
      },
    );
  }
}
