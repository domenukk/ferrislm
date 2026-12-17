import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../core/services/native_file_dialog_service.dart';
import '../../../../core/services/workspace_service.dart';
import '../../../../rust/api/state_bundle.dart';
import '../../../project/presentation/workspace_browser.dart'
    show selectedWorkspaceFilePathProvider;
import '../../../project/providers/project_provider.dart';
import 'state_export_import_types.dart';

/// Tab for selecting conflict resolution policy and importing `.flmstate` bundles.
class StateImportTab extends StatefulWidget {
  final List<int>? importBytes;
  final ValueChanged<List<int>?>? onImportBytesChanged;
  final Future<StateImportSummary> Function(
    List<int> bytes,
    StateImportPolicy policy,
  )? onImport;

  const StateImportTab({
    super.key,
    this.importBytes,
    this.onImportBytesChanged,
    this.onImport,
  });

  @override
  State<StateImportTab> createState() => _StateImportTabState();
}

class _StateImportTabState extends State<StateImportTab>
    with AutomaticKeepAliveClientMixin {
  @override
  bool get wantKeepAlive => true;

  StateImportPolicy _selectedPolicy = StateImportPolicy.mergeKeepNewer;
  bool _isImporting = false;
  StateImportSummary? _importSummary;
  String? _importErrorMessage;

  Future<void> _handlePickArchiveFile() async {
    try {
      final PickedPlatformFile? picked = await NativeFileDialogService.pickFile(
        dialogTitle: StateExportImportConstants.pickArchiveDialogTitle,
      );
      if (picked == null) {
        return;
      }
      final bytes = await picked.readAsBytes();
      if (bytes.isNotEmpty) {
        widget.onImportBytesChanged?.call(bytes);
        setState(() {
          _importErrorMessage = null;
        });
      }
    } on Object catch (err) {
      if (!mounted) return;
      setState(() {
        _importErrorMessage = 'Failed reading archive file: $err';
      });
    }
  }

  Future<void> _handleImport() async {
    final bytes = widget.importBytes;
    if (bytes == null || bytes.isEmpty) {
      setState(() {
        _importErrorMessage = StateExportImportConstants.selectValidFileError;
      });
      return;
    }

    setState(() {
      _isImporting = true;
      _importSummary = null;
      _importErrorMessage = null;
    });

    try {
      final importFn = widget.onImport ??
          (List<int> rawBytes, StateImportPolicy policy) =>
              importAppStateBundle(bytes: rawBytes, policy: policy);
      final summary = await importFn(bytes, _selectedPolicy);
      if (mounted) {
        await _refreshLiveWorkspaceAfterImport();
      }
      if (mounted) {
        setState(() {
          _importSummary = summary;
        });
      }
    } catch (e, stackTrace) {
      debugPrint('[StateImportTab] Import failed: $e\n$stackTrace');
      if (mounted) {
        setState(() {
          _importErrorMessage = StateExportImportConstants.importErrorText(e);
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isImporting = false;
        });
      }
    }
  }

  Future<void> _refreshLiveWorkspaceAfterImport() async {
    final bool hasProviderScope =
        context.findAncestorWidgetOfExactType<UncontrolledProviderScope>() !=
                null ||
            context.findAncestorWidgetOfExactType<ProviderScope>() != null;
    if (!hasProviderScope) {
      return;
    }
    final ProviderContainer container = ProviderScope.containerOf(
      context,
      listen: false,
    );
    final Object backend = container.read(backendServiceProvider);
    if (backend is WebGpuWorkerBackendService) {
      backend.reloadWorkspaceFromStorage();
    }
    container.read(selectedWorkspaceFilePathProvider.notifier).state = null;
    container.invalidate(workspaceServiceProvider);
    await container.read(projectProvider.notifier).resetAndReload();
  }

  List<Widget> _buildPolicyRadios() {
    return <Widget>[
      RadioListTile<StateImportPolicy>(
        key: const Key(
          StateExportImportConstants.importPolicyMergeRadioKey,
        ),
        contentPadding: EdgeInsets.zero,
        title: const Text(
          StateExportImportConstants.mergeKeepNewerTitle,
        ),
        subtitle: const Text(
          StateExportImportConstants.mergeKeepNewerSubtitle,
        ),
        value: StateImportPolicy.mergeKeepNewer,
        groupValue: _selectedPolicy,
        onChanged: (StateImportPolicy? p) {
          if (p != null) setState(() => _selectedPolicy = p);
        },
      ),
      RadioListTile<StateImportPolicy>(
        key: const Key(
          StateExportImportConstants.importPolicyReplaceRadioKey,
        ),
        contentPadding: EdgeInsets.zero,
        title: const Text(
          StateExportImportConstants.replaceAllTitle,
        ),
        subtitle: const Text(
          StateExportImportConstants.replaceAllSubtitle,
        ),
        value: StateImportPolicy.replaceAll,
        groupValue: _selectedPolicy,
        onChanged: (StateImportPolicy? p) {
          if (p != null) setState(() => _selectedPolicy = p);
        },
      ),
    ];
  }

  Widget _buildSelectedFileBanner(ColorScheme colorScheme) {
    return Container(
      key: const Key(
        StateExportImportConstants.importSelectedFileBannerKey,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusMedium,
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.attach_file,
            color: colorScheme.onSurfaceVariant,
            size: StateExportImportConstants.attachIconSize,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StateExportImportConstants.selectedStateBundleText(
                widget.importBytes!.length,
              ),
              style: const TextStyle(
                fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ),
          TextButton(
            key: const Key(
              StateExportImportConstants.clearImportFileButtonKey,
            ),
            child: const Text(
              StateExportImportConstants.clearLabel,
            ),
            onPressed: () => widget.onImportBytesChanged?.call(null),
          ),
        ],
      ),
    );
  }

  Widget _buildImportSummaryCard(Color successColor) {
    return Container(
      key: const Key(
        StateExportImportConstants.importSummaryCardKey,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: successColor.withValues(
          alpha: StateExportImportConstants.bannerFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusMedium,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(Icons.check_circle, color: successColor),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                StateExportImportConstants.importSucceededTitle,
                style: TextStyle(
                  color: successColor,
                  fontWeight: FontWeight.bold,
                  fontSize: StateExportImportConstants.sectionTitleFontSize,
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            StateExportImportConstants.conversationsImportedText(
              _importSummary!.conversationsImported,
            ),
          ),
          Text(
            StateExportImportConstants.timersRearmedText(
              _importSummary!.timersRearmed,
            ),
          ),
          Text(
            StateExportImportConstants.scriptsRestoredText(
              _importSummary!.scriptsRestored,
            ),
          ),
          Text(
            StateExportImportConstants.permissionGrantsLoadedText(
              _importSummary!.permissionGrantsLoaded,
            ),
          ),
          Text(
            StateExportImportConstants.checkpointsResumedText(
              _importSummary!.checkpointsResumed,
            ),
          ),
          if (_importSummary!.workspaceFilesRestored > 0)
            Text(
              StateExportImportConstants.workspaceFilesRestoredText(
                _importSummary!.workspaceFilesRestored,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildErrorBanner(Color errorColor) {
    return Container(
      key: const Key(
        StateExportImportConstants.importErrorBannerKey,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: errorColor.withValues(
          alpha: StateExportImportConstants.bannerFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusMedium,
        ),
      ),
      child: Text(
        _importErrorMessage!,
        style: TextStyle(color: errorColor),
      ),
    );
  }

  Widget _buildBodyContent(
    ColorScheme colorScheme,
    Color successColor,
    Color errorColor,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        const Text(
          StateExportImportConstants.importPolicyTitle,
          style: TextStyle(
            fontWeight: FontWeight.w600,
            fontSize: StateExportImportConstants.sectionTitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          StateExportImportConstants.importPolicySubtitle,
          style: TextStyle(
            color: colorScheme.onSurfaceVariant,
            fontSize: StateExportImportConstants.subtitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        ..._buildPolicyRadios(),
        const Divider(height: LayoutConstants.spacingLarge),
        if (widget.importBytes != null) ...<Widget>[
          _buildSelectedFileBanner(colorScheme),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ] else ...<Widget>[
          OutlinedButton.icon(
            key: const Key(StateExportImportConstants.pickArchiveFileButtonKey),
            icon: const Icon(
              Icons.folder_open_rounded,
              size: StateExportImportConstants.attachIconSize,
            ),
            label: const Text(
              StateExportImportConstants.pickArchiveButtonLabel,
            ),
            onPressed: _handlePickArchiveFile,
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        if (_importSummary != null) ...<Widget>[
          _buildImportSummaryCard(successColor),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        if (_importErrorMessage != null) ...<Widget>[
          _buildErrorBanner(errorColor),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final ThemeData theme = Theme.of(context);
    final ColorScheme colorScheme = theme.colorScheme;
    final Color successColor =
        ThemeConstants.statusSuccessColorFor(theme.brightness);
    final Color errorColor = colorScheme.error;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final Widget bodyContent = _buildBodyContent(
          colorScheme,
          successColor,
          errorColor,
        );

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
              key: const Key(StateExportImportConstants.importButtonKey),
              icon: _isImporting
                  ? const SizedBox(
                      width: StateExportImportConstants.progressIndicatorSize,
                      height: StateExportImportConstants.progressIndicatorSize,
                      child: CircularProgressIndicator(
                        strokeWidth:
                            StateExportImportConstants.progressStrokeWidth,
                      ),
                    )
                  : const Icon(Icons.file_upload),
              label: Text(
                _isImporting
                    ? StateExportImportConstants.importingLabel
                    : StateExportImportConstants.importButtonLabel,
              ),
              onPressed: _isImporting || widget.importBytes == null
                  ? null
                  : _handleImport,
            ),
          ],
        );
      },
    );
  }
}
