import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../rust/api/state_bundle.dart';
import 'state_export_import_types.dart';

/// Tab for running deep recovery across app storage, checkpoints, and archives.
class StateRecoverTab extends StatefulWidget {
  final Future<DeepStorageRecoverySummary> Function(String? extraFile)?
      onRecover;

  const StateRecoverTab({
    super.key,
    this.onRecover,
  });

  @override
  State<StateRecoverTab> createState() => _StateRecoverTabState();
}

class _StateRecoverTabState extends State<StateRecoverTab>
    with AutomaticKeepAliveClientMixin {
  @override
  bool get wantKeepAlive => true;

  String _recoverExtraFilePath = '';
  bool _isRecovering = false;
  DeepStorageRecoverySummary? _recoverSummary;
  String? _recoverErrorMessage;

  Future<void> _handleRecover() async {
    setState(() {
      _isRecovering = true;
      _recoverSummary = null;
      _recoverErrorMessage = null;
    });

    final extraFile = _recoverExtraFilePath.trim().isEmpty
        ? null
        : _recoverExtraFilePath.trim();

    try {
      final recoverFn = widget.onRecover ??
          (String? extra) => recoverAppStorageAndConfigs(extraFile: extra);
      final summary = await recoverFn(extraFile);
      if (mounted) {
        setState(() {
          _recoverSummary = summary;
        });
      }
    } catch (e, stackTrace) {
      debugPrint('[StateRecoverTab] Recovery failed: $e\n$stackTrace');
      if (mounted) {
        setState(() {
          _recoverErrorMessage = StateExportImportConstants.recoverErrorText(e);
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isRecovering = false;
        });
      }
    }
  }

  Widget _buildRecoverSummaryCard(Color successColor) {
    return Container(
      key: const Key(
        StateExportImportConstants.recoverSummaryCardKey,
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
              Icon(Icons.healing_outlined, color: successColor),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  StateExportImportConstants.recoverCompleteTitle,
                  style: TextStyle(
                    color: successColor,
                    fontWeight: FontWeight.bold,
                    fontSize: StateExportImportConstants.sectionTitleFontSize,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            StateExportImportConstants.conversationsRecoveredText(
              _recoverSummary!.conversationsRecovered,
            ),
          ),
          Text(
            StateExportImportConstants.messagesRecoveredText(
              _recoverSummary!.messagesRecovered,
            ),
          ),
          Text(
            StateExportImportConstants.eventsRecoveredText(
              _recoverSummary!.eventsRecovered,
            ),
          ),
          Text(
            StateExportImportConstants.checkpointsRecoveredText(
              _recoverSummary!.checkpointsRecovered,
            ),
          ),
          Text(
            StateExportImportConstants.configKeysSalvagedText(
              _recoverSummary!.configKeysSalvaged.length,
            ),
          ),
          Text(
            StateExportImportConstants.inspectedFilesText(
              _recoverSummary!.inspectedFiles.length,
            ),
          ),
          if (_recoverSummary!.draftTextRecovered)
            const Text(
              StateExportImportConstants.draftTextRecoveredLabel,
            ),
          if (_recoverSummary!.ledgerRecovered)
            const Text(
              StateExportImportConstants.ledgerRecoveredLabel,
            ),
        ],
      ),
    );
  }

  Widget _buildErrorBanner(Color errorColor) {
    return Container(
      key: const Key(
        StateExportImportConstants.recoverErrorBannerKey,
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
        _recoverErrorMessage!,
        style: TextStyle(color: errorColor),
      ),
    );
  }

  Widget _buildBodyContent(
    ThemeData theme,
    Color successColor,
    Color errorColor,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        const Text(
          StateExportImportConstants.recoverTitle,
          style: TextStyle(
            fontWeight: FontWeight.w600,
            fontSize: StateExportImportConstants.sectionTitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          StateExportImportConstants.recoverSubtitle,
          style: TextStyle(
            color: theme.colorScheme.onSurfaceVariant,
            fontSize: StateExportImportConstants.subtitleFontSize,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        TextFormField(
          key: const Key(
            StateExportImportConstants.recoverExtraFileInputKey,
          ),
          initialValue: _recoverExtraFilePath,
          decoration: const InputDecoration(
            labelText: StateExportImportConstants.recoverExtraFileLabel,
            hintText: StateExportImportConstants.recoverExtraFileHint,
            isDense: true,
          ),
          onChanged: (String val) =>
              setState(() => _recoverExtraFilePath = val),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        if (_recoverSummary != null) ...<Widget>[
          _buildRecoverSummaryCard(successColor),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        if (_recoverErrorMessage != null) ...<Widget>[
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
    final Color successColor =
        ThemeConstants.statusSuccessColorFor(theme.brightness);
    final Color errorColor = theme.colorScheme.error;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            StateExportImportConstants.compactChipBreakpoint;
        final Widget bodyContent = _buildBodyContent(
          theme,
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
              key: const Key(StateExportImportConstants.recoverButtonKey),
              icon: _isRecovering
                  ? const SizedBox(
                      width: StateExportImportConstants.progressIndicatorSize,
                      height: StateExportImportConstants.progressIndicatorSize,
                      child: CircularProgressIndicator(
                        strokeWidth:
                            StateExportImportConstants.progressStrokeWidth,
                      ),
                    )
                  : const Icon(Icons.healing_outlined),
              label: Text(
                _isRecovering
                    ? StateExportImportConstants.recoveringLabel
                    : (isCompact
                        ? StateExportImportConstants.recoverButtonCompactLabel
                        : StateExportImportConstants.recoverButtonLabel),
              ),
              onPressed: _isRecovering ? null : _handleRecover,
            ),
          ],
        );
      },
    );
  }
}
