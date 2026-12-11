import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/notifications/modal_gate.dart';
import '../model/presentation/widgets/onboarding_svg_icons.dart';
import 'presentation/widgets/state_export_import_types.dart';
import 'presentation/widgets/state_export_tab.dart';
import 'presentation/widgets/state_import_tab.dart';
import 'presentation/widgets/state_recover_tab.dart';

export 'presentation/widgets/state_export_import_types.dart';
export 'presentation/widgets/state_export_tab.dart';
export 'presentation/widgets/state_import_tab.dart';
export 'presentation/widgets/state_recover_tab.dart';

/// Settings modal dialog for exporting, importing, and recovering `.flmstate` and app storage (`L73.F.2`, `L73.H.3`).
class StateExportImportModal extends StatefulWidget {
  final Future<List<int>> Function(StateExportOptions options)? onExport;
  final Future<bool> Function(Uint8List bytes)? onSaveExportedBytes;
  final Future<StateImportSummary> Function(
    List<int> bytes,
    StateImportPolicy policy,
  )? onImport;
  final Future<DeepStorageRecoverySummary> Function(String? extraFile)?
      onRecover;
  final List<int>? preselectedImportBytes;

  const StateExportImportModal({
    super.key,
    this.onExport,
    this.onSaveExportedBytes,
    this.onImport,
    this.onRecover,
    this.preselectedImportBytes,
  });

  /// Displays the modal dialog.
  static Future<void> show(
    BuildContext context, {
    Future<List<int>> Function(StateExportOptions options)? onExport,
    Future<bool> Function(Uint8List bytes)? onSaveExportedBytes,
    Future<StateImportSummary> Function(
      List<int> bytes,
      StateImportPolicy policy,
    )? onImport,
    Future<DeepStorageRecoverySummary> Function(String? extraFile)? onRecover,
    List<int>? preselectedImportBytes,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) => Dialog(
        insetPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingLarge,
        ),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: StateExportImportConstants.dialogMaxWidth,
            maxHeight: StateExportImportConstants.dialogMaxHeight,
          ),
          child: StateExportImportModal(
            onExport: onExport,
            onSaveExportedBytes: onSaveExportedBytes,
            onImport: onImport,
            onRecover: onRecover,
            preselectedImportBytes: preselectedImportBytes,
          ),
        ),
      ),
    );
  }

  @override
  State<StateExportImportModal> createState() => _StateExportImportModalState();
}

class _StateExportImportModalState extends State<StateExportImportModal>
    with SingleTickerProviderStateMixin {
  late TabController _tabController;
  List<int>? _importBytes;

  @override
  void initState() {
    super.initState();
    _tabController = TabController(
      length: StateExportImportConstants.tabCount,
      vsync: this,
    );
    _importBytes = widget.preselectedImportBytes;
  }

  @override
  void dispose() {
    _tabController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.transferArrows,
                fallbackIcon: Icons.import_export,
                size: StateExportImportConstants.headerIconSize,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  StateExportImportConstants.modalTitle,
                  style: TextStyle(
                    fontSize: isCompact
                        ? StateExportImportConstants.titleFontSizeCompact
                        : StateExportImportConstants.titleFontSizeRegular,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              IconButton(
                key: const Key(StateExportImportConstants.closeModalButtonKey),
                icon: const Icon(Icons.close),
                onPressed: () => Navigator.of(context).pop(),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          TabBar(
            controller: _tabController,
            labelPadding: isCompact
                ? const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingSmall,
                  )
                : null,
            tabs: [
              Tab(
                key: const Key(StateExportImportConstants.exportTabKey),
                text: isCompact
                    ? StateExportImportConstants.exportTabCompactLabel
                    : StateExportImportConstants.exportTabLabel,
              ),
              Tab(
                key: const Key(StateExportImportConstants.importTabKey),
                text: isCompact
                    ? StateExportImportConstants.importTabCompactLabel
                    : StateExportImportConstants.importTabLabel,
              ),
              Tab(
                key: const Key(StateExportImportConstants.recoverTabKey),
                text: isCompact
                    ? StateExportImportConstants.recoverTabCompactLabel
                    : StateExportImportConstants.recoverTabLabel,
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Expanded(
            child: TabBarView(
              controller: _tabController,
              children: [
                StateExportTab(
                  onExport: widget.onExport,
                  onSaveExportedBytes: widget.onSaveExportedBytes,
                  onExportSuccess: (bytes) {
                    setState(() {
                      _importBytes = bytes;
                    });
                  },
                ),
                StateImportTab(
                  importBytes: _importBytes,
                  onImportBytesChanged: (bytes) {
                    setState(() {
                      _importBytes = bytes;
                    });
                  },
                  onImport: widget.onImport,
                ),
                StateRecoverTab(
                  onRecover: widget.onRecover,
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
