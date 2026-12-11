import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import 'onboarding_svg_icons.dart';

enum _AddModelMenuAction {
  importModel,
  addRemoteModel,
}

enum _ModelManagerMenuAction {
  openBenchmark,
  openAdapters,
  openTrainingStudio,
  showHfMirror,
}

/// Top app bar for [ModelManagerScreen]: back, title, an "add" menu (import a model file or
/// connect a cloud endpoint) and an overflow menu for advanced tools.
class ModelManagerAppBar extends StatelessWidget
    implements PreferredSizeWidget {
  const ModelManagerAppBar({
    super.key,
    required this.onBack,
    required this.onAddRemoteModel,
    required this.onOpenAdapters,
    required this.onOpenBenchmark,
    required this.onOpenTrainingStudio,
    required this.onShowHfMirror,
    required this.onImportModel,
  });

  /// Key of the "add" menu button.
  static const Key addMenuKey = Key('model_manager_add_menu');

  /// Key of the overflow (advanced tools) menu button.
  static const Key moreMenuKey = Key('model_manager_more_menu');

  final VoidCallback onBack;
  final VoidCallback onAddRemoteModel;
  final VoidCallback onOpenAdapters;

  /// Opens the benchmark sheet; `null` disables the entry (no local model to benchmark).
  final VoidCallback? onOpenBenchmark;
  final VoidCallback onOpenTrainingStudio;
  final VoidCallback onShowHfMirror;
  final VoidCallback onImportModel;

  @override
  Size get preferredSize => const Size.fromHeight(kToolbarHeight);

  static const double _actionIconSize = 20.0;

  @override
  Widget build(BuildContext context) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return AppBar(
      leading: IconButton(
        key: const Key('models_back_to_settings_button'),
        tooltip: _Labels.back,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.arrowBack,
          fallbackIcon: Icons.arrow_back_rounded,
          size: _actionIconSize,
          color: iconColor,
        ),
        onPressed: onBack,
      ),
      title: Text(
        isCompact ? _Labels.compactTitle : StringConstants.modelsTitle,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
      ),
      actions: <Widget>[
        PopupMenuButton<_AddModelMenuAction>(
          key: addMenuKey,
          useRootNavigator: true,
          tooltip: _Labels.add,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.plus,
            fallbackIcon: Icons.add_rounded,
            size: _actionIconSize,
            color: iconColor,
          ),
          onSelected: (_AddModelMenuAction action) {
            switch (action) {
              case _AddModelMenuAction.importModel:
                onImportModel();
              case _AddModelMenuAction.addRemoteModel:
                onAddRemoteModel();
            }
          },
          itemBuilder: (BuildContext context) =>
              <PopupMenuEntry<_AddModelMenuAction>>[
            _item<_AddModelMenuAction>(
              const Key('import_model_button'),
              Icons.file_open_outlined,
              _Labels.importModel,
              _AddModelMenuAction.importModel,
              svgGlyph: OnboardingSvgGlyph.localFolder,
            ),
            _item<_AddModelMenuAction>(
              const Key('model_manager_add_remote_model_button'),
              Icons.add_link_rounded,
              _Labels.addCloud,
              _AddModelMenuAction.addRemoteModel,
              svgGlyph: OnboardingSvgGlyph.linkChain,
            ),
          ],
        ),
        PopupMenuButton<_ModelManagerMenuAction>(
          key: moreMenuKey,
          useRootNavigator: true,
          tooltip: _Labels.more,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.moreVertical,
            fallbackIcon: Icons.more_vert_rounded,
            size: _actionIconSize,
            color: iconColor,
          ),
          onSelected: (_ModelManagerMenuAction action) {
            switch (action) {
              case _ModelManagerMenuAction.openBenchmark:
                onOpenBenchmark?.call();
              case _ModelManagerMenuAction.openAdapters:
                onOpenAdapters();
              case _ModelManagerMenuAction.openTrainingStudio:
                onOpenTrainingStudio();
              case _ModelManagerMenuAction.showHfMirror:
                onShowHfMirror();
            }
          },
          itemBuilder: (BuildContext context) =>
              <PopupMenuEntry<_ModelManagerMenuAction>>[
            _item<_ModelManagerMenuAction>(
              const Key('model_manager_open_benchmark_button'),
              Icons.speed_rounded,
              _Labels.benchmark,
              _ModelManagerMenuAction.openBenchmark,
              enabled: onOpenBenchmark != null,
            ),
            _item<_ModelManagerMenuAction>(
              const Key('model_manager_open_lora_adapters_button'),
              Icons.extension_outlined,
              _Labels.adapters,
              _ModelManagerMenuAction.openAdapters,
              svgGlyph: OnboardingSvgGlyph.loraLayers,
            ),
            _item<_ModelManagerMenuAction>(
              const Key('model_manager_open_training_studio_button'),
              Icons.school_outlined,
              _Labels.training,
              _ModelManagerMenuAction.openTrainingStudio,
            ),
            _item<_ModelManagerMenuAction>(
              const Key('model_manager_hf_mirror_button'),
              Icons.cloud_sync_outlined,
              _Labels.mirror,
              _ModelManagerMenuAction.showHfMirror,
            ),
          ],
        ),
      ],
    );
  }

  static PopupMenuItem<T> _item<T>(
    Key key,
    IconData icon,
    String label,
    T value, {
    bool enabled = true,
    OnboardingSvgGlyph? svgGlyph,
  }) {
    return PopupMenuItem<T>(
      key: key,
      value: value,
      enabled: enabled,
      child: Row(
        children: <Widget>[
          if (svgGlyph != null)
            OnboardingSvgIcon(
              glyph: svgGlyph,
              fallbackIcon: icon,
              size: LayoutConstants.iconSizeSmall,
            )
          else
            Icon(icon, size: LayoutConstants.iconSizeSmall),
          const SizedBox(width: LayoutConstants.spacingMedium),
          Flexible(child: Text(label, overflow: TextOverflow.ellipsis)),
        ],
      ),
    );
  }
}

abstract final class _Labels {
  static const String back = 'Back';
  static const String compactTitle = 'Models';
  static const String add = 'Add model';
  static const String more = 'More';
  static const String importModel = 'Import model file';
  static const String addCloud = 'Connect cloud model';
  static const String benchmark = 'Benchmark active model';
  static const String adapters = 'LoRA adapters';
  static const String training = 'Training studio';
  static const String mirror = 'Hub mirror';
}
