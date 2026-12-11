part of 'model_manager_screen.dart';

/// Extension on [_ModelManagerScreenState] delegating model card rendering to [ModelCard] (`L18.15`, `L115.B.2`, `L165.F.1`).
extension _ModelManagerCardExt on _ModelManagerScreenState {
  Widget _buildModelCard(
    BuildContext context,
    ThemeData theme,
    ModelItem model,
    ModelManagerNotifier notifier, {
    required BrowserModelVerdict verdict,
    bool allowBestEffortStorage = false,
    bool isActiveModel = false,
  }) {
    return ModelCard(
      model: model,
      notifier: notifier,
      verdict: verdict,
      allowBestEffortStorage: allowBestEffortStorage,
      isActiveModel: isActiveModel,
    );
  }
}
