import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/model.dart' as frb_model;
import '../../../rust/frb_generated.dart';
import '../../model/models/model_item.dart';
import '../../model/providers/model_manager_provider.dart';

export '../../model/providers/model_manager_provider.dart';

/// Invokes the backend/FFI `select_model` eager background mount notification (`L153.E.2`, `L168.A.2`).
Future<void> selectModel(
  BackendService backendService,
  String modelId,
) async {
  final String trimmed = modelId.trim();
  if (trimmed.isEmpty) {
    return;
  }
  if (!isRealRustLibBridgeReady) {
    return;
  }
  try {
    await frb_model.selectModel(modelId: trimmed);
  } catch (err, stackTrace) {
    debugPrint('selectModel dispatch failed: $err\n$stackTrace');
    rethrow;
  }
}

/// Controller coordinating model selection and eager background mounting (`L153.E.2`).
class ModelSelectionController extends StateNotifier<String?> {
  final Ref _ref;
  final Future<void> Function(BackendService backend, String modelId)
      _selectModelInvoker;

  ModelSelectionController(
    this._ref, {
    Future<void> Function(BackendService backend, String modelId)?
        selectModelInvoker,
  })  : _selectModelInvoker = selectModelInvoker ?? selectModel,
        super(null);

  /// Selects [modelId] in [ModelManagerNotifier] and triggers `select_model` eager mounting once ready.
  Future<void> select(String modelId) async {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) {
      return;
    }
    final ModelManagerState managerState = _ref.read(modelManagerProvider);
    final ModelItem? target =
        managerState.models.where((ModelItem m) => m.id == trimmed).firstOrNull;
    final ModelRuntimeFamilyKind family =
        ModelRuntimeFamilyKind.fromSlugOrId(slug: '', modelId: trimmed);
    final bool requiresDownload = family.requiresDownload;
    if (requiresDownload && (target == null || !target.isReady)) {
      _ref.read(modelManagerProvider.notifier).selectActiveModel(trimmed);
      return;
    }
    final String? previousModelId = state;
    state = trimmed;
    _ref.read(modelManagerProvider.notifier).selectActiveModel(trimmed);
    final BackendService backend = _ref.read(backendServiceProvider);
    try {
      await _selectModelInvoker(backend, trimmed);
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelSelectionController] select($trimmed) failed: $err\n$stackTrace',
      );
      state = previousModelId;
      _ref.read(modelManagerProvider.notifier).recordSelectionError(
            err.toString(),
            failedModelId: trimmed,
          );
      rethrow;
    }
  }
}

/// Provider for [ModelSelectionController] (`L153.E.2`).
final StateNotifierProvider<ModelSelectionController, String?>
    modelSelectionProvider =
    StateNotifierProvider<ModelSelectionController, String?>(
  (Ref ref) => ModelSelectionController(ref),
);
