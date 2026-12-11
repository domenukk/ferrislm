import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../rust/api/mirror/models.dart';
import '../constants/app_constants.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_backend_service.dart';

/// Default browser WebGPU KV-cache context ceiling (`8,192` tokens) fitting 4B checkpoints within WASM32/WebGPU limits.
const int kBrowserWebGpuMaxContextLength = 8192;

/// Provider for the active [WebWorkerRpcTransport] (`BrowserWorkerRpcTransport` on Web,
/// `InMemoryWorkerRpcTransport` on host VM / tests).
final webWorkerRpcTransportProvider = Provider<WebWorkerRpcTransport>((ref) {
  final WebWorkerRpcTransport transport = WebWorkerRpcTransport();
  ref.onDispose(transport.dispose);
  return transport;
});

/// Provider for the [WebGpuWorkerBackendService] instance.
final webGpuWorkerBackendServiceProvider = Provider<WebGpuWorkerBackendService>(
  (ref) {
    final WebWorkerRpcTransport transport = ref.watch(
      webWorkerRpcTransportProvider,
    );
    final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
      transport: transport,
      defaultMaxContextLength: kIsWeb
          ? kBrowserWebGpuMaxContextLength
          : AppConstants.defaultMaxContextLength,
    );
    ref.onDispose(service.dispose);
    return service;
  },
);

/// Provider exposing the [HfBrowserDownloadNotifier] and [HfBrowserDownloadState]
/// synchronized with [webGpuWorkerBackendServiceProvider].
final hfBrowserDownloadProvider =
    StateNotifierProvider<HfBrowserDownloadNotifier, HfBrowserDownloadState>((
  ref,
) {
  final WebGpuWorkerBackendService service = ref.watch(
    webGpuWorkerBackendServiceProvider,
  );
  return service.downloadNotifier;
});

/// Error reply (or protocol violation) received from the `flm-web` Web Worker for a request.
class WebGpuWorkerException implements Exception {
  final int requestId;
  final String error;

  const WebGpuWorkerException({required this.requestId, required this.error});

  @override
  String toString() => 'WebGpuWorkerException(request $requestId): $error';
}

/// Computes a [SwarmActivitySummary] from active worker [RunSnapshot] entries.
SwarmActivitySummary buildWorkerSwarmActivitySummary(List<RunSnapshot> runs) =>
    ClientAgenticRunHelper.computeSwarmActivitySummary(runs);

/// Immutable queue mutation helpers for [TurnQueueController] in [WebGpuWorkerBackendService].
extension TurnQueueControllerMutations on TurnQueueController {
  TurnQueueController? reordered(int fromIndex, int toIndex) {
    if (fromIndex < 0 || fromIndex >= items.length) return null;
    final List<QueuedMessageItem> updated = List<QueuedMessageItem>.from(items);
    final QueuedMessageItem item = updated.removeAt(fromIndex);
    final int target = toIndex > fromIndex ? toIndex - 1 : toIndex;
    updated.insert(target.clamp(0, updated.length), item);
    return TurnQueueController(
      conversationId: conversationId,
      items: updated,
      state: state,
    );
  }

  TurnQueueController? withEditedItem(
    String queueId,
    String newText,
    List<String> newAttachments,
  ) {
    final int idx = items.indexWhere(
      (QueuedMessageItem it) => it.queueId == queueId,
    );
    if (idx < 0) return null;
    final QueuedMessageItem old = items[idx];
    final QueuedMessageItem edited = QueuedMessageItem(
      queueId: old.queueId,
      kind: old.kind,
      promptText: newText,
      attachmentIds: newAttachments,
      createdAtMs: old.createdAtMs,
    );
    final List<QueuedMessageItem> updated = List<QueuedMessageItem>.from(items)
      ..[idx] = edited;
    return TurnQueueController(
      conversationId: conversationId,
      items: updated,
      state: state,
    );
  }

  TurnQueueController withQueueState(QueueState nextState) =>
      TurnQueueController(
        conversationId: conversationId,
        items: items,
        state: nextState,
      );

  TurnQueueController cleared() => TurnQueueController(
        conversationId: conversationId,
        items: const <QueuedMessageItem>[],
        state: state,
      );
}
