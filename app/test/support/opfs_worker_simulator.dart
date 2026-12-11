import 'dart:async';

import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';

/// Download hook invoked by [OpfsWorkerSimulator] for `download_hf_model` requests.
typedef OpfsDownloadHandler = Future<void> Function(
  int requestId,
  String repoId,
  void Function(Map<String, dynamic>) emit,
);

/// Test-only stand-in for the `flm-web` worker's OPFS/probe side.
///
/// Answers `list_cached_opfs_models` from [cached], `probe` with [probeStatus],
/// `initialize` with a successful init result, `delete_opfs_model` by evicting the
/// repository, and delegates `download_hf_model` to [onDownload]. Every reply is
/// built from the parsed request, so no repository id is ever invented here.
class OpfsWorkerSimulator {
  /// Repositories currently reported as verified in OPFS.
  final Set<String> cached;

  /// Byte size reported for every cached repository.
  final int repoBytes;

  /// Capability status returned for `probe` requests.
  final WorkerCapabilityProbeStatus probeStatus;

  /// Optional download script; downloads are ignored when null.
  final OpfsDownloadHandler? onDownload;

  final List<Timer> _timers = <Timer>[];

  OpfsWorkerSimulator({
    this.onDownload,
    this.probeStatus = const WorkerCapabilityProbeStatus.supported(),
    this.repoBytes = 4972000000,
    Iterable<String> cached = const <String>[],
  }) : cached = cached.toSet();

  /// Simulator whose downloads report 50% progress immediately and finish
  /// (verifying + ready) after [completionDelay].
  factory OpfsWorkerSimulator.scriptedDownload({
    required Duration completionDelay,
    WorkerCapabilityProbeStatus probeStatus =
        const WorkerCapabilityProbeStatus.supported(),
    int repoBytes = 4972000000,
    double bytesPerSecond = 104857600.0,
    int etaSecs = 24,
  }) {
    late final OpfsWorkerSimulator simulator;
    simulator = OpfsWorkerSimulator(
      probeStatus: probeStatus,
      repoBytes: repoBytes,
      onDownload: (
        int requestId,
        String repoId,
        void Function(Map<String, dynamic>) emit,
      ) async {
        emit(
          WorkerResponseMessage.downloadProgress(
            requestId: requestId,
            repoId: repoId,
            progress: WorkerDownloadProgressPayload.downloading(
              doneBytes: repoBytes ~/ 2,
              totalBytes: repoBytes,
              bytesPerS: bytesPerSecond,
              etaSecs: etaSecs,
            ),
          ).toJson(),
        );
        simulator._timers.add(
          Timer(completionDelay, () {
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.verifying(
                  bytesDone: repoBytes,
                  bytesTotal: repoBytes,
                ),
              ).toJson(),
            );
            simulator.cached.add(repoId);
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.ready(
                  path: WebGpuWorkerBackendService.opfsModelPath(repoId),
                  bytesOnDisk: repoBytes,
                ),
              ).toJson(),
            );
          }),
        );
      },
    );
    return simulator;
  }

  /// Transport wired to [handle].
  InMemoryWorkerRpcTransport buildTransport() =>
      InMemoryWorkerRpcTransport(onRequest: handle);

  /// Cancels pending scripted timers.
  void dispose() {
    for (final Timer timer in _timers) {
      timer.cancel();
    }
    _timers.clear();
  }

  /// Handles one parsed worker request.
  Future<void> handle(
    Map<String, dynamic> req,
    void Function(Map<String, dynamic>) emit,
  ) async {
    final WorkerRequestMessage request = WorkerRequestMessage.fromJson(req);
    switch (request) {
      case WorkerRequestListCachedOpfsModels(:final int requestId):
        emit(
          WorkerResponseMessage.cachedModelsList(
            requestId: requestId,
            models: <WorkerOpfsCachedModelEntry>[
              for (final String repo in cached)
                WorkerOpfsCachedModelEntry(
                  repoId: repo,
                  totalBytes: repoBytes,
                  verifiedFiles: 1,
                ),
            ],
          ).toJson(),
        );
      case WorkerRequestDownloadHfModel(
          :final int requestId,
          :final String repoId,
        ):
        final OpfsDownloadHandler? handler = onDownload;
        if (handler != null) {
          unawaited(handler(requestId, repoId, emit));
        }
      case WorkerRequestProbe():
        emit(WorkerResponseMessage.probeResult(probeStatus).toJson());
      case WorkerRequestInitialize():
        emit(const WorkerResponseMessage.initResult(success: true).toJson());
      case WorkerRequestDeleteOpfsModel(
          :final int requestId,
          :final String repoId,
        ):
        cached.remove(repoId);
        emit(
          WorkerResponseMessage.modelDeleted(
            requestId: requestId,
            repoId: repoId,
          ).toJson(),
        );
      case WorkerRequestGenerate():
      case WorkerRequestAbort():
      case WorkerRequestRenderMarkdown():
      case WorkerRequestRenderHighlightedCode():
        break;
    }
  }
}
