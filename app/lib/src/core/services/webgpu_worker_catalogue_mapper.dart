import '../../rust/api/dto.dart';
import 'known_hub_aliases_generated.dart';
import 'worker_protocol_generated/payloads.dart';

/// Maps OPFS cached model entries and known hub aliases into [ModelCatalogueEntry] records.
abstract final class WebGpuWorkerCatalogueMapper {
  /// Canonical runtime family identifier for local weight checkpoints.
  static const String runtimeFamilyLocalWeights = 'local_weights';

  /// Provider badge label for in-browser WebGPU local weight checkpoints.
  static const String providerLabelWebGpu = 'Local Weights (WebGPU)';

  /// Canonical JSON wire key carrying a flat Rust-computed composite score.
  static const String wireKeyOptimalScore = 'optimal_score';

  /// Canonical JSON wire key carrying a nested Rust `OptimalRankBreakdown` object.
  static const String wireKeyOptimalRank = 'optimal_rank';

  /// Canonical JSON wire key inside `optimal_rank` carrying the `[0.0, 100.0]` total score.
  static const String wireKeyTotalScore = 'total_score';

  /// Extracts a finite Rust-computed composite `Optimal` score (`0.0..=100.0`) from wire JSON
  /// without performing any Dart-side re-scoring (`L198.F`).
  static double? extractOptimalScore(Map<String, dynamic> entry) {
    final Object? direct = entry[wireKeyOptimalScore];
    if (direct is num) {
      final double value = direct.toDouble();
      return value.isFinite ? value : null;
    }
    final Object? nested = entry[wireKeyOptimalRank];
    if (nested is Map<String, dynamic>) {
      final Object? total = nested[wireKeyTotalScore];
      if (total is num) {
        final double value = total.toDouble();
        return value.isFinite ? value : null;
      }
    }
    return null;
  }

  /// Appends every Rust-mirrored [KnownHubAliases] entry that is not already cached in
  /// OPFS as a `notInstalled` row, mirroring `ChatApp::list_catalogue` on native.
  static List<ModelCatalogueEntry> mergeWithKnownAliases(
    List<ModelCatalogueEntry> cached,
  ) {
    final Set<String> cachedRepos = cached
        .map((ModelCatalogueEntry e) => (e.hubRepo ?? e.id).toLowerCase())
        .toSet();
    final List<ModelCatalogueEntry> merged = List<ModelCatalogueEntry>.from(
      cached,
    );
    for (final KnownHubAlias alias in KnownHubAliases.all) {
      if (cachedRepos.contains(alias.repo.toLowerCase()) ||
          cachedRepos.contains(alias.alias.toLowerCase())) {
        continue;
      }
      merged.add(
        ModelCatalogueEntry(
          id: alias.alias,
          displayName: alias.alias,
          runtimeFamily: runtimeFamilyLocalWeights,
          providerLabel: providerLabelWebGpu,
          appRamOverheadBytes: BigInt.from(alias.weightBytes),
          sizeTag: alias.sizeTag,
          hubRepo: alias.repo,
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      );
    }
    return List<ModelCatalogueEntry>.unmodifiable(merged);
  }

  /// Converts a [WorkerOpfsCachedModelEntry] to a [ModelCatalogueEntry].
  static ModelCatalogueEntry opfsEntryToCatalogue(
    WorkerOpfsCachedModelEntry entry,
    String localPath,
  ) {
    final KnownHubAlias? alias = KnownHubAliases.tryResolve(entry.repoId);
    final int effectiveWeightBytes =
        entry.totalBytes > 0 ? entry.totalBytes : (alias?.weightBytes ?? 0);
    return ModelCatalogueEntry(
      id: alias?.alias ?? entry.repoId,
      displayName: alias?.alias ?? entry.repoId,
      runtimeFamily: runtimeFamilyLocalWeights,
      providerLabel: providerLabelWebGpu,
      appRamOverheadBytes: BigInt.from(effectiveWeightBytes),
      sizeTag: alias?.sizeTag ??
          KnownHubAliases.suggestedSizeTagFromWeightBytes(effectiveWeightBytes),
      hubRepo: alias?.repo ?? entry.repoId,
      installState: ModelInstallState.ready,
      statusMessage: null,
      localPath: localPath,
      diskUsageBytes: BigInt.from(entry.totalBytes),
      architecture: null,
      numHiddenLayers: null,
      quantization: null,
      supportsVision: false,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
    );
  }
}
