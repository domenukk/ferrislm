import 'dart:math' as math;

import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/dto.dart'
    show
        DownloadProgress_Downloading,
        DownloadProgress_Ready,
        DownloadProgress_Repacking,
        DownloadProgress_Verifying;
import '../../composer/providers/composer_provider.dart';
import '../models/model_item.dart';
import '../providers/hf_browser_download_notifier.dart'
    show HfBrowserDownloadNotifier, HfBrowserDownloadState;
import '../providers/model_manager_provider.dart';
import 'cloud_tier_controls.dart';
import 'widgets/onboarding_hardware_probe_banner.dart'
    show hasHardwareGpuAcceleration;

/// Resolves per-model onboarding readiness, download progress, pause/cancel routing,
/// and native Local Disk checkpoint registration across native and Web targets (`L181.D`).
abstract final class OnboardingDownloadStateResolver {
  /// Returns `true` when [item] corresponds to onboarding alias or repo [modelId].
  static bool matchesCatalogueItem(ModelItem item, String modelId) {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) return false;
    final String lower = trimmed.toLowerCase();
    if (item.id.toLowerCase() == lower ||
        item.name.toLowerCase() == lower ||
        (item.hubRepo ?? '').toLowerCase() == lower) {
      return true;
    }
    if (ModelManagerNotifier.matchesModelId(item, trimmed)) {
      return true;
    }
    final String? aliasRepo = KnownHubAliases.tryResolve(trimmed)?.repo;
    return aliasRepo != null &&
        ModelManagerNotifier.matchesModelId(item, aliasRepo);
  }

  /// Returns `true` when the browser worker's [activeRepoId] matches [candidateModelId].
  static bool matchesBrowserRepo(String activeRepoId, String candidateModelId) {
    final String cleanActive = activeRepoId.trim();
    final String cleanCandidate = candidateModelId.trim();
    if (cleanActive.isEmpty || cleanCandidate.isEmpty) {
      return false;
    }
    if (ModelManagerNotifier.matchesModelKey(cleanActive, cleanCandidate)) {
      return true;
    }
    final String? resolvedRepo =
        KnownHubAliases.tryResolve(cleanCandidate)?.repo;
    if (resolvedRepo != null &&
        ModelManagerNotifier.matchesModelKey(cleanActive, resolvedRepo)) {
      return true;
    }
    final String? activeAliasRepo =
        KnownHubAliases.tryResolve(cleanActive)?.repo;
    return activeAliasRepo != null &&
        (ModelManagerNotifier.matchesModelKey(
                activeAliasRepo, cleanCandidate) ||
            (resolvedRepo != null &&
                ModelManagerNotifier.matchesModelKey(
                  activeAliasRepo,
                  resolvedRepo,
                )));
  }

  /// Returns `true` when [modelId] is installed locally or verified in browser storage.
  static bool isModelDownloaded(
    String modelId, {
    required ModelManagerState modelState,
    required HfBrowserDownloadState? hfDownloadState,
    required bool isWeb,
  }) {
    if (isWeb &&
        hfDownloadState != null &&
        hfDownloadState.isVerifiedInOpfs &&
        matchesBrowserRepo(hfDownloadState.repoId, modelId)) {
      return true;
    }
    return modelState.models.any(
      (ModelItem m) => m.isReady && matchesCatalogueItem(m, modelId),
    );
  }

  /// Returns `true` strictly for the specific [modelId] currently downloading.
  static bool isModelDownloading(
    String modelId, {
    required ModelManagerState modelState,
    required HfBrowserDownloadState? hfDownloadState,
    required bool isWeb,
  }) {
    if (isWeb &&
        hfDownloadState != null &&
        hfDownloadState.isDownloading &&
        matchesBrowserRepo(hfDownloadState.repoId, modelId)) {
      return true;
    }
    return modelState.models.any(
      (ModelItem m) => m.isDownloading && matchesCatalogueItem(m, modelId),
    );
  }

  /// Returns `true` strictly for the specific [modelId] that has a paused download.
  static bool isModelDownloadPaused(
    String modelId, {
    required ModelManagerState modelState,
    required HfBrowserDownloadState? hfDownloadState,
    required bool isWeb,
  }) {
    if (isWeb &&
        hfDownloadState != null &&
        hfDownloadState.isIdle &&
        hfDownloadState.doneBytes > 0 &&
        hfDownloadState.totalBytes > hfDownloadState.doneBytes &&
        matchesBrowserRepo(hfDownloadState.repoId, modelId)) {
      return true;
    }
    return modelState.models.any(
      (ModelItem m) => m.isDownloadPaused && matchesCatalogueItem(m, modelId),
    );
  }

  /// Computes `[0.0, 1.0]` download progress scoped strictly to [modelId].
  static double resolveProgress(
    String modelId, {
    required ModelManagerState modelState,
    required HfBrowserDownloadState? hfDownloadState,
    required bool isWeb,
  }) {
    if (isWeb && hfDownloadState != null) {
      if (matchesBrowserRepo(hfDownloadState.repoId, modelId)) {
        return hfDownloadState.progressFraction;
      }
    }
    for (final ModelItem m in modelState.models) {
      if (!matchesCatalogueItem(m, modelId)) continue;
      final Object? p = m.progress;
      if (p is DownloadProgress_Downloading) {
        return p.totalBytes > BigInt.zero
            ? (p.doneBytes.toDouble() / p.totalBytes.toDouble()).clamp(0.0, 1.0)
            : 0.0;
      }
      if (p is DownloadProgress_Verifying) {
        return p.bytesTotal > BigInt.zero
            ? (p.bytesDone.toDouble() / p.bytesTotal.toDouble()).clamp(0.0, 1.0)
            : 0.0;
      }
      if (p is DownloadProgress_Repacking) {
        return p.tensorsTotal > 0
            ? (p.tensorsDone / p.tensorsTotal).clamp(0.0, 1.0)
            : 0.0;
      }
      if (p is DownloadProgress_Ready) {
        return 1.0;
      }
    }
    return 0.0;
  }

  /// Formats human-readable download progress detail scoped strictly to [modelId].
  static String? formatStatusDetail(
    String modelId, {
    required ModelManagerState modelState,
    HfBrowserDownloadState? hfDownloadState,
    bool isWeb = false,
  }) {
    if (isWeb &&
        hfDownloadState != null &&
        hfDownloadState.totalBytes > 0 &&
        matchesBrowserRepo(hfDownloadState.repoId, modelId) &&
        (hfDownloadState.isDownloading || hfDownloadState.doneBytes > 0) &&
        !hfDownloadState.isVerifiedInOpfs) {
      final String doneStr =
          FormattingUtils.formatBytes(hfDownloadState.doneBytes);
      final String totalStr =
          FormattingUtils.formatBytes(hfDownloadState.totalBytes);
      if (!hfDownloadState.isDownloading) {
        return '$doneStr / $totalStr';
      }
      final String speedStr = hfDownloadState.bytesPerSec > 0
          ? ' (${FormattingUtils.formatBytesPerSecond(hfDownloadState.bytesPerSec)})'
          : '';
      final String etaStr = hfDownloadState.etaSecs != null
          ? ' · ${FormattingUtils.formatDurationRemaining(hfDownloadState.etaSecs!)}'
          : '';
      return '$doneStr / $totalStr$speedStr$etaStr';
    }
    for (final ModelItem m in modelState.models) {
      if (!matchesCatalogueItem(m, modelId)) continue;
      final Object? p = m.progress;
      if (p is DownloadProgress_Downloading && p.totalBytes > BigInt.zero) {
        final String doneStr = FormattingUtils.formatBytes(p.doneBytes.toInt());
        final String totalStr =
            FormattingUtils.formatBytes(p.totalBytes.toInt());
        if (m.isDownloadPaused) {
          return '$doneStr / $totalStr';
        }
        final String speedStr = p.bytesPerS > 0
            ? ' (${FormattingUtils.formatBytesPerSecond(p.bytesPerS)})'
            : '';
        final String etaStr = p.etaSecs != null
            ? ' · ${FormattingUtils.formatDurationRemaining(p.etaSecs!.toInt())}'
            : '';
        return '$doneStr / $totalStr$speedStr$etaStr';
      }
      if (p is DownloadProgress_Verifying) {
        final String doneStr = FormattingUtils.formatBytes(p.bytesDone.toInt());
        final String totalStr =
            FormattingUtils.formatBytes(p.bytesTotal.toInt());
        return 'Verifying: $doneStr / $totalStr';
      }
      if (p is DownloadProgress_Repacking) {
        return 'Repacking: ${p.tensorsDone} / ${p.tensorsTotal} tensors';
      }
    }
    return null;
  }

  /// Routes pause to [hfDownloadNotifier] on Web (when matching [modelId]) or [modelNotifier] natively.
  static Future<void> pauseDownload(
    String modelId, {
    required ModelManagerNotifier modelNotifier,
    required HfBrowserDownloadNotifier? hfDownloadNotifier,
    required bool isWeb,
  }) {
    if (isWeb &&
        hfDownloadNotifier != null &&
        matchesBrowserRepo(hfDownloadNotifier.currentState.repoId, modelId)) {
      return hfDownloadNotifier.pauseDownload();
    }
    return modelNotifier.pauseDownload(modelId);
  }

  /// Routes cancel to [hfDownloadNotifier] on Web (when matching [modelId]) or [modelNotifier] natively.
  static Future<void> cancelDownload(
    String modelId, {
    required ModelManagerNotifier modelNotifier,
    required HfBrowserDownloadNotifier? hfDownloadNotifier,
    required bool isWeb,
  }) {
    if (isWeb &&
        hfDownloadNotifier != null &&
        matchesBrowserRepo(hfDownloadNotifier.currentState.repoId, modelId)) {
      return hfDownloadNotifier.cancelDownload();
    }
    return modelNotifier.cancelDownload(modelId);
  }

  /// Minimum memory threshold (`4 GiB` in MiB) before stepping down to the tiny sub-1B tier.
  static const int sub1BRamCeilingMib = 4096;

  /// Minimum memory threshold (`6 GiB` in MiB) before stepping down to the compact 4B tier.
  static const int smallModelRamCeilingMib = 6144;

  static const String _defaultLocalError =
      'Could not load the selected local checkpoint.';
  static const String _defaultOfficialAlias = 'edge0-8b';
  static const String _tinyOfficialAlias = 'qwen3.5-0.8b';
  static const String _small2bOfficialAlias = 'qwen3.5-2b';
  static const String _small4bOfficialAlias = 'qwen3.5-4b';

  /// Classifies a [KnownHubAlias] into its canonical [ModelTierSlotOption] using
  /// generated `KnownHubAliases` weight byte thresholds (with parameter-count fallback).
  static ModelTierSlotOption slotForAlias(KnownHubAlias alias) {
    if (alias.weightBytes > 0) {
      if (alias.weightBytes <= KnownHubAliases.maxBytesSub1B) {
        return ModelTierSlotOption.tiny;
      }
      if (alias.weightBytes <= KnownHubAliases.maxBytes4B) {
        return ModelTierSlotOption.small;
      }
      if (alias.weightBytes <= KnownHubAliases.maxBytes8B) {
        return ModelTierSlotOption.medium;
      }
      if (alias.weightBytes <= KnownHubAliases.maxBytes10BTo20B) {
        return ModelTierSlotOption.large;
      }
      return ModelTierSlotOption.xlarge;
    }
    final RegExpMatch? match = RegExp(
      r'(?:^|[^0-9.])([0-9]+(?:\.[0-9]+)?)b(?:[^0-9a-z]|$)',
      caseSensitive: false,
    ).firstMatch(alias.alias);
    final double paramsB = double.tryParse(match?.group(1) ?? '') ?? 4.0;
    if (paramsB <= 1.8) return ModelTierSlotOption.tiny;
    if (paramsB <= 5.0) return ModelTierSlotOption.small;
    if (paramsB <= 10.0) return ModelTierSlotOption.medium;
    if (paramsB <= 22.0) return ModelTierSlotOption.large;
    return ModelTierSlotOption.xlarge;
  }

  /// Resolves the recommended official onboarding alias honoring the Rust
  /// `hardware_probe` preset (`qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `edge0-8b`)
  /// and hardware acceleration availability.
  static String recommendOfficialAlias(
    ffi_bridge.HardwareProbeResult? probe,
    List<KnownHubAlias> availableAliases,
  ) {
    if (probe == null) {
      return _defaultOfficialAlias;
    }
    bool containsAlias(String target) => availableAliases.any(
          (KnownHubAlias a) => a.alias.toLowerCase() == target,
        );
    final String preset = probe.recommendedModelPreset.trim().toLowerCase();
    if (preset.startsWith(_tinyOfficialAlias) ||
        preset.startsWith('qwen3-0.6b')) {
      return _tinyOfficialAlias;
    }
    if (preset.startsWith(_small2bOfficialAlias) &&
        containsAlias(_small2bOfficialAlias)) {
      return _small2bOfficialAlias;
    }
    if (preset.startsWith(_small4bOfficialAlias) &&
        containsAlias(_small4bOfficialAlias)) {
      return _small4bOfficialAlias;
    }
    final bool hasSmall = containsAlias(_small4bOfficialAlias);
    final bool hasGpu = hasHardwareGpuAcceleration(probe);
    final int effectiveMemMib = hasGpu
        ? math.max(probe.availableVramMib, probe.availableRamMib)
        : probe.availableRamMib;
    if (effectiveMemMib > 0 && effectiveMemMib < sub1BRamCeilingMib) {
      return _tinyOfficialAlias;
    }
    if (!hasGpu ||
        (effectiveMemMib > 0 && effectiveMemMib < smallModelRamCeilingMib)) {
      return hasSmall ? _small4bOfficialAlias : _tinyOfficialAlias;
    }
    return _defaultOfficialAlias;
  }

  /// Registers and activates a local model path via [ModelManagerNotifier.registerLocalDiskModel].
  static Future<bool> registerAndSelectLocalDiskPath(
    String localPath, {
    required ModelManagerNotifier modelNotifier,
    required UnifiedTierCatalogueNotifier tierNotifier,
    ComposerNotifier? composerNotifier,
  }) async {
    final bool ok = await modelNotifier.registerLocalDiskModel(localPath);
    if (!ok) return false;
    final String activeId = modelNotifier.mountedModelId ?? localPath.trim();
    tierNotifier.syncOnboardingTierSelections(
      readyLocalModelIds: <String>[activeId],
    );
    composerNotifier?.setModelOverride(activeId);
    return true;
  }

  /// Registers and activates a local model path, returning `null` on success or a
  /// user-visible error message when validation/mounting fails so callers can keep
  /// the onboarding dialog open with inline feedback.
  static Future<String?> registerLocalDiskPathWithError(
    String localPath, {
    required ModelManagerNotifier modelNotifier,
    required UnifiedTierCatalogueNotifier tierNotifier,
    ComposerNotifier? composerNotifier,
  }) async {
    final bool ok = await registerAndSelectLocalDiskPath(
      localPath,
      modelNotifier: modelNotifier,
      tierNotifier: tierNotifier,
      composerNotifier: composerNotifier,
    );
    if (ok) {
      return null;
    }
    final String? err = modelNotifier.lastErrorMessage?.trim();
    return (err != null && err.isNotEmpty) ? err : _defaultLocalError;
  }
}
