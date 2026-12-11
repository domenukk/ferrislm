part of 'model_manager_provider.dart';

const String _kOpfsModelsPrefix = 'opfs://models/';
const String _kFileUriPrefixLower = 'file://';
const String _kPrefixOsSlash = 'os/';
const String _kPrefixOsColon = 'os:';
const String _kPrefixCloudColon = 'cloud:';
const String _kPrefixRemoteColon = 'remote:';
const String _kSanitizedRepoSep = '__';
const String _kDfExecutable = 'df';
const String _kDfPosixKibibytesFlag = '-Pk';
const String _kDfEndOfOptionsFlag = '--';
const String _kDownloadStoppedQueueReason =
    'Model download stopped. Download or connect a model to resume queued messages.';

final RegExp _kWindowsDrivePathPrefix = RegExp(r'^[A-Za-z]:[/\\]');
final RegExp _kTrailingPathSlashes = RegExp(r'/+$');

/// Canonical model-identity normalization, deletion lifecycle, and POSIX `df -Pk`
/// probing helpers for [ModelManagerNotifier].
extension _ModelDeleteAndIdentityExt on ModelManagerNotifier {
  static bool _isFilesystemPath(String s) =>
      s.startsWith('/') ||
      s.startsWith(r'\') ||
      s.toLowerCase().startsWith(_kFileUriPrefixLower) ||
      _kWindowsDrivePathPrefix.hasMatch(s);

  static bool _isNamespacedId(String lower) =>
      lower.startsWith(_kPrefixOsSlash) ||
      lower.startsWith(_kPrefixOsColon) ||
      lower.startsWith(_kPrefixCloudColon) ||
      lower.startsWith(_kPrefixRemoteColon);

  /// Produces a canonical lowercase model identity key across aliases, `owner__repo`,
  /// `opfs://models/...`, namespaced `cloud:`/`os:`/`remote:`, and filesystem paths.
  static String _canonicalModelKey(String id) {
    String trimmed = id.trim();
    if (trimmed.isEmpty) return '';
    if (trimmed.startsWith(_kOpfsModelsPrefix)) {
      trimmed = trimmed.substring(_kOpfsModelsPrefix.length).trim();
    }
    if (trimmed.isEmpty) return '';
    if (_isFilesystemPath(trimmed)) {
      String normalized = trimmed.replaceAll(r'\', '/');
      if (normalized.length > 1) {
        normalized = normalized.replaceFirst(_kTrailingPathSlashes, '');
      }
      return normalized.toLowerCase();
    }
    final String lower = trimmed.toLowerCase();
    if (_isNamespacedId(lower)) {
      return lower;
    }
    final String? aliasRepo = KnownHubAliases.tryResolve(trimmed)?.repo;
    if (aliasRepo != null) {
      return aliasRepo.toLowerCase();
    }
    if (!trimmed.contains('/') && trimmed.contains(_kSanitizedRepoSep)) {
      final List<String> parts = trimmed
          .split(_kSanitizedRepoSep)
          .map((String s) => s.trim())
          .toList(growable: false);
      if (parts.length == 2 && parts[0].isNotEmpty && parts[1].isNotEmpty) {
        final String slashRepo = '${parts[0]}/${parts[1]}';
        final String? aliasFromSlash =
            KnownHubAliases.tryResolve(slashRepo)?.repo;
        return (aliasFromSlash ?? slashRepo).toLowerCase();
      }
      if (parts.length == 3 && parts.every((String p) => p.isNotEmpty)) {
        return '${parts[0]}/${parts[1]}:${parts[2]}'.toLowerCase();
      }
    }
    return lower;
  }

  static bool _isTwoSegmentHubRepo(String canonical) {
    if (_isFilesystemPath(canonical) || _isNamespacedId(canonical)) {
      return false;
    }
    final int firstSlash = canonical.indexOf('/');
    return firstSlash > 0 &&
        firstSlash == canonical.lastIndexOf('/') &&
        firstSlash < canonical.length - 1;
  }

  static bool _isSingleSegmentSlug(String canonical) =>
      canonical.isNotEmpty &&
      !canonical.contains('/') &&
      !_isFilesystemPath(canonical) &&
      !_isNamespacedId(canonical);

  static bool _matchesModelKey(String a, String b) {
    final String canonA = _canonicalModelKey(a);
    final String canonB = _canonicalModelKey(b);
    if (canonA.isEmpty || canonB.isEmpty) return false;
    if (canonA == canonB) return true;
    if (_isSingleSegmentSlug(canonA) && _isTwoSegmentHubRepo(canonB)) {
      return canonB.substring(canonB.indexOf('/') + 1) == canonA;
    }
    if (_isSingleSegmentSlug(canonB) && _isTwoSegmentHubRepo(canonA)) {
      return canonA.substring(canonA.indexOf('/') + 1) == canonB;
    }
    return false;
  }

  static bool _matchesModelId(ModelItem item, String id) {
    final String trimmed = id.trim();
    if (trimmed.isEmpty) return false;
    if (_matchesModelKey(item.id, trimmed)) return true;
    final String? repo = item.hubRepo;
    if (repo != null && repo.trim().isNotEmpty) {
      if (_matchesModelKey(repo, trimmed)) return true;
    }
    return false;
  }

  static ModelItem _synthesizeReadyModelItem(String id, {int sizeBytes = 0}) {
    final String trimmed = id.trim();
    final bool isRepo = !_isFilesystemPath(trimmed) &&
        !_isNamespacedId(trimmed.toLowerCase()) &&
        (trimmed.contains('/') || trimmed.contains(_kSanitizedRepoSep));
    final String? normalizedRepo =
        isRepo ? trimmed.replaceAll(_kSanitizedRepoSep, '/') : null;
    return ModelItem(
      id: trimmed,
      name: trimmed,
      description: isRepo
          ? '$trimmed · Hugging Face checkpoint'
          : '$trimmed · Local checkpoint',
      sizeBytes: sizeBytes,
      status: ModelStatus.ready,
      installState: ModelInstallState.ready,
      hubRepo: normalizedRepo,
      capabilities: const ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    );
  }

  bool _isModelDeleting(String id, {String? hubRepo}) {
    if (_deletingModels.isEmpty) return false;
    for (final String deletingKey in _deletingModels) {
      if (_matchesModelKey(deletingKey, id)) return true;
      if (hubRepo != null &&
          hubRepo.trim().isNotEmpty &&
          _matchesModelKey(deletingKey, hubRepo)) {
        return true;
      }
    }
    return false;
  }

  bool _isRegisteredLocalModel(ModelItem item) {
    if (_registeredLocalPaths.isEmpty) return false;
    for (final String pathKey in _registeredLocalPaths) {
      if (_matchesModelId(item, pathKey)) return true;
    }
    return false;
  }

  Future<void> _deleteModelImpl(String modelId) async {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) return;

    if (trimmed.startsWith(_kPrefixCloudColon)) {
      if (!mounted) return;
      if (_mountedModelId != null &&
          _matchesModelKey(_mountedModelId!, trimmed)) {
        _mountedModelId = null;
      }
      final List<ModelItem> remaining = <ModelItem>[
        for (final ModelItem m in _currentState.models)
          if (!_matchesModelId(m, trimmed)) m,
      ];
      _updateState(
        _currentState.copyWith(
          models: remaining,
          clearActiveModel: _currentState.activeModelId != null &&
              _matchesModelKey(_currentState.activeModelId!, trimmed),
          clearError: true,
        ),
      );
      if (!_currentState.hasReadyModel) {
        _onModelUnavailable?.call(kZeroModelGuardPrompt);
      }
      return;
    }

    final String canonicalKey = _canonicalEpochKey(trimmed);
    if (!_deletingModels.add(canonicalKey)) {
      debugPrint(
        '[ModelManagerNotifier] Ignoring concurrent deleteModel($trimmed) '
        'while $canonicalKey is already being deleted.',
      );
      return;
    }

    try {
      final ModelItem? matchedItem = _currentState.models
          .where((ModelItem m) => _matchesModelId(m, trimmed))
          .firstOrNull;
      final String backendDeleteId = matchedItem?.id ?? trimmed;

      _bumpDownloadEpoch(trimmed);
      final StreamSubscription<DownloadProgress>? activeSub =
          _removeActiveDownloadMatching(trimmed);
      if (activeSub != null) {
        await _abortActiveBackendDownload(
          trimmed,
          activeSub,
          clearBrowserProgress: true,
          forceWorkManagerCancelOnAndroid: true,
        );
      } else {
        await _cancelDetachedWorkManagerIfPresent(
          trimmed,
          forceOnAndroid: true,
        );
      }

      if (_mountSubscription != null &&
          (_mountedModelId == null ||
              _matchesModelKey(_mountedModelId!, trimmed))) {
        await _mountSubscription?.cancel();
        _mountSubscription = null;
        _mountedModelId = null;
        _completePendingMount(false);
      }

      await _backend.deleteModel(backendDeleteId);
      if (!mounted) return;

      _registeredLocalPaths.removeWhere(
        (String p) => _matchesModelKey(p, trimmed),
      );
      if (_mountedModelId != null &&
          _matchesModelKey(_mountedModelId!, trimmed)) {
        _mountedModelId = null;
      }
      final List<ModelItem> remainingModels = <ModelItem>[
        for (final ModelItem m in _currentState.models)
          if (!_matchesModelId(m, trimmed)) m,
      ];
      final int remainingUsedBytes = remainingModels
          .where((ModelItem m) => m.isReady)
          .fold<int>(0, (int acc, ModelItem m) => acc + m.sizeBytes);
      _updateState(
        _currentState.copyWith(
          models: remainingModels,
          usedDiskBytes: remainingUsedBytes,
          clearActiveModel: _currentState.activeModelId != null &&
              _matchesModelKey(_currentState.activeModelId!, trimmed),
          clearError: true,
        ),
      );
      await refreshCatalogue();
      await refreshStorageStats();
      if (mounted && !_currentState.hasReadyModel) {
        _onModelUnavailable?.call(kZeroModelGuardPrompt);
      }
    } catch (e, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] deleteModel($trimmed) failed: $e\n$stackTrace',
      );
      if (mounted) {
        _updateState(_currentState.copyWith(errorMessage: e.toString()));
      }
      rethrow;
    } finally {
      _deletingModels.remove(canonicalKey);
    }
  }

  /// Delegates POSIX `df -Pk` parsing to the single shared helper in `host_disk_probe.dart`.
  static HostDiskSpaceSnapshot? _parseDfPkOutput(String stdout) =>
      parseDfPkOutput(stdout);

  Future<void> _refreshPosixStorageStatsImpl() async {
    final String? modelsDir = FfiBackendService.initializedModelsDir?.trim();
    final String targetPath = (modelsDir != null &&
            modelsDir.isNotEmpty &&
            Directory(modelsDir).existsSync())
        ? modelsDir
        : Directory.current.path;
    try {
      final ProcessResult dfRes = await Process.run(
        _kDfExecutable,
        <String>[_kDfPosixKibibytesFlag, _kDfEndOfOptionsFlag, targetPath],
      );
      if (!mounted) return;
      if (dfRes.exitCode == 0) {
        final ({int totalBytes, int availableBytes})? parsed =
            _parseDfPkOutput(dfRes.stdout as String);
        if (parsed != null) {
          _updateState(
            _currentState.copyWith(
              totalBudgetBytes: parsed.totalBytes,
              availableDiskBytes: parsed.availableBytes,
              clearStorageStatsError: true,
            ),
          );
          return;
        }
        _updateState(
          _currentState.copyWith(
            storageStatsError:
                '${ModelManagerNotifier.storageCapacityUnavailableError}: df $_kDfPosixKibibytesFlag output had no parsable capacity column',
          ),
        );
        return;
      }
      _updateState(
        _currentState.copyWith(
          storageStatsError:
              '${ModelManagerNotifier.storageCapacityUnavailableError}: df $_kDfPosixKibibytesFlag exited with ${dfRes.exitCode}',
        ),
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] df $_kDfPosixKibibytesFlag failed for $targetPath: $err\n$stackTrace',
      );
      if (!mounted) return;
      _updateState(
        _currentState.copyWith(
          storageStatsError:
              '${ModelManagerNotifier.storageCapacityUnavailableError}: df $_kDfPosixKibibytesFlag failed: $err',
        ),
      );
    }
  }
}
