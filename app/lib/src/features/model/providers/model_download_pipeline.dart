part of 'model_manager_provider.dart';

const String _kDownloadTurnPrefix = 'download:';
const String _kHttpsScheme = 'https';
const String _kDefaultShardFileName = 'model.safetensors';

final Expando<AndroidForegroundServiceManager> _downloadFgsByNotifier =
    Expando<AndroidForegroundServiceManager>('modelDownloadFgs');
final Expando<Set<String>> _activeFgsDownloadsByNotifier = Expando<Set<String>>(
  'activeAndroidFgsDownloads',
);

/// Public Android foreground service and detached WorkManager handoff controls for [ModelManagerNotifier].
extension ModelDownloadForegroundAndDetachedExt on ModelManagerNotifier {
  /// Overrides the [AndroidForegroundServiceManager] bound to this [ModelManagerNotifier] (e.g. in tests).
  void setAndroidForegroundServiceManager(
    AndroidForegroundServiceManager manager,
  ) {
    _downloadFgsByNotifier[this] = manager;
  }

  /// Enqueues an explicit detached resumable background shard download via [AndroidWorkManagerBridge]
  /// when passed an explicit `https://` [downloadUrl] while no in-process `_backend.downloadModel`
  /// stream is active for [modelId].
  Future<AndroidWorkManagerOutcome> enqueueDetachedBackgroundDownload({
    required String modelId,
    required String downloadUrl,
    String? destinationPath,
    bool allowMetered = false,
  }) async {
    if (!_isAndroidPlatform()) {
      return const AndroidWorkManagerRejected();
    }
    final String trimmedId = modelId.trim();
    final String trimmedUrl = downloadUrl.trim();
    final Uri? parsedUri = Uri.tryParse(trimmedUrl);
    final String resolvedDest = _resolveDetachedDestinationPath(
      trimmedId,
      explicitDestinationPath: destinationPath,
      parsedUri: parsedUri,
    );
    if (trimmedId.isEmpty ||
        resolvedDest.isEmpty ||
        parsedUri == null ||
        parsedUri.scheme.toLowerCase() != _kHttpsScheme ||
        parsedUri.host.trim().isEmpty) {
      return const AndroidWorkManagerUnavailable(
        AndroidWorkManagerFailure.invalidArguments,
        detail: 'https downloadUrl, modelId, and destinationPath are required',
      );
    }
    final bool hasActiveInProcessStream = _activeDownloads.keys.any(
      (String activeKey) =>
          _ModelDeleteAndIdentityExt._matchesModelKey(activeKey, trimmedId),
    );
    if (hasActiveInProcessStream) {
      return const AndroidWorkManagerRejected();
    }
    final AndroidWorkManagerOutcome outcome =
        await _androidWorkManagerBridge.enqueueModelDownload(
      modelId: trimmedId,
      downloadUrl: trimmedUrl,
      destinationPath: resolvedDest,
      allowMetered: allowMetered,
    );
    if (outcome is AndroidWorkManagerAccepted) {
      _enqueuedWorkManagerDownloads.add(trimmedId);
    }
    return outcome;
  }
}

/// Extension isolating download lifecycle, mount subscriptions, cancellation, and progress dispatch.
extension _ModelDownloadPipelineExt on ModelManagerNotifier {
  static bool _matchesModelKey(String a, String b) =>
      _ModelDeleteAndIdentityExt._matchesModelKey(a, b);

  static bool _matchesModelId(ModelItem item, String id) =>
      _ModelDeleteAndIdentityExt._matchesModelId(item, id);

  static const Set<String> _kSupportedLocalWeightExtensions = <String>{
    '.gguf',
    '.safetensors',
    '.strx',
  };

  static const String _kExtensionGguf = '.gguf';
  static const String _kExtensionSafetensors = '.safetensors';
  static const String _kExtensionStrx = '.strx';
  static const String _kExtensionBin = '.bin';
  static const String _kStrataSkeletonFileName = 'model-skeleton.gguf';
  static const String _kStrataNativeExpertsFileName = 'native_experts.txt';
  static const String _kStrataExpertsBinFileName = 'experts.bin';
  static const String _kStrataExpertsStrxFileName = 'experts.strx';
  static const String _kMmprojMarker = 'mmproj';
  static const String _kConfigJsonFileName = 'config.json';
  static const String _kModelSpecJsonFileName = 'model_spec.json';
  static const String _kFileUriPrefix = 'file://';
  static const String _kContentUriPrefix = 'content://';

  static bool _isNonMmprojGgufName(String lowerName) {
    return lowerName.endsWith(_kExtensionGguf) &&
        !lowerName.contains(_kMmprojMarker);
  }

  static Future<bool> _hasStrataPackSiblings(Directory dir) async {
    return await File('${dir.path}/$_kStrataNativeExpertsFileName').exists() ||
        await File('${dir.path}/$_kStrataExpertsBinFileName').exists() ||
        await File('${dir.path}/$_kStrataExpertsStrxFileName').exists();
  }

  static String _extractPathBasename(String normalizedPath) {
    final String stripped = normalizedPath.replaceAll(RegExp(r'[/\\]+$'), '');
    final List<String> parts = stripped.split(RegExp(r'[/\\]'));
    return parts.isNotEmpty && parts.last.trim().isNotEmpty
        ? parts.last.trim()
        : normalizedPath;
  }

  static Future<({int totalBytes, String? error})> _validateCheckpointDirectory(
      Directory dir, String displayPath) async {
    bool hasConfigJson = false;
    bool hasModelSpecJson = false;
    bool hasStrataSkeleton = false;
    bool hasStrataNativeExperts = false;
    int safetensorsCount = 0;
    int safetensorsBytes = 0;
    int ggufCount = 0;
    int ggufBytes = 0;
    int strxCount = 0;
    int strxBytes = 0;
    int binCount = 0;
    int binBytes = 0;
    int strataExpertsBinBytes = 0;

    await for (final FileSystemEntity child in dir.list(followLinks: false)) {
      if (child is! File) continue;
      final String childName = _extractPathBasename(child.path).toLowerCase();
      if (childName == _kConfigJsonFileName) {
        hasConfigJson = true;
      } else if (childName == _kModelSpecJsonFileName) {
        hasModelSpecJson = true;
      } else if (childName == _kStrataNativeExpertsFileName) {
        hasStrataNativeExperts = true;
      } else if (childName.endsWith(_kExtensionSafetensors)) {
        safetensorsCount += 1;
        safetensorsBytes += await child.length();
      } else if (_isNonMmprojGgufName(childName)) {
        if (childName == _kStrataSkeletonFileName) {
          hasStrataSkeleton = true;
        }
        ggufCount += 1;
        ggufBytes += await child.length();
      } else if (childName.endsWith(_kExtensionStrx) ||
          childName == _kStrataExpertsStrxFileName) {
        strxCount += 1;
        strxBytes += await child.length();
      } else if (childName.endsWith(_kExtensionBin)) {
        final int fileLen = await child.length();
        binCount += 1;
        binBytes += fileLen;
        if (childName == _kStrataExpertsBinFileName) {
          strataExpertsBinBytes += fileLen;
        }
      }
    }

    final bool isStrataPack = (hasStrataSkeleton && hasStrataNativeExperts) ||
        strxCount > 0 ||
        (hasStrataSkeleton && strataExpertsBinBytes > 0);
    if (isStrataPack) {
      return (
        totalBytes: safetensorsBytes + ggufBytes + binBytes + strxBytes,
        error: null,
      );
    }
    if (hasConfigJson && safetensorsCount > 0) {
      return (
        totalBytes:
            safetensorsBytes + ggufBytes + strxBytes + strataExpertsBinBytes,
        error: null,
      );
    }
    if (ggufCount > 0) {
      return (
        totalBytes: ggufBytes + strxBytes + strataExpertsBinBytes,
        error: null,
      );
    }
    if (hasModelSpecJson) {
      return (
        totalBytes:
            safetensorsBytes + ggufBytes + strxBytes + strataExpertsBinBytes,
        error: null,
      );
    }
    if (binCount > 0) {
      return (
        totalBytes: 0,
        error:
            'Unsupported PyTorch .bin weights in "$displayPath": convert to .safetensors (with config.json), .gguf, or a Streamed Pack.',
      );
    }
    return (
      totalBytes: 0,
      error:
          'Local directory "$displayPath" is missing checkpoint files (expected config.json + .safetensors, model_spec.json, .gguf, or Streamed Pack).',
    );
  }

  Future<bool> _registerLocalDiskModelImpl(String localPath) async {
    final String trimmed = localPath.trim();
    if (trimmed.isEmpty) {
      _updateState(
        _currentState.copyWith(
          errorMessage: 'Select a local model folder or checkpoint file.',
        ),
      );
      return false;
    }
    if (kIsWeb || _backend is WebGpuWorkerBackendService) {
      _updateState(
        _currentState.copyWith(
          errorMessage:
              'Local filesystem model paths are not supported in the browser.',
        ),
      );
      return false;
    }

    final String lowerInput = trimmed.toLowerCase();
    if (lowerInput.startsWith(_kContentUriPrefix)) {
      _updateState(
        _currentState.copyWith(
          errorMessage:
              'Android content URI "$trimmed" cannot be mounted directly; choose a checkpoint file to import a readable path.',
        ),
      );
      return false;
    }

    String candidatePath = trimmed;
    if (lowerInput.startsWith(_kFileUriPrefix)) {
      final Uri? parsedFileUri = Uri.tryParse(trimmed);
      if (parsedFileUri == null || parsedFileUri.scheme != 'file') {
        _updateState(
          _currentState.copyWith(
            errorMessage: 'Invalid local file URI: "$trimmed".',
          ),
        );
        return false;
      }
      try {
        candidatePath = parsedFileUri.toFilePath();
      } on UnsupportedError catch (err, st) {
        debugPrint(
          '[ModelManagerNotifier] file URI conversion failed for $trimmed: $err\n$st',
        );
        _updateState(
          _currentState.copyWith(
            errorMessage: 'Invalid local file URI "$trimmed": $err',
          ),
        );
        return false;
      }
    }

    final FileSystemEntityType entityType =
        await FileSystemEntity.type(candidatePath);
    int resolvedSizeBytes = 0;
    String normalizedPath = candidatePath;
    if (entityType == FileSystemEntityType.file) {
      final File file = File(candidatePath);
      final String baseName = _extractPathBasename(file.path).toLowerCase();
      if (_isNonMmprojGgufName(baseName)) {
        final Directory parentDir = file.parent;
        if (baseName == _kStrataSkeletonFileName &&
            await _hasStrataPackSiblings(parentDir)) {
          final ({int totalBytes, String? error}) dirCheck =
              await _validateCheckpointDirectory(parentDir, parentDir.path);
          if (dirCheck.error != null) {
            _updateState(_currentState.copyWith(errorMessage: dirCheck.error));
            return false;
          }
          normalizedPath = parentDir.path;
          resolvedSizeBytes = dirCheck.totalBytes;
        } else {
          normalizedPath = file.path;
          resolvedSizeBytes = await file.length();
        }
      } else if (baseName.endsWith(_kExtensionStrx) ||
          (baseName == _kStrataExpertsBinFileName &&
              await File('${file.parent.path}/$_kStrataSkeletonFileName')
                  .exists())) {
        final Directory parentDir = file.parent;
        final ({int totalBytes, String? error}) dirCheck =
            await _validateCheckpointDirectory(parentDir, parentDir.path);
        if (dirCheck.error != null) {
          _updateState(_currentState.copyWith(errorMessage: dirCheck.error));
          return false;
        }
        normalizedPath = parentDir.path;
        resolvedSizeBytes = dirCheck.totalBytes;
      } else if (baseName.endsWith(_kExtensionSafetensors)) {
        final Directory parentDir = file.parent;
        final bool hasConfig =
            await File('${parentDir.path}/$_kConfigJsonFileName').exists() ||
                await File('${parentDir.path}/$_kModelSpecJsonFileName')
                    .exists();
        if (!hasConfig) {
          _updateState(
            _currentState.copyWith(
              errorMessage:
                  'SafeTensors file "$candidatePath" requires config.json in its parent folder "${parentDir.path}".',
            ),
          );
          return false;
        }
        final ({int totalBytes, String? error}) dirCheck =
            await _validateCheckpointDirectory(parentDir, parentDir.path);
        if (dirCheck.error != null) {
          _updateState(_currentState.copyWith(errorMessage: dirCheck.error));
          return false;
        }
        normalizedPath = parentDir.path;
        resolvedSizeBytes = dirCheck.totalBytes;
      } else {
        final String supported = _kSupportedLocalWeightExtensions.join(' or ');
        _updateState(
          _currentState.copyWith(
            errorMessage:
                'Unsupported model file "$candidatePath": expected $supported (with config.json), not .bin or auxiliary files.',
          ),
        );
        return false;
      }
    } else if (entityType == FileSystemEntityType.directory) {
      final Directory dir = Directory(candidatePath);
      final ({int totalBytes, String? error}) dirCheck =
          await _validateCheckpointDirectory(dir, candidatePath);
      if (dirCheck.error != null) {
        _updateState(_currentState.copyWith(errorMessage: dirCheck.error));
        return false;
      }
      normalizedPath = dir.path;
      resolvedSizeBytes = dirCheck.totalBytes;
    } else {
      _updateState(
        _currentState.copyWith(
          errorMessage: 'Local model path not found: "$candidatePath".',
        ),
      );
      return false;
    }

    if (!mounted) return false;
    if (isRealRustLibBridgeReady) {
      try {
        await frb_model.selectModel(modelId: normalizedPath);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ModelManagerNotifier] registerLocalDiskModel selectModel($normalizedPath) failed: $err\n$stackTrace',
        );
        if (mounted) {
          _updateState(_currentState.copyWith(errorMessage: err.toString()));
        }
        return false;
      }
    }
    if (!mounted) return false;
    final String displayName = _extractPathBasename(normalizedPath);
    final ModelItem localItem = ModelItem(
      id: normalizedPath,
      name: displayName,
      description: '$displayName · Local checkpoint ($normalizedPath)',
      sizeBytes: resolvedSizeBytes,
      status: ModelStatus.ready,
      installState: ModelInstallState.ready,
      localPath: normalizedPath,
      capabilities: const ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    );
    final List<ModelItem> updatedModels = <ModelItem>[
      for (final ModelItem existing in _currentState.models)
        if (existing.id != normalizedPath) existing,
      localItem,
    ];
    final int usedBytes = updatedModels
        .where((ModelItem m) => m.isReady)
        .fold<int>(0, (int acc, ModelItem m) => acc + m.sizeBytes);
    _registeredLocalPaths.add(
      _ModelDeleteAndIdentityExt._canonicalModelKey(normalizedPath),
    );
    _mountedModelId = normalizedPath;
    _updateState(
      _currentState.copyWith(
        models: updatedModels,
        activeModelId: normalizedPath,
        usedDiskBytes: usedBytes,
        modelFitnessById: _computeFitnessMap(
          updatedModels,
          _currentState.evaluatedRamBudgetBytes,
        ),
        clearError: true,
      ),
    );
    checkCapabilities();
    return true;
  }

  void _selectActiveModelImpl(String modelId) {
    final String trimmed = modelId.trim();
    final ModelItem? selected = _currentState.models
        .where((ModelItem m) => _matchesModelId(m, trimmed))
        .firstOrNull;
    if (selected == null || !selected.isReady) {
      _updateState(
        _currentState.copyWith(
          errorMessage:
              'Model "$trimmed" must be downloaded before it can be selected.',
        ),
      );
      _completePendingMount(false);
      return;
    }
    final String resolvedId = selected.id;
    _updateState(
      _currentState.copyWith(
        activeModelId: resolvedId,
        clearError: true,
      ),
    );
    if (_mountedModelId == resolvedId ||
        (_mountedModelId != null &&
            _matchesModelKey(_mountedModelId!, resolvedId))) {
      _mountedModelId = resolvedId;
      _completePendingMount(true);
      return;
    }
    _mountedModelId = resolvedId;
    final backend = _backend;
    if (backend is WebGpuWorkerBackendService) {
      backend.selectVerifiedModel(
        resolvedId,
        sizeBytes: selected.sizeBytes,
      );
      checkCapabilities();
      _completePendingMount(true);
      return;
    }
    _mountSubscription?.cancel();
    _mountSubscription = _backend.downloadModel(resolvedId).listen(
      (DownloadProgress progress) {
        if (progress is DownloadProgress_Ready) {
          checkCapabilities();
          _completePendingMount(true);
        } else if (progress case DownloadProgress_Failed(:final String error)) {
          _onMountFailed(resolvedId, error);
        }
      },
      onError: (Object err, StackTrace stackTrace) {
        debugPrint(
          '[ModelManagerNotifier] selectActiveModel($resolvedId) stream error: $err\n$stackTrace',
        );
        _onMountFailed(resolvedId, err.toString());
      },
      // A mount stream that ends without `Ready` never mounted the model;
      // resolve any waiting `ensureModelMounted` instead of letting it hang
      // until its timeout. No-op when `Ready`/`Failed` already completed it.
      onDone: () => _completePendingMount(false),
    );
  }

  void _onMountFailed(String modelId, String error) {
    _completePendingMount(false);
    final String trimmed = modelId.trim();
    if (_mountedModelId != null &&
        _matchesModelKey(_mountedModelId!, trimmed)) {
      _mountedModelId = null;
    }
    if (!mounted) return;
    _updateState(
      _currentState.copyWith(
        errorMessage: error,
        clearActiveModel: _currentState.activeModelId != null &&
            _matchesModelKey(_currentState.activeModelId!, trimmed),
      ),
    );
  }

  String _registerLocalCheckpointPathImpl(String rawPath) {
    final String trimmed = rawPath.trim();
    if (trimmed.isEmpty ||
        trimmed.startsWith('http://') ||
        trimmed.startsWith('https://')) {
      throw ArgumentError.value(
        rawPath,
        'checkpointPath',
        'Local checkpoint path must be a non-empty filesystem path.',
      );
    }
    final List<String> segments = trimmed
        .replaceAll(r'\', '/')
        .split('/')
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    final String displayName = segments.isNotEmpty ? segments.last : trimmed;
    bool matchedExisting = false;
    final List<ModelItem> updated = <ModelItem>[
      for (final ModelItem m in _currentState.models)
        if (_matchesModelId(m, trimmed) || m.id == trimmed)
          () {
            matchedExisting = true;
            return m.copyWith(
              status: ModelStatus.ready,
              installState: ModelInstallState.ready,
              clearProgress: true,
            );
          }()
        else
          m,
    ];
    if (!matchedExisting) {
      updated.add(
        ModelItem(
          id: trimmed,
          name: displayName,
          description: '$displayName · Local checkpoint ($trimmed)',
          sizeBytes: 0,
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: const ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        ),
      );
    }
    _registeredLocalPaths.add(
      _ModelDeleteAndIdentityExt._canonicalModelKey(trimmed),
    );
    _mountedModelId = trimmed;
    _updateState(
      _currentState.copyWith(
        models: updated,
        activeModelId: trimmed,
        modelFitnessById:
            _computeFitnessMap(updated, _currentState.evaluatedRamBudgetBytes),
        clearError: true,
      ),
    );
    return trimmed;
  }

  void _downloadModelImpl(String modelId, {bool allowMetered = false}) {
    final String trimmedId = modelId.trim();
    if (trimmedId.isEmpty) return;
    final bool alreadyDownloading = _activeDownloads.keys.any(
      (String activeKey) => _matchesModelKey(activeKey, trimmedId),
    );
    if (alreadyDownloading) {
      return;
    }
    if (_backend is WebGpuWorkerBackendService) {
      final ModelItem? existingReady = _currentState.models
          .where((ModelItem m) => _matchesModelId(m, trimmedId) && m.isReady)
          .firstOrNull;
      if (existingReady != null) {
        _selectActiveModelImpl(existingReady.id);
        return;
      }
    }
    final bool isLocalWeightsDownload = !trimmedId.startsWith('cloud:') &&
        !trimmedId.startsWith('os/') &&
        !trimmedId.startsWith('os:') &&
        !trimmedId.startsWith('remote:');
    final bool shouldCheckMetered = isLocalWeightsDownload &&
        !allowMetered &&
        !kIsWeb &&
        _backend is! WebGpuWorkerBackendService &&
        (!PlatformUtils.isTestEnvironment ||
            ModelManagerNotifier.debugEnableHostMeteredCheckInTests);
    if (shouldCheckMetered) {
      unawaited(_checkMeteredAndStartDownload(trimmedId));
      return;
    }
    _startDownloadStreamUnchecked(trimmedId, allowMetered: allowMetered);
  }

  AndroidForegroundServiceManager _resolveAndroidDownloadForegroundService() {
    return _downloadFgsByNotifier[this] ??= AndroidForegroundServiceManager(
      channel: ModelManagerNotifier._serviceChannel,
    );
  }

  Set<String> _activeAndroidFgsDownloads() {
    return _activeFgsDownloadsByNotifier[this] ??= <String>{};
  }

  String _resolveDetachedDestinationPath(
    String trimmedId, {
    String? explicitDestinationPath,
    Uri? parsedUri,
  }) {
    if (explicitDestinationPath != null &&
        explicitDestinationPath.trim().isNotEmpty) {
      return explicitDestinationPath.trim();
    }
    final customSpec = _backgroundDownloadSpecResolver?.call(trimmedId);
    if (customSpec != null && customSpec.destinationPath.trim().isNotEmpty) {
      return customSpec.destinationPath.trim();
    }
    final ModelItem? matched = _currentState.models
        .where((ModelItem m) => _matchesModelId(m, trimmedId))
        .firstOrNull;
    final String rawRepo = (matched?.hubRepo?.trim().isNotEmpty ?? false)
        ? matched!.hubRepo!.trim()
        : (KnownHubAliases.tryResolve(trimmedId)?.repo ??
            (trimmedId.contains('/') || trimmedId.contains('__')
                ? trimmedId.replaceAll('__', '/')
                : ''));
    if (rawRepo.isEmpty) {
      return '';
    }
    final String safeFolder = rawRepo.replaceAll('/', '__');
    final String baseStore = FfiBackendService.initializedModelsDir?.trim() ??
        (!kIsWeb
            ? '${resolvePersistentStoreDir(StoreDirEnvironment(platform: TargetPlatformType.android, env: Platform.environment, systemTempPath: Directory.systemTemp.path))}/models'
            : '');
    if (baseStore.isEmpty) {
      return '';
    }
    final String fileName = (parsedUri != null &&
            parsedUri.pathSegments.isNotEmpty &&
            parsedUri.pathSegments.last.trim().isNotEmpty)
        ? parsedUri.pathSegments.last.trim()
        : _kDefaultShardFileName;
    return '$baseStore/$safeFolder/$fileName';
  }

  Future<void> _cancelDetachedWorkManagerIfPresent(
    String trimmedId, {
    bool forceOnAndroid = false,
  }) async {
    final List<String> matchedKeys = _enqueuedWorkManagerDownloads
        .where((String k) => k == trimmedId || _matchesModelKey(k, trimmedId))
        .toList(growable: false);
    final List<String> cancelTargets = matchedKeys.isNotEmpty
        ? matchedKeys
        : (forceOnAndroid && _isAndroidPlatform() && trimmedId.isNotEmpty
            ? <String>[trimmedId]
            : const <String>[]);
    if (cancelTargets.isEmpty) {
      return;
    }
    for (final String key in cancelTargets) {
      _enqueuedWorkManagerDownloads.remove(key);
      final AndroidWorkManagerOutcome outcome =
          await _androidWorkManagerBridge.cancelModelDownload(key);
      if (outcome
          case AndroidWorkManagerUnavailable(:final failure, :final detail)) {
        debugPrint(
          '[ModelManagerNotifier] AndroidWorkManagerBridge cancel($key) unavailable (${failure.name}): $detail',
        );
      }
    }
  }

  Future<void> _startAndroidDownloadForegroundService(String trimmedId) async {
    await _cancelDetachedWorkManagerIfPresent(trimmedId);
    if (!_isAndroidPlatform()) return;
    _activeAndroidFgsDownloads().add(trimmedId);
    final String downloadOwnerKey = '$_kDownloadTurnPrefix$trimmedId';
    await _resolveAndroidDownloadForegroundService().startTurnServiceForOwner(
      downloadOwnerKey,
      ownerKey: downloadOwnerKey,
    );
  }

  Future<void> _finishAndroidDownloadLifecycle(
    String trimmedId, {
    bool forceWorkManagerCancelOnAndroid = false,
  }) async {
    final Set<String> activeFgs = _activeAndroidFgsDownloads();
    final List<String> toRemove = activeFgs
        .where((String k) => k == trimmedId || _matchesModelKey(k, trimmedId))
        .toList(growable: false);
    final bool removedAnyFgs = toRemove.isNotEmpty;
    for (final String key in toRemove) {
      activeFgs.remove(key);
    }
    if (_isAndroidPlatform()) {
      final AndroidForegroundServiceManager fgs =
          _resolveAndroidDownloadForegroundService();
      if (removedAnyFgs) {
        for (final String key in toRemove) {
          await fgs.stopTurnServiceForOwner('$_kDownloadTurnPrefix$key');
        }
      } else if (activeFgs.isEmpty && fgs.isActive) {
        await fgs.stopTurnServiceForOwner('$_kDownloadTurnPrefix$trimmedId');
      }
    }
    await _cancelDetachedWorkManagerIfPresent(
      trimmedId,
      forceOnAndroid: forceWorkManagerCancelOnAndroid,
    );
  }

  Future<void> _checkMeteredAndStartDownload(String trimmedId) async {
    try {
      final HostBridgeResult<HostDeviceStatus> statusResult =
          await const FlutterHostDeviceBridge().getDeviceStatus();
      if (!mounted) return;
      if (statusResult case HostBridgeValue<HostDeviceStatus>(:final value)) {
        if (value.isMeteredConnection) {
          _updateState(
            _currentState.copyWith(
              pendingMeteredDownloadModelId: trimmedId,
              errorMessage:
                  'Download over mobile data? "$trimmedId" uses cellular bandwidth. Confirm to download over mobile data.',
            ),
          );
          return;
        }
      }
    } on Object catch (err, st) {
      debugPrint(
        '[ModelManagerNotifier] Metered connection check skipped for $trimmedId: $err\n$st',
      );
    }
    if (!mounted) return;
    _startDownloadStreamUnchecked(trimmedId, allowMetered: false);
  }

  void _startDownloadStreamUnchecked(
    String trimmedId, {
    bool allowMetered = false,
  }) {
    if (trimmedId.isEmpty) return;
    final bool alreadyDownloading = _activeDownloads.keys.any(
      (String activeKey) => _matchesModelKey(activeKey, trimmedId),
    );
    if (alreadyDownloading) {
      return;
    }
    if (allowMetered) {
      debugPrint(
        '[ModelManagerNotifier] Starting metered-approved download for $trimmedId',
      );
    }
    unawaited(_startAndroidDownloadForegroundService(trimmedId));

    if (!_currentState.models.any((m) => _matchesModelId(m, trimmedId))) {
      final bool isRepo = trimmedId.contains('/') || trimmedId.contains('__');
      final String? normalizedRepo =
          isRepo ? trimmedId.replaceAll('__', '/') : null;
      _updateState(
        _currentState.copyWith(
          models: <ModelItem>[
            ..._currentState.models,
            ModelItem(
              id: trimmedId,
              name: trimmedId,
              description: isRepo
                  ? '$trimmedId · Hugging Face checkpoint'
                  : '$trimmedId · Local checkpoint',
              sizeBytes: 0,
              status: ModelStatus.downloading,
              installState: ModelInstallState.downloading,
              hubRepo: normalizedRepo,
              capabilities: const ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsThinking: true,
                supportsTools: true,
              ),
            ),
          ],
          clearError: true,
        ),
      );
    } else {
      _updateState(_currentState.copyWith(clearError: true));
      _updateModelStatus(trimmedId, ModelStatus.downloading);
    }

    final int startEpoch = _bumpDownloadEpoch(trimmedId);
    _activeDownloads[trimmedId] = _backend.downloadModel(trimmedId).listen(
      (progress) {
        if (!mounted || _currentDownloadEpoch(trimmedId) != startEpoch) return;
        progress.when(
          downloading: (done, total, speed, eta) => _updateModelProgress(
            trimmedId,
            progress,
            ModelStatus.downloading,
            totalBytes: total > BigInt.zero ? total.toInt() : null,
          ),
          verifying: (done, total) => _updateModelProgress(
            trimmedId,
            progress,
            ModelStatus.downloading,
            totalBytes: total > BigInt.zero ? total.toInt() : null,
          ),
          repacking: (done, total) =>
              _updateModelProgress(trimmedId, progress, ModelStatus.repacking),
          ready: (path, size) {
            _activeDownloads.remove(trimmedId);
            unawaited(_finishAndroidDownloadLifecycle(trimmedId));
            _updateModelReady(trimmedId, size.toInt());
            unawaited(refreshCatalogue());
          },
          failed: (error) {
            _updateModelProgress(trimmedId, progress, ModelStatus.failed);
            _updateState(_currentState.copyWith(errorMessage: error));
            _activeDownloads.remove(trimmedId);
            unawaited(_finishAndroidDownloadLifecycle(trimmedId));
            unawaited(refreshCatalogue());
            if (!_currentState.hasReadyModel && _activeDownloads.isEmpty) {
              _onModelUnavailable?.call(_kDownloadStoppedQueueReason);
            }
          },
        );
      },
      onError: (Object err, StackTrace stackTrace) {
        if (!mounted || _currentDownloadEpoch(trimmedId) != startEpoch) return;
        debugPrint(
          '[ModelManagerNotifier] downloadModel($trimmedId) stream error: $err\n$stackTrace',
        );
        final String errMsg = err.toString();
        _updateModelProgress(
          trimmedId,
          DownloadProgress.failed(error: errMsg),
          ModelStatus.failed,
        );
        _updateState(_currentState.copyWith(errorMessage: errMsg));
        _activeDownloads.remove(trimmedId);
        unawaited(_finishAndroidDownloadLifecycle(trimmedId));
        unawaited(refreshCatalogue());
        if (!_currentState.hasReadyModel && _activeDownloads.isEmpty) {
          _onModelUnavailable?.call(_kDownloadStoppedQueueReason);
        }
      },
      onDone: () {
        if (!mounted || _currentDownloadEpoch(trimmedId) != startEpoch) return;
        _activeDownloads.remove(trimmedId);
        unawaited(_finishAndroidDownloadLifecycle(trimmedId));
      },
    );
  }

  StreamSubscription<DownloadProgress>? _removeActiveDownloadMatching(
    String id,
  ) {
    final StreamSubscription<DownloadProgress>? direct =
        _activeDownloads.remove(id);
    if (direct != null) return direct;
    final String? matchedKey = _activeDownloads.keys
        .where((String k) => _matchesModelKey(k, id))
        .firstOrNull;
    return matchedKey != null ? _activeDownloads.remove(matchedKey) : null;
  }

  String _canonicalEpochKey(String id) {
    final String normalized = _ModelDeleteAndIdentityExt._canonicalModelKey(id);
    if (!mounted) return normalized;
    final String? resolvedRepo = KnownHubAliases.tryResolve(id.trim())?.repo;
    if (resolvedRepo != null) {
      return _ModelDeleteAndIdentityExt._canonicalModelKey(resolvedRepo);
    }
    for (final ModelItem m in _currentState.models) {
      if (_matchesModelId(m, id)) {
        final String? repo = m.hubRepo;
        return (repo != null && repo.trim().isNotEmpty)
            ? _ModelDeleteAndIdentityExt._canonicalModelKey(repo)
            : _ModelDeleteAndIdentityExt._canonicalModelKey(m.id);
      }
    }
    return normalized;
  }

  int _bumpDownloadEpoch(String id) =>
      _downloadEpochs[_canonicalEpochKey(id)] = ++_downloadActionSerial;

  int _currentDownloadEpoch(String id) =>
      _downloadEpochs[_canonicalEpochKey(id)] ?? 0;

  Future<void> _abortActiveBackendDownload(
    String trimmedId,
    StreamSubscription<DownloadProgress>? sub, {
    required bool clearBrowserProgress,
    bool forceWorkManagerCancelOnAndroid = false,
    Future<void> Function()? afterCancel,
  }) async {
    final BackendService backend = _backend;
    // Dispatch backend.cancelDownload BEFORE sub.cancel() so StreamController.onCancel
    // does not evict _activeDownloadRequestIds before WorkerRequest::Abort is sent.
    Future<bool>? cancelFuture;
    try {
      cancelFuture = backend.cancelDownload(trimmedId);
      if (clearBrowserProgress && backend is WebGpuWorkerBackendService) {
        backend.downloadNotifier.clearStoppedProgress(trimmedId);
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] cancelDownload($trimmedId) dispatch: $err\n$stackTrace',
      );
    }
    final Future<void>? subCancelFuture = sub?.cancel();
    try {
      await _finishAndroidDownloadLifecycle(
        trimmedId,
        forceWorkManagerCancelOnAndroid: forceWorkManagerCancelOnAndroid,
      );
      if (cancelFuture != null) await cancelFuture;
      if (afterCancel != null) await afterCancel();
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] cancelDownload($trimmedId) teardown: $err\n$stackTrace',
      );
    }
    if (subCancelFuture != null) await subCancelFuture;
  }

  Future<void> _pauseDownloadImpl(String modelId) async {
    final trimmedId = modelId.trim();
    if (trimmedId.isEmpty) return;
    _bumpDownloadEpoch(trimmedId);
    final sub = _removeActiveDownloadMatching(trimmedId);
    if (mounted) {
      _updateState(
        _currentState.copyWith(
          models: <ModelItem>[
            for (final ModelItem m in _currentState.models)
              if (_matchesModelId(m, trimmedId))
                m.copyWith(
                  status: ModelStatus.downloading,
                  installState: ModelInstallState.notInstalled,
                  clearProgress: false,
                )
              else
                m,
          ],
        ),
      );
    }
    await _abortActiveBackendDownload(
      trimmedId,
      sub,
      clearBrowserProgress: false,
    );
  }

  static bool _shouldRetainModelAfterCancel(ModelItem item) {
    if (KnownHubAliases.tryResolve(item.id) != null) {
      return true;
    }
    final String? repo = item.hubRepo;
    if (repo != null &&
        repo.trim().isNotEmpty &&
        KnownHubAliases.tryResolve(repo) != null) {
      return true;
    }
    final String? path = item.localPath;
    if (path != null && path.trim().isNotEmpty) {
      return true;
    }
    return item.isPinnedOfficial ||
        item.isOsSystemModel ||
        item.isCloudApiModel;
  }

  Future<void> _cancelDownloadImpl(String modelId) async {
    final trimmedId = modelId.trim();
    if (trimmedId.isEmpty) return;
    final int cancelEpoch = _bumpDownloadEpoch(trimmedId);
    final sub = _removeActiveDownloadMatching(trimmedId);
    final BackendService backend = _backend;
    if (mounted) {
      final List<ModelItem> nextModels = <ModelItem>[];
      for (final ModelItem m in _currentState.models) {
        if (_matchesModelId(m, trimmedId)) {
          if (_shouldRetainModelAfterCancel(m) || _isRegisteredLocalModel(m)) {
            final KnownHubAlias? alias = KnownHubAliases.tryResolve(m.id) ??
                (m.hubRepo != null
                    ? KnownHubAliases.tryResolve(m.hubRepo!)
                    : null);
            nextModels.add(
              m.copyWith(
                status: ModelStatus.failed,
                installState: ModelInstallState.notInstalled,
                sizeBytes:
                    alias?.weightBytes ?? (m.isDownloadable ? m.sizeBytes : 0),
                clearProgress: true,
              ),
            );
          }
        } else {
          nextModels.add(m);
        }
      }
      _updateState(_currentState.copyWith(models: nextModels));
    }
    await _abortActiveBackendDownload(
      trimmedId,
      sub,
      clearBrowserProgress: true,
      forceWorkManagerCancelOnAndroid: sub == null,
      afterCancel: () async {
        if (mounted &&
            _currentDownloadEpoch(trimmedId) == cancelEpoch &&
            backend is WebGpuWorkerBackendService) {
          await backend.deleteModel(trimmedId);
        }
      },
    );
    if (mounted && _currentDownloadEpoch(trimmedId) == cancelEpoch) {
      unawaited(refreshCatalogue());
    }
    if (mounted && !_currentState.hasReadyModel && _activeDownloads.isEmpty) {
      _onModelUnavailable?.call(_kDownloadStoppedQueueReason);
    }
  }

  void _updateModelStatus(String id, ModelStatus status) {
    final bool clearProg = status == ModelStatus.ready;
    final ModelInstallState nextInstallState = status == ModelStatus.ready
        ? ModelInstallState.ready
        : (status == ModelStatus.downloading
            ? ModelInstallState.downloading
            : (status == ModelStatus.repacking
                ? ModelInstallState.repacking
                : ModelInstallState.notInstalled));
    _updateState(
      _currentState.copyWith(
        models: <ModelItem>[
          for (final ModelItem m in _currentState.models)
            _matchesModelId(m, id)
                ? m.copyWith(
                    status: status,
                    installState: nextInstallState,
                    clearProgress: clearProg,
                  )
                : m,
        ],
      ),
    );
  }

  void _updateModelReady(String id, int sizeBytes) {
    String resolvedItemId = id;
    bool matchedAny = false;
    final List<ModelItem> updated = <ModelItem>[
      for (final ModelItem m in _currentState.models)
        if (_matchesModelId(m, id))
          () {
            matchedAny = true;
            resolvedItemId = m.id;
            return m.copyWith(
              status: ModelStatus.ready,
              installState: ModelInstallState.ready,
              sizeBytes: sizeBytes > 0 ? sizeBytes : m.sizeBytes,
              clearProgress: true,
            );
          }()
        else
          m,
    ];
    if (!matchedAny) {
      final ModelItem synthesized =
          _ModelDeleteAndIdentityExt._synthesizeReadyModelItem(
        id,
        sizeBytes: sizeBytes,
      );
      resolvedItemId = synthesized.id;
      updated.add(synthesized);
    }
    final int usedBytes = updated
        .where((ModelItem m) => m.isReady)
        .fold<int>(0, (int acc, ModelItem m) => acc + m.sizeBytes);
    final String? currentActiveId = _currentState.activeModelId;
    final bool hasActiveReadyModel = _mountedModelId != null &&
        currentActiveId != null &&
        currentActiveId.isNotEmpty &&
        updated.any((ModelItem m) => m.id == currentActiveId && m.isReady);
    final String nextActiveId =
        hasActiveReadyModel ? currentActiveId : resolvedItemId;
    _mountedModelId = nextActiveId;
    _updateState(
      _currentState.copyWith(
        models: updated,
        activeModelId: nextActiveId,
        usedDiskBytes: usedBytes,
        modelFitnessById:
            _computeFitnessMap(updated, _currentState.evaluatedRamBudgetBytes),
        clearError: true,
      ),
    );
  }

  void _updateModelProgress(
    String id,
    DownloadProgress progress,
    ModelStatus status, {
    int? totalBytes,
  }) {
    _updateState(
      _currentState.copyWith(
        models: <ModelItem>[
          for (final ModelItem m in _currentState.models)
            if (_matchesModelId(m, id))
              () {
                final DownloadProgress effectiveProgress;
                if (progress
                    case DownloadProgress_Downloading(
                      :final BigInt doneBytes,
                      :final BigInt totalBytes,
                      :final double bytesPerS,
                    )) {
                  final DownloadProgress? prev = m.progress;
                  final bool isZeroPlaceholder =
                      doneBytes == BigInt.zero && totalBytes == BigInt.zero;
                  final bool isResumingMetadataRewalk = bytesPerS <= 0 &&
                      prev is DownloadProgress_Downloading &&
                      prev.doneBytes > doneBytes &&
                      (totalBytes == BigInt.zero ||
                          prev.totalBytes == BigInt.zero ||
                          totalBytes == prev.totalBytes);
                  if (isZeroPlaceholder &&
                      prev is DownloadProgress_Downloading &&
                      prev.doneBytes > BigInt.zero) {
                    effectiveProgress = prev;
                  } else if (isResumingMetadataRewalk) {
                    effectiveProgress = DownloadProgress.downloading(
                      doneBytes: prev.doneBytes,
                      totalBytes: totalBytes > prev.totalBytes
                          ? totalBytes
                          : prev.totalBytes,
                      bytesPerS: 0,
                    );
                  } else {
                    effectiveProgress = progress;
                  }
                } else {
                  effectiveProgress = progress;
                }
                return m.copyWith(
                  progress: effectiveProgress,
                  status: status,
                  installState: status == ModelStatus.downloading
                      ? ModelInstallState.downloading
                      : (status == ModelStatus.repacking
                          ? ModelInstallState.repacking
                          : ModelInstallState.failed),
                  sizeBytes: (totalBytes != null && totalBytes > 0)
                      ? totalBytes
                      : m.sizeBytes,
                );
              }()
            else
              m,
        ],
      ),
    );
  }
}
