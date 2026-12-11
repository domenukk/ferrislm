part of 'model_manager_provider.dart';

const String _storageStatsMethod = 'getStorageStats';

/// Extension isolating device storage quota probing and runtime hardware capability discovery.
extension _ModelStorageAndCapabilitiesExt on ModelManagerNotifier {
  Future<void> _refreshOpfsStorageStats() async {
    try {
      final probeFn =
          ModelManagerNotifier.testOpfsQuotaProbe ?? probeOpfsStorageQuota;
      final probe = await probeFn();
      if (!mounted) return;
      if (probe != null && probe.quotaBytes > 0) {
        final int freeBytes = probe.quotaBytes > probe.usageBytes
            ? probe.quotaBytes - probe.usageBytes
            : 0;
        _updateState(
          _currentState.copyWith(
            totalBudgetBytes: probe.quotaBytes,
            usedDiskBytes: probe.usageBytes,
            availableDiskBytes: freeBytes,
            clearStorageStatsError: true,
          ),
        );
        return;
      }
      _updateState(
        _currentState.copyWith(
          storageStatsError: 'Browser storage quota unavailable',
        ),
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] Browser storage quota probe failed: $err\n$stackTrace',
      );
      if (!mounted) return;
      _updateState(
        _currentState.copyWith(
          storageStatsError: 'Browser storage quota probe failed: $err',
        ),
      );
    }
  }

  /// Queries real device filesystem capacity for the disk budget gauge.
  Future<void> _refreshStorageStatsImpl() async {
    if (kIsWeb || ModelManagerNotifier.testOpfsQuotaProbe != null) {
      await _refreshOpfsStorageStats();
      return;
    }

    if (PlatformUtils.isTestEnvironment) {
      if (_currentState.totalBudgetBytes == 0) {
        const int testBudgetBytes = 64 * 1024 * 1024 * 1024;
        _updateState(
          _currentState.copyWith(
            totalBudgetBytes: testBudgetBytes,
            availableDiskBytes: testBudgetBytes,
            clearStorageStatsError: true,
          ),
        );
      }
      return;
    }
    final List<String> failures = <String>[];
    if (Platform.isAndroid || Platform.isIOS) {
      try {
        final Map<Object?, Object?>? raw = await ModelManagerNotifier
            ._serviceChannel
            .invokeMethod<Map<Object?, Object?>>(_storageStatsMethod);
        if (!mounted) return;
        final int? totalBytes = (raw?['totalBytes'] as num?)?.toInt();
        final int? availableBytes = (raw?['availableBytes'] as num?)?.toInt();
        if (totalBytes != null && totalBytes > 0) {
          _updateState(
            _currentState.copyWith(
              totalBudgetBytes: totalBytes,
              availableDiskBytes: availableBytes,
              clearStorageStatsError: true,
            ),
          );
          return;
        }
        failures.add('$_storageStatsMethod returned no capacity');
      } catch (err, stackTrace) {
        debugPrint(
          '[ModelManagerNotifier] $_storageStatsMethod failed: $err\n$stackTrace',
        );
        failures.add('$_storageStatsMethod failed: $err');
      }
    }

    if (Platform.isWindows) {
      final HostDiskSpaceSnapshot? snapshot = probeWindowsDiskSpaceBytes();
      if (!mounted) return;
      if (snapshot != null && snapshot.totalBytes > 0) {
        _updateState(
          _currentState.copyWith(
            totalBudgetBytes: snapshot.totalBytes,
            availableDiskBytes: snapshot.availableBytes,
            clearStorageStatsError: true,
          ),
        );
        return;
      }
      failures.add('GetDiskFreeSpaceExW returned no capacity');
      _updateState(
        _currentState.copyWith(
          storageStatsError:
              '${ModelManagerNotifier.storageCapacityUnavailableError}: ${failures.join('; ')}',
        ),
      );
      return;
    }

    try {
      final ProcessResult dfRes = await Process.run(
        'df',
        <String>['-Pk', Directory.current.path],
      );
      if (!mounted) return;
      if (dfRes.exitCode == 0) {
        final List<String> lines =
            (dfRes.stdout as String).trim().split(RegExp(r'\r?\n'));
        if (lines.length >= 2) {
          final List<String> cols = lines.last.trim().split(RegExp(r'\s+'));
          final int? totalKb = cols.length >= 4 ? int.tryParse(cols[1]) : null;
          final int? availableKb =
              cols.length >= 4 ? int.tryParse(cols[3]) : null;
          if (totalKb != null && totalKb > 0) {
            _updateState(
              _currentState.copyWith(
                totalBudgetBytes: totalKb * 1024,
                availableDiskBytes:
                    availableKb == null ? null : availableKb * 1024,
                clearStorageStatsError: true,
              ),
            );
            return;
          }
        }
        failures.add('df -k output had no parsable capacity column');
      } else {
        failures.add('df -k exited with ${dfRes.exitCode}');
      }
    } catch (err, stackTrace) {
      debugPrint('[ModelManagerNotifier] df -k failed: $err\n$stackTrace');
      failures.add('df -k failed: $err');
    }
    if (!mounted) return;
    _updateState(
      _currentState.copyWith(
        storageStatsError:
            '${ModelManagerNotifier.storageCapacityUnavailableError}: ${failures.join('; ')}',
      ),
    );
  }

  /// Queries runtime device capabilities; failures are surfaced as [ModelManagerState.capabilityError].
  Future<void> _checkCapabilitiesImpl() async {
    try {
      final caps = await _backend.getCapabilities();
      if (!mounted) return;
      _updateState(
        _currentState.copyWith(
          hasVulkan12: caps.executionPath == ExecutionPath.gpuVulkan,
          executionPath: caps.executionPath,
          clearCapabilityError: true,
        ),
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] checkCapabilities failed: $err\n$stackTrace',
      );
      if (!mounted) return;
      _updateState(
        _currentState.copyWith(
          hasVulkan12: false,
          capabilityError: err.toString(),
        ),
      );
    }
  }
}
