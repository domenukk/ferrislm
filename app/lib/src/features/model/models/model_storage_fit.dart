import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/dto.dart';
import 'model_item.dart';

/// Pre-download storage eligibility classification for a model checkpoint.
enum ModelStorageFitStatus {
  /// Either the model's disk size or the device's free storage is unknown.
  unknown,

  /// Free storage covers the checkpoint plus the `1.05x` download headroom.
  fits,

  /// Current free storage is short, but pruning installed local models can free enough space.
  insufficientReclaimable,

  /// Even pruning every installed local model would not fit the checkpoint + headroom.
  insufficientExceedsQuota,
}

/// Typed storage capacity check matching `flm_get::StorageQuotaReport::required_with_headroom`.
final class ModelStorageFit {
  /// Numerator for the `1.05x` (`105 / 100`) storage preflight headroom (`crates/flm-get`).
  static const int quotaHeadroomNumerator = 105;

  /// Denominator for the `1.05x` (`105 / 100`) storage preflight headroom (`crates/flm-get`).
  static const int quotaHeadroomDenominator = 100;

  static const String _tooLargeLabel = 'Too large';
  static const String _downloadLabel = 'Download';
  static const String _freePrefix = 'Free ';

  static final BigInt _headroomNumBig = BigInt.from(quotaHeadroomNumerator);
  static final BigInt _headroomDenBig = BigInt.from(quotaHeadroomDenominator);
  static final BigInt _headroomRoundBig =
      BigInt.from(quotaHeadroomDenominator - 1);

  static final RegExp _legacyRawQuotaRegex = RegExp(
    r'required\s+(\d+)\s+bytes,\s+(?:but\s+only\s+)?available\s+(\d+)\s+bytes'
    r'|required\s+(\d+)\s+bytes,\s+but\s+only\s+(\d+)\s+bytes\s+available',
    caseSensitive: false,
  );

  final ModelStorageFitStatus status;
  final int modelBytes;
  final int requiredBytes;
  final int availableBytes;
  final int shortfallBytes;
  final int reclaimableBytes;
  final int totalQuotaBytes;
  final List<ModelItem> pruneCandidates;
  final Set<String> suggestedPruneIds;

  const ModelStorageFit({
    required this.status,
    required this.modelBytes,
    required this.requiredBytes,
    required this.availableBytes,
    required this.shortfallBytes,
    required this.reclaimableBytes,
    required this.totalQuotaBytes,
    required this.pruneCandidates,
    required this.suggestedPruneIds,
  });

  /// Computes `ceil(totalBytes * 105 / 100)` without 53-bit web integer overflow.
  static int requiredWithHeadroom(int totalBytes) {
    if (totalBytes <= 0) return 0;
    final BigInt scaled =
        (BigInt.from(totalBytes) * _headroomNumBig + _headroomRoundBig) ~/
            _headroomDenBig;
    return scaled.toInt();
  }

  /// Collects installed/incomplete local weight models with known size, sorted largest first.
  static List<ModelItem> collectPruneCandidates(Iterable<ModelItem> models) {
    final Set<String> seenKeys = <String>{};
    final List<ModelItem> candidates = <ModelItem>[];
    for (final ModelItem m in models) {
      final bool hasVerifiedFailedDiskBytes =
          m.installState == ModelInstallState.failed &&
              m.localPath != null &&
              m.localPath!.trim().isNotEmpty;
      final bool isStoredLocally = m.isLocalWeightsModel &&
          !m.isDownloading &&
          !m.isRepacking &&
          m.sizeBytes > 0 &&
          (m.isReady || m.isInstalled || hasVerifiedFailedDiskBytes);
      if (!isStoredLocally) continue;
      final String dedupKey = (m.hubRepo ?? m.id).trim().toLowerCase();
      if (dedupKey.isEmpty || !seenKeys.add(dedupKey)) continue;
      candidates.add(m);
    }
    candidates.sort((ModelItem a, ModelItem b) {
      final int sizeCmp = b.sizeBytes.compareTo(a.sizeBytes);
      if (sizeCmp != 0) return sizeCmp;
      final int nameCmp = a.name.toLowerCase().compareTo(b.name.toLowerCase());
      if (nameCmp != 0) return nameCmp;
      return a.id.compareTo(b.id);
    });
    return List<ModelItem>.unmodifiable(candidates);
  }

  /// Evaluates whether [modelBytes] fits within [freeDiskBytes] (with `1.05x` headroom).
  static ModelStorageFit evaluate({
    required int modelBytes,
    required int? freeDiskBytes,
    required int totalBudgetBytes,
    required Iterable<ModelItem> installedModels,
    String? activeModelId,
  }) {
    final List<ModelItem> candidates = collectPruneCandidates(installedModels);
    int reclaimable = 0;
    for (final ModelItem m in candidates) {
      reclaimable += m.sizeBytes;
    }
    final int safeQuota = totalBudgetBytes > 0 ? totalBudgetBytes : 0;
    if (modelBytes <= 0 || freeDiskBytes == null) {
      return ModelStorageFit(
        status: ModelStorageFitStatus.unknown,
        modelBytes: modelBytes > 0 ? modelBytes : 0,
        requiredBytes: requiredWithHeadroom(modelBytes),
        availableBytes:
            freeDiskBytes != null && freeDiskBytes > 0 ? freeDiskBytes : 0,
        shortfallBytes: 0,
        reclaimableBytes: reclaimable,
        totalQuotaBytes: safeQuota,
        pruneCandidates: candidates,
        suggestedPruneIds: const <String>{},
      );
    }

    final int safeFree = freeDiskBytes > 0 ? freeDiskBytes : 0;
    final int required = requiredWithHeadroom(modelBytes);
    if (safeFree >= required) {
      return ModelStorageFit(
        status: ModelStorageFitStatus.fits,
        modelBytes: modelBytes,
        requiredBytes: required,
        availableBytes: safeFree,
        shortfallBytes: 0,
        reclaimableBytes: reclaimable,
        totalQuotaBytes: safeQuota,
        pruneCandidates: candidates,
        suggestedPruneIds: const <String>{},
      );
    }

    final int shortfall = required - safeFree;
    if (reclaimable >= shortfall) {
      final Set<String> suggested = _selectSuggestedPruneIds(
        candidates,
        shortfallBytes: shortfall,
        activeModelId: activeModelId,
      );
      return ModelStorageFit(
        status: ModelStorageFitStatus.insufficientReclaimable,
        modelBytes: modelBytes,
        requiredBytes: required,
        availableBytes: safeFree,
        shortfallBytes: shortfall,
        reclaimableBytes: reclaimable,
        totalQuotaBytes: safeQuota,
        pruneCandidates: candidates,
        suggestedPruneIds: suggested,
      );
    }

    return ModelStorageFit(
      status: ModelStorageFitStatus.insufficientExceedsQuota,
      modelBytes: modelBytes,
      requiredBytes: required,
      availableBytes: safeFree,
      shortfallBytes: shortfall,
      reclaimableBytes: reclaimable,
      totalQuotaBytes: safeQuota,
      pruneCandidates: candidates,
      suggestedPruneIds: const <String>{},
    );
  }

  static Set<String> _selectSuggestedPruneIds(
    List<ModelItem> candidatesLargestFirst, {
    required int shortfallBytes,
    String? activeModelId,
  }) {
    final String normalizedActive = (activeModelId ?? '').trim().toLowerCase();
    bool isActive(ModelItem m) =>
        normalizedActive.isNotEmpty &&
        (m.id.trim().toLowerCase() == normalizedActive ||
            (m.hubRepo ?? '').trim().toLowerCase() == normalizedActive);

    final Set<String> selected = <String>{};
    int freed = 0;
    for (final ModelItem m in candidatesLargestFirst) {
      if (freed >= shortfallBytes) break;
      if (isActive(m)) continue;
      selected.add(m.id);
      freed += m.sizeBytes;
    }
    if (freed < shortfallBytes) {
      for (final ModelItem m in candidatesLargestFirst) {
        if (freed >= shortfallBytes) break;
        if (selected.contains(m.id)) continue;
        selected.add(m.id);
        freed += m.sizeBytes;
      }
    }
    return Set<String>.unmodifiable(selected);
  }

  bool get isInsufficient =>
      status == ModelStorageFitStatus.insufficientReclaimable ||
      status == ModelStorageFitStatus.insufficientExceedsQuota;

  bool get canFreeEnoughSpace =>
      status == ModelStorageFitStatus.insufficientReclaimable;

  bool get exceedsTotalCapacity =>
      status == ModelStorageFitStatus.insufficientExceedsQuota;

  int get maxPossibleAvailableBytes => availableBytes + reclaimableBytes;

  /// Concise button label (`Download`, `Free 2.4 GB`, or `Too large`).
  String get compactActionLabel => switch (status) {
        ModelStorageFitStatus.insufficientReclaimable =>
          '$_freePrefix${FormattingUtils.formatCompactBytes(shortfallBytes)}',
        ModelStorageFitStatus.insufficientExceedsQuota => _tooLargeLabel,
        ModelStorageFitStatus.fits ||
        ModelStorageFitStatus.unknown =>
          _downloadLabel,
      };

  /// Concise hover/accessibility tooltip with formatted GB/MB values.
  String get tooltip => switch (status) {
        ModelStorageFitStatus.insufficientReclaimable =>
          'Needs ${FormattingUtils.formatBytes(requiredBytes)} · '
              '${FormattingUtils.formatBytes(availableBytes)} free',
        ModelStorageFitStatus.insufficientExceedsQuota =>
          'Needs ${FormattingUtils.formatBytes(requiredBytes)} · '
              '${FormattingUtils.formatBytes(maxPossibleAvailableBytes)} max',
        ModelStorageFitStatus.fits || ModelStorageFitStatus.unknown => '',
      };

  /// Returns `true` when [message] represents a storage/quota exhaustion error.
  static bool isQuotaErrorMessage(String? message) {
    if (message == null || message.trim().isEmpty) return false;
    final String lower = message.toLowerCase();
    return lower.contains('not enough storage') ||
        lower.contains('storage quota exceeded') ||
        lower.contains('insufficient disk space') ||
        lower.contains('quotaexceedederror');
  }

  /// Replaces legacy raw-byte quota errors with formatted GB/MB copy if encountered.
  static String formatQuotaErrorMessage(String rawMessage) {
    final RegExpMatch? match = _legacyRawQuotaRegex.firstMatch(rawMessage);
    if (match == null) return rawMessage;
    final int? req = int.tryParse(match.group(1) ?? match.group(3) ?? '');
    final int? avail = int.tryParse(match.group(2) ?? match.group(4) ?? '');
    if (req == null || avail == null) return rawMessage;
    final int shortfall = req > avail ? req - avail : 0;
    final String reqStr = FormattingUtils.formatBytes(req);
    final String availStr = FormattingUtils.formatBytes(avail);
    if (shortfall > 0) {
      return 'Not enough storage: needs $reqStr, $availStr free '
          '(free ${FormattingUtils.formatBytes(shortfall)} more)';
    }
    return 'Not enough storage: needs $reqStr, $availStr free';
  }
}
