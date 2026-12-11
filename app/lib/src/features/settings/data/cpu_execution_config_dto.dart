import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';

/// Thread scheduling priority exposed in Settings › Models & Hardware (`L151.B.1`).
enum CpuPriorityUi {
  normal('normal', 'Normal'),
  high('high', 'High');

  const CpuPriorityUi(this.wireName, this.label);

  /// Lowercase wire token (`"normal"` or `"high"`).
  final String wireName;

  /// User-facing display label.
  final String label;

  /// Parses a string token into [CpuPriorityUi], defaulting to [normal].
  static CpuPriorityUi fromString(String? value) {
    if (value == null) {
      return CpuPriorityUi.normal;
    }
    return switch (value.trim().toLowerCase()) {
      'high' => CpuPriorityUi.high,
      _ => CpuPriorityUi.normal,
    };
  }
}

/// Strongly-typed DTO representing the `[cpu]` execution section of `agent.toml` (`L151.B.1`).
final class ConfigCpuSectionDto {
  const ConfigCpuSectionDto({
    this.threads,
    this.threadsBatch,
    this.pollUs,
    this.priority = defaultPriority,
    this.repack = defaultRepack,
  });

  /// Validates bounds and returns a new [ConfigCpuSectionDto].
  factory ConfigCpuSectionDto.checked({
    int? threads,
    int? threadsBatch,
    int? pollUs,
    CpuPriorityUi priority = defaultPriority,
    bool repack = defaultRepack,
  }) {
    validateBounds(
      threads: threads,
      threadsBatch: threadsBatch,
      pollUs: pollUs,
    );
    return ConfigCpuSectionDto(
      threads: threads,
      threadsBatch: threadsBatch,
      pollUs: pollUs,
      priority: priority,
      repack: repack,
    );
  }

  static const int minThreads = 1;
  static const int maxThreads = 32;
  static const CpuPriorityUi defaultPriority = CpuPriorityUi.normal;
  static const bool defaultRepack = true;

  /// Generation decode thread pool size (`None` / `null` indicates Auto / system default).
  final int? threads;

  /// Prompt prefill / batch thread count (`None` / `null` indicates Auto / system default).
  final int? threadsBatch;

  /// Worker thread polling spin time before sleep in microseconds (`None` / `null` indicates default).
  final int? pollUs;

  /// OS thread scheduling priority (`normal` or `high`).
  final CpuPriorityUi priority;

  /// Load-time 4-row interleaved weight repacking for AVX2/NEON resident host GEMM/GEMV.
  final bool repack;

  /// Validates this instance's thread bounds and non-negative poll duration.
  void validate() {
    validateBounds(
      threads: threads,
      threadsBatch: threadsBatch,
      pollUs: pollUs,
    );
  }

  /// Static bounds validation for CPU settings, throwing [ArgumentError] on any violation.
  static void validateBounds({
    int? threads,
    int? threadsBatch,
    int? pollUs,
  }) {
    if (threads != null && (threads < minThreads || threads > maxThreads)) {
      throw ArgumentError.value(
        threads,
        'threads',
        'threads must be in $minThreads..$maxThreads or null for auto',
      );
    }
    if (threadsBatch != null &&
        (threadsBatch < minThreads || threadsBatch > maxThreads)) {
      throw ArgumentError.value(
        threadsBatch,
        'threadsBatch',
        'threadsBatch must be in $minThreads..$maxThreads or null for auto',
      );
    }
    if (pollUs != null && pollUs < 0) {
      throw ArgumentError.value(
        pollUs,
        'pollUs',
        'pollUs must be non-negative',
      );
    }
  }

  ConfigCpuSectionDto copyWith({
    int? threads,
    bool clearThreads = false,
    int? threadsBatch,
    bool clearThreadsBatch = false,
    int? pollUs,
    bool clearPollUs = false,
    CpuPriorityUi? priority,
    bool? repack,
  }) {
    final int? nextThreads = clearThreads ? null : (threads ?? this.threads);
    final int? nextThreadsBatch =
        clearThreadsBatch ? null : (threadsBatch ?? this.threadsBatch);
    final int? nextPollUs = clearPollUs ? null : (pollUs ?? this.pollUs);
    return ConfigCpuSectionDto.checked(
      threads: nextThreads,
      threadsBatch: nextThreadsBatch,
      pollUs: nextPollUs,
      priority: priority ?? this.priority,
      repack: repack ?? this.repack,
    );
  }

  /// Parses the `[cpu]` table from canonical `agent.toml` text.
  static ConfigCpuSectionDto fromToml(String tomlText) {
    int? threads;
    int? threadsBatch;
    int? pollUs;
    CpuPriorityUi priority = defaultPriority;
    bool repack = defaultRepack;

    bool inCpuSection = false;
    for (final String rawLine in tomlText.split('\n')) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.isEmpty) {
        continue;
      }
      if (line.startsWith('[') && line.endsWith(']')) {
        final String sec = line.substring(1, line.length - 1).trim();
        inCpuSection = sec == 'cpu';
        continue;
      }
      if (!inCpuSection) {
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) {
        continue;
      }
      final String key = line.substring(0, eqIdx).trim();
      final String valStr = line.substring(eqIdx + 1).trim();

      switch (key) {
        case 'threads':
          final int? parsed = int.tryParse(valStr);
          if (parsed != null && parsed >= minThreads && parsed <= maxThreads) {
            threads = parsed;
          }
        case 'threads_batch':
          final int? parsed = int.tryParse(valStr);
          if (parsed != null && parsed >= minThreads && parsed <= maxThreads) {
            threadsBatch = parsed;
          }
        case 'poll_us':
          final int? parsed = int.tryParse(valStr);
          if (parsed != null && parsed >= 0) {
            pollUs = parsed;
          }
        case 'priority':
          final String unquoted = _unquote(valStr);
          priority = CpuPriorityUi.fromString(unquoted);
        case 'repack':
          final String lower = valStr.toLowerCase();
          if (lower == 'true') {
            repack = true;
          } else if (lower == 'false') {
            repack = false;
          }
      }
    }

    return ConfigCpuSectionDto(
      threads: threads,
      threadsBatch: threadsBatch,
      pollUs: pollUs,
      priority: priority,
      repack: repack,
    );
  }

  /// Updates or removes integer keys under `[cpu]` while strictly preserving comments and indentation.
  static String updateCpuIntKeyInToml(
    String tomlText,
    String key,
    int? value, {
    bool removeIfNull = false,
  }) {
    if (value == null && !removeIfNull) {
      return tomlText;
    }
    return _upsertCpuSectionKey(
      tomlText,
      key,
      value?.toString(),
    );
  }

  /// Updates priority under `[cpu]` while strictly preserving comments and indentation.
  static String updateCpuPriorityInToml(
    String tomlText,
    CpuPriorityUi priority,
  ) {
    return _upsertCpuSectionKey(
      tomlText,
      'priority',
      '"${priority.wireName}"',
    );
  }

  /// Updates repack boolean under `[cpu]` while strictly preserving comments and indentation.
  static String updateCpuRepackInToml(
    String tomlText,
    bool repack,
  ) {
    return _upsertCpuSectionKey(
      tomlText,
      'repack',
      repack.toString(),
    );
  }

  /// Applies all configuration values in this DTO into `tomlText` while preserving user comments.
  String applyToTomlText(String tomlText) {
    validate();
    String result = tomlText;
    result = updateCpuIntKeyInToml(
      result,
      'threads',
      threads,
      removeIfNull: true,
    );
    result = updateCpuIntKeyInToml(
      result,
      'threads_batch',
      threadsBatch,
      removeIfNull: true,
    );
    if (pollUs != null) {
      result = updateCpuIntKeyInToml(
        result,
        'poll_us',
        pollUs,
      );
    }
    result = updateCpuPriorityInToml(result, priority);
    result = updateCpuRepackInToml(result, repack);
    return result;
  }

  static String _upsertCpuSectionKey(
    String tomlText,
    String key,
    String? formattedValue,
  ) {
    final List<String> lines = tomlText.split('\n');
    final List<String> newLines = <String>[];
    bool inCpuSection = false;
    bool cpuSectionFound = false;
    int? sectionHeaderLineIdx;
    bool keyProcessed = false;

    for (int idx = 0; idx < lines.length; idx++) {
      final String rawLine = lines[idx];
      final String uncommented = _stripTomlComment(rawLine).trim();

      if (uncommented.startsWith('[') && uncommented.endsWith(']')) {
        final String secName =
            uncommented.substring(1, uncommented.length - 1).trim();
        if (secName == 'cpu') {
          inCpuSection = true;
          cpuSectionFound = true;
          sectionHeaderLineIdx = idx;
          newLines.add(rawLine);
          continue;
        } else if (inCpuSection) {
          inCpuSection = false;
        }
      }

      if (inCpuSection && !keyProcessed) {
        final String uncommentedField = _stripTomlComment(rawLine);
        final int eqIdx = uncommentedField.indexOf('=');
        if (eqIdx > 0) {
          final String k = uncommentedField.substring(0, eqIdx).trim();
          if (k == key) {
            keyProcessed = true;
            if (formattedValue == null) {
              // Value cleared -> remove this line
              continue;
            }
            final int indentLen = rawLine.length - rawLine.trimLeft().length;
            final String indent = rawLine.substring(0, indentLen);
            final int commentIdx = rawLine.indexOf('#');
            final String comment =
                commentIdx >= 0 ? ' ${rawLine.substring(commentIdx)}' : '';
            newLines.add('$indent$key = $formattedValue$comment');
            continue;
          }
        }
      }

      newLines.add(rawLine);
    }

    if (!cpuSectionFound) {
      if (formattedValue == null) {
        return tomlText;
      }
      final String trimmed = tomlText.trimRight();
      if (trimmed.isEmpty) {
        return '[cpu]\n$key = $formattedValue\n';
      }
      return '$trimmed\n\n[cpu]\n$key = $formattedValue\n';
    }

    if (!keyProcessed &&
        formattedValue != null &&
        sectionHeaderLineIdx != null) {
      newLines.insert(sectionHeaderLineIdx + 1, '$key = $formattedValue');
    }

    String result = newLines.join('\n');
    if (tomlText.endsWith('\n') && !result.endsWith('\n')) {
      result = '$result\n';
    }
    return result;
  }

  static String _stripTomlComment(String line) {
    bool inQuotes = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == '"' && (i == 0 || line[i - 1] != r'\')) {
        inQuotes = !inQuotes;
      } else if (ch == '#' && !inQuotes) {
        return line.substring(0, i);
      }
    }
    return line;
  }

  static String _unquote(String val) {
    final String trimmed = val.trim();
    if (trimmed.length >= 2 &&
        ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigCpuSectionDto &&
          runtimeType == other.runtimeType &&
          threads == other.threads &&
          threadsBatch == other.threadsBatch &&
          pollUs == other.pollUs &&
          priority == other.priority &&
          repack == other.repack;

  @override
  int get hashCode => Object.hash(
        threads,
        threadsBatch,
        pollUs,
        priority,
        repack,
      );

  @override
  String toString() =>
      'ConfigCpuSectionDto(threads: $threads, threadsBatch: $threadsBatch, '
      'pollUs: $pollUs, priority: ${priority.wireName}, repack: $repack)';
}

/// Extension projecting `[cpu]` execution settings on [frb_config.ConfigOverviewDto] (`L151.B.1`).
extension ConfigOverviewDtoCpuExtension on frb_config.ConfigOverviewDto {
  /// Resolved `[cpu]` configuration from [tomlText].
  ConfigCpuSectionDto get cpuConfig => ConfigCpuSectionDto.fromToml(tomlText);
}

/// Strongly-typed patch updating `[cpu]` thread pool, scheduling priority, and weight repacking (`L151.B.1`).
final class CpuExecutionConfigPatch implements SettingsGatewayPatch {
  CpuExecutionConfigPatch({
    this.threads,
    this.clearThreads = false,
    this.threadsBatch,
    this.clearThreadsBatch = false,
    this.pollUs,
    this.clearPollUs = false,
    this.priority,
    this.repack,
  }) {
    validate();
  }

  /// Construct a patch from an existing [ConfigCpuSectionDto].
  factory CpuExecutionConfigPatch.fromDto(ConfigCpuSectionDto dto) =>
      CpuExecutionConfigPatch(
        threads: dto.threads,
        clearThreads: dto.threads == null,
        threadsBatch: dto.threadsBatch,
        clearThreadsBatch: dto.threadsBatch == null,
        pollUs: dto.pollUs,
        clearPollUs: dto.pollUs == null,
        priority: dto.priority,
        repack: dto.repack,
      );

  final int? threads;
  final bool clearThreads;
  final int? threadsBatch;
  final bool clearThreadsBatch;
  final int? pollUs;
  final bool clearPollUs;
  final CpuPriorityUi? priority;
  final bool? repack;

  /// Validates bounds, rejecting zero or invalid thread counts with [ArgumentError].
  @override
  void validate() {
    if (threads == null &&
        !clearThreads &&
        threadsBatch == null &&
        !clearThreadsBatch &&
        pollUs == null &&
        !clearPollUs &&
        priority == null &&
        repack == null) {
      throw ArgumentError(
        'CpuExecutionConfigPatch must specify at least one field or clear flag',
      );
    }
    ConfigCpuSectionDto.validateBounds(
      threads: threads,
      threadsBatch: threadsBatch,
      pollUs: pollUs,
    );
  }

  /// Resolves this patch against [base] (or defaults when omitted).
  ConfigCpuSectionDto toDto({ConfigCpuSectionDto? base}) {
    final ConfigCpuSectionDto resolvedBase =
        base ?? const ConfigCpuSectionDto();
    final int? effectiveThreads =
        clearThreads ? null : (threads ?? resolvedBase.threads);
    final int? effectiveThreadsBatch =
        clearThreadsBatch ? null : (threadsBatch ?? resolvedBase.threadsBatch);
    final int? effectivePollUs =
        clearPollUs ? null : (pollUs ?? resolvedBase.pollUs);
    final CpuPriorityUi effectivePriority = priority ?? resolvedBase.priority;
    final bool effectiveRepack = repack ?? resolvedBase.repack;

    return ConfigCpuSectionDto.checked(
      threads: effectiveThreads,
      threadsBatch: effectiveThreadsBatch,
      pollUs: effectivePollUs,
      priority: effectivePriority,
      repack: effectiveRepack,
    );
  }

  /// Applies this patch directly to `tomlText` while preserving user comments and structure.
  String applyToTomlText(String tomlText) {
    validate();
    String result = tomlText;
    if (clearThreads || threads != null) {
      result = ConfigCpuSectionDto.updateCpuIntKeyInToml(
        result,
        'threads',
        clearThreads ? null : threads,
        removeIfNull: clearThreads,
      );
    }
    if (clearThreadsBatch || threadsBatch != null) {
      result = ConfigCpuSectionDto.updateCpuIntKeyInToml(
        result,
        'threads_batch',
        clearThreadsBatch ? null : threadsBatch,
        removeIfNull: clearThreadsBatch,
      );
    }
    if (clearPollUs || pollUs != null) {
      result = ConfigCpuSectionDto.updateCpuIntKeyInToml(
        result,
        'poll_us',
        clearPollUs ? null : pollUs,
        removeIfNull: clearPollUs,
      );
    }
    if (priority != null) {
      result = ConfigCpuSectionDto.updateCpuPriorityInToml(result, priority!);
    }
    if (repack != null) {
      result = ConfigCpuSectionDto.updateCpuRepackInToml(result, repack!);
    }
    return result;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is CpuExecutionConfigPatch &&
          runtimeType == other.runtimeType &&
          threads == other.threads &&
          clearThreads == other.clearThreads &&
          threadsBatch == other.threadsBatch &&
          clearThreadsBatch == other.clearThreadsBatch &&
          pollUs == other.pollUs &&
          clearPollUs == other.clearPollUs &&
          priority == other.priority &&
          repack == other.repack;

  @override
  int get hashCode => Object.hash(
        threads,
        clearThreads,
        threadsBatch,
        clearThreadsBatch,
        pollUs,
        clearPollUs,
        priority,
        repack,
      );

  @override
  String toString() =>
      'CpuExecutionConfigPatch(threads: $threads, clearThreads: $clearThreads, '
      'threadsBatch: $threadsBatch, clearThreadsBatch: $clearThreadsBatch, '
      'priority: ${priority?.wireName}, repack: $repack)';
}
