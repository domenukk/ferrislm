/// Utility helpers for formatting durations, memory sizes, and performance rates.
abstract final class FormattingUtils {
  static const int _kilo = 1024;
  static const int _mega = 1024 * 1024;
  static const int _giga = 1024 * 1024 * 1024;
  static const int _tera = 1024 * 1024 * 1024 * 1024;

  /// Formats byte counts into human-readable strings (B, KB, MB, GB, TB).
  static String formatBytes(int bytes) {
    if (bytes < 0) return '0 B';
    if (bytes < _kilo) return '$bytes B';
    if (bytes < _mega) return '${(bytes / _kilo).toStringAsFixed(1)} KB';
    if (bytes < _giga) return '${(bytes / _mega).toStringAsFixed(1)} MB';
    if (bytes < _tera) return '${(bytes / _giga).toStringAsFixed(2)} GB';
    return '${(bytes / _tera).toStringAsFixed(2)} TB';
  }

  /// Formats byte counts into compact integer-MB / 1-decimal-GB strings (e.g. "853 MB", "1.2 GB").
  static String formatCompactBytes(int bytes) {
    if (bytes <= 0) return '0 B';
    if (bytes < _kilo) return '$bytes B';
    if (bytes < _mega) return '${(bytes / _kilo).round()} KB';
    if (bytes < _giga) return '${(bytes / _mega).round()} MB';
    if (bytes < _tera) {
      final String gb = (bytes / _giga).toStringAsFixed(1);
      final String cleanGb =
          gb.endsWith('.0') ? gb.substring(0, gb.length - 2) : gb;
      return '$cleanGb GB';
    }
    final String tb = (bytes / _tera).toStringAsFixed(1);
    final String cleanTb =
        tb.endsWith('.0') ? tb.substring(0, tb.length - 2) : tb;
    return '$cleanTb TB';
  }

  /// Formats BigInt byte counts into human-readable strings.
  static String formatBigIntBytes(BigInt bytes) {
    return formatBytes(bytes.toInt());
  }

  /// Formats transfer speed in bytes per second.
  static String formatBytesPerSecond(double bytesPerS) {
    if (bytesPerS <= 0) return 'unknown';
    return '${formatBytes(bytesPerS.round())}/s';
  }

  /// Formats elapsed duration into concise time notation (e.g., "1.4s" or "2m 15s").
  static String formatDuration(Duration duration) {
    final totalMs = duration.inMilliseconds;
    if (totalMs < 1000) return '${totalMs}ms';
    final seconds = totalMs / 1000.0;
    if (seconds < 60) return '${seconds.toStringAsFixed(1)}s';
    final mins = duration.inMinutes;
    final remainingSecs = duration.inSeconds % 60;
    return '${mins}m ${remainingSecs}s';
  }

  /// Formats token throughput rate (e.g., "42.5 tok/s").
  static String formatTokensPerSecond(double tokPerSec) {
    if (tokPerSec <= 0) return 'unknown';
    return '${tokPerSec.toStringAsFixed(1)} tok/s';
  }

  static const int _secondsPerMinute = 60;
  static const int _secondsPerHour = 3600;

  /// Formats estimated remaining duration into user-friendly time notation (e.g., "45s remaining", "4m 12s remaining", "1h 24m remaining").
  static String formatDurationRemaining(int totalSeconds) {
    if (totalSeconds <= 0) return '0s remaining';
    if (totalSeconds < _secondsPerMinute) {
      return '${totalSeconds}s remaining';
    }
    if (totalSeconds < _secondsPerHour) {
      final mins = totalSeconds ~/ _secondsPerMinute;
      final secs = totalSeconds % _secondsPerMinute;
      if (secs == 0) return '${mins}m remaining';
      return '${mins}m ${secs}s remaining';
    }
    final hours = totalSeconds ~/ _secondsPerHour;
    final mins = (totalSeconds % _secondsPerHour) ~/ _secondsPerMinute;
    if (mins == 0) return '${hours}h remaining';
    return '${hours}h ${mins}m remaining';
  }

  static const int _metricThousand = 1000;
  static const int _metricMillion = 1000 * 1000;

  /// Formats raw counts (likes, downloads, stars) into human-friendly compact notation (e.g. 1.4k, 284k, 1.2M).
  static String formatCompactNumber(int count) {
    if (count <= 0) return '0';
    if (count < _metricThousand) return '$count';
    if (count < _metricMillion) {
      final double inK = count / _metricThousand;
      final String formatted =
          inK >= 10.0 ? inK.toStringAsFixed(0) : inK.toStringAsFixed(1);
      final String clean = formatted.endsWith('.0')
          ? formatted.substring(0, formatted.length - 2)
          : formatted;
      return '${clean}k';
    }
    final double inM = count / _metricMillion;
    final String formatted =
        inM >= 10.0 ? inM.toStringAsFixed(0) : inM.toStringAsFixed(1);
    final String clean = formatted.endsWith('.0')
        ? formatted.substring(0, formatted.length - 2)
        : formatted;
    return '${clean}M';
  }

  static const List<String> _shortMonths = <String>[
    'Jan',
    'Feb',
    'Mar',
    'Apr',
    'May',
    'Jun',
    'Jul',
    'Aug',
    'Sep',
    'Oct',
    'Nov',
    'Dec',
  ];

  /// Formats a DateTime into a human-friendly short UTC timestamp (e.g. "Oct 3, 2026 · 10:45:00 UTC")
  /// rather than a raw ISO-8601 `T...Z` literal (`L181.D`).
  static String formatTimestamp(DateTime dt) {
    final DateTime utc = dt.toUtc();
    final String month = _shortMonths[utc.month - 1];
    final String hh =
        utc.hour.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String mm =
        utc.minute.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String ss =
        utc.second.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    return '$month ${utc.day}, ${utc.year} · $hh:$mm:$ss UTC';
  }

  /// Formats a DateTime into a human-friendly relative or short timestamp (`"Just now"`, `"5m ago"`, `"Oct 3"`).
  static String formatRelativeOrShortTimestamp(
    DateTime dt, {
    DateTime? referenceNow,
  }) {
    final DateTime now = (referenceNow ?? DateTime.now()).toUtc();
    final DateTime target = dt.toUtc();
    final Duration diff = now.difference(target);
    if (!diff.isNegative) {
      if (diff.inSeconds < _secondsPerMinute) {
        return 'Just now';
      }
      if (diff.inMinutes < _secondsPerMinute) {
        return '${diff.inMinutes}m ago';
      }
      if (diff.inHours < 24) {
        return '${diff.inHours}h ago';
      }
      if (diff.inDays < 7) {
        return '${diff.inDays}d ago';
      }
    }
    final String month = _shortMonths[target.month - 1];
    return target.year == now.year
        ? '$month ${target.day}'
        : '$month ${target.day}, ${target.year}';
  }

  static const int _yearPadWidth = 4;
  static const int _twoDigitPadWidth = 2;
  static const int _maxShortTimeZoneNameLength = 6;
  static const String _zeroPadChar = '0';

  /// Formats a DateTime into a human-readable local timestamp with UTC offset and timezone name.
  static String formatLocalTimestamp(DateTime dt) {
    final local = dt.toLocal();
    final String y = local.year.toString().padLeft(_yearPadWidth, _zeroPadChar);
    final String m =
        local.month.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String d =
        local.day.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String hh =
        local.hour.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String mm =
        local.minute.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String ss =
        local.second.toString().padLeft(_twoDigitPadWidth, _zeroPadChar);
    final Duration offset = local.timeZoneOffset;
    final String sign = offset.isNegative ? '-' : '+';
    final int absMinutes = offset.inMinutes.abs();
    final String offH = (absMinutes ~/ _secondsPerMinute)
        .toString()
        .padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String offM = (absMinutes % _secondsPerMinute)
        .toString()
        .padLeft(_twoDigitPadWidth, _zeroPadChar);
    final String tzName = local.timeZoneName.trim();
    final String tzSuffix =
        (tzName.isNotEmpty && tzName.length <= _maxShortTimeZoneNameLength)
            ? ' ($tzName)'
            : '';
    return '$y-$m-$d $hh:$mm:$ss $sign$offH:$offM$tzSuffix';
  }

  /// Formats a DateTime into a compact UTC clock string (e.g. "05:11:00 UTC").
  static String formatTimeOfDayUtc(DateTime dt) {
    final utc = dt.toUtc();
    final String hh = utc.hour.toString().padLeft(2, '0');
    final String mm = utc.minute.toString().padLeft(2, '0');
    final String ss = utc.second.toString().padLeft(2, '0');
    return '$hh:$mm:$ss UTC';
  }
}
