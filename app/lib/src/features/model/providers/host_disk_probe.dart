import 'host_disk_probe_stub.dart'
    if (dart.library.ffi) 'host_disk_probe_io.dart' as impl;

const int _kBytesPerKibibyte = 1024;
const int _kDfMinColumns = 4;
const int _kDfTotalKbColumnIndex = 1;
const int _kDfAvailableKbColumnIndex = 3;
final RegExp _kDfLineSplit = RegExp(r'\r?\n');
final RegExp _kDfWhitespaceSplit = RegExp(r'\s+');

/// In-process Windows disk space snapshot for the current volume (`totalBytes`, `availableBytes`).
typedef HostDiskSpaceSnapshot = ({int totalBytes, int availableBytes});

/// Probes total and caller-available disk space in bytes using Win32 `GetDiskFreeSpaceExW`
/// on Windows (zero subprocess forks, works under PowerShell ConstrainedLanguageMode).
/// Returns `null` on non-Windows platforms or Web.
HostDiskSpaceSnapshot? probeWindowsDiskSpaceBytes() =>
    impl.probeWindowsDiskSpaceBytesImpl();

/// Parses POSIX `df -Pk` stdout (including wrapped LVM/LUKS device rows) into bytes.
HostDiskSpaceSnapshot? parseDfPkOutput(String stdout) {
  final List<String> lines = stdout
      .trim()
      .split(_kDfLineSplit)
      .map((String l) => l.trim())
      .where((String l) => l.isNotEmpty)
      .toList(growable: false);
  if (lines.length < 2) {
    return null;
  }
  List<String> cols = lines.last.split(_kDfWhitespaceSplit);
  if (lines.length >= 3 &&
      (cols.length < _kDfMinColumns ||
          (int.tryParse(cols.first) != null &&
              lines[lines.length - 2].split(_kDfWhitespaceSplit).length ==
                  1))) {
    cols = <String>[
      ...lines[lines.length - 2].split(_kDfWhitespaceSplit),
      ...cols,
    ];
  }
  if (cols.length < _kDfMinColumns) {
    return null;
  }
  final int? totalKb = int.tryParse(cols[_kDfTotalKbColumnIndex]);
  final int? availableKb = int.tryParse(cols[_kDfAvailableKbColumnIndex]);
  if (totalKb == null ||
      totalKb <= 0 ||
      availableKb == null ||
      availableKb < 0) {
    return null;
  }
  final int totalBytes = totalKb * _kBytesPerKibibyte;
  final int rawAvailable = availableKb * _kBytesPerKibibyte;
  return (
    totalBytes: totalBytes,
    availableBytes: rawAvailable > totalBytes ? totalBytes : rawAvailable,
  );
}
