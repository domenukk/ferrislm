import 'dart:ffi' as ffi;
import 'dart:io' show Directory, Platform, Process, ProcessResult;

import 'package:flutter/foundation.dart' show debugPrint;

import 'host_disk_probe.dart' show parseDfPkOutput;

export 'host_disk_probe.dart' show parseDfPkOutput;

const String _kernel32Dll = 'kernel32.dll';
const String _fnGetDiskFreeSpaceExW = 'GetDiskFreeSpaceExW';
const String _fnLocalAlloc = 'LocalAlloc';
const String _fnLocalFree = 'LocalFree';
const int _lmemFixedZeroInit = 0x0040;
const int _uint64SlotsCount = 3;
const int _uint64ByteSize = 8;
const String _kDfExecutable = 'df';
const String _kDfPosixKibibytesFlag = '-Pk';
const String _kDfEndOfOptionsFlag = '--';

typedef _GetDiskFreeSpaceExWNative = ffi.Int32 Function(
  ffi.Pointer<ffi.Uint16> lpDirectoryName,
  ffi.Pointer<ffi.Uint64> lpFreeBytesAvailableToCaller,
  ffi.Pointer<ffi.Uint64> lpTotalNumberOfBytes,
  ffi.Pointer<ffi.Uint64> lpTotalNumberOfFreeBytes,
);
typedef _GetDiskFreeSpaceExWDart = int Function(
  ffi.Pointer<ffi.Uint16> lpDirectoryName,
  ffi.Pointer<ffi.Uint64> lpFreeBytesAvailableToCaller,
  ffi.Pointer<ffi.Uint64> lpTotalNumberOfBytes,
  ffi.Pointer<ffi.Uint64> lpTotalNumberOfFreeBytes,
);

typedef _LocalAllocNative = ffi.Pointer<ffi.Void> Function(
  ffi.Uint32 uFlags,
  ffi.IntPtr uBytes,
);
typedef _LocalAllocDart = ffi.Pointer<ffi.Void> Function(
  int uFlags,
  int uBytes,
);

typedef _LocalFreeNative = ffi.Pointer<ffi.Void> Function(
  ffi.Pointer<ffi.Void> hMem,
);
typedef _LocalFreeDart = ffi.Pointer<ffi.Void> Function(
  ffi.Pointer<ffi.Void> hMem,
);

/// Queries `GetDiskFreeSpaceExW(NULL, ...)` from `kernel32.dll` for the volume holding the
/// current working directory without spawning subprocesses (`powershell.exe` / `df` / `wmic`).
({int totalBytes, int availableBytes})? probeWindowsDiskSpaceBytesImpl() {
  if (!Platform.isWindows) {
    return null;
  }
  try {
    final ffi.DynamicLibrary kernel32 = ffi.DynamicLibrary.open(_kernel32Dll);
    final _LocalAllocDart localAlloc =
        kernel32.lookupFunction<_LocalAllocNative, _LocalAllocDart>(
      _fnLocalAlloc,
    );
    final _LocalFreeDart localFree =
        kernel32.lookupFunction<_LocalFreeNative, _LocalFreeDart>(_fnLocalFree);
    final _GetDiskFreeSpaceExWDart getDiskFreeSpaceExW = kernel32
        .lookupFunction<_GetDiskFreeSpaceExWNative, _GetDiskFreeSpaceExWDart>(
      _fnGetDiskFreeSpaceExW,
    );

    final ffi.Pointer<ffi.Void> rawBuf = localAlloc(
      _lmemFixedZeroInit,
      _uint64SlotsCount * _uint64ByteSize,
    );
    if (rawBuf == ffi.nullptr) {
      return null;
    }
    try {
      final ffi.Pointer<ffi.Uint64> slots = rawBuf.cast<ffi.Uint64>();
      final int ok = getDiskFreeSpaceExW(
        ffi.nullptr,
        slots,
        ffi.Pointer<ffi.Uint64>.fromAddress(slots.address + _uint64ByteSize),
        ffi.Pointer<ffi.Uint64>.fromAddress(
          slots.address + (2 * _uint64ByteSize),
        ),
      );
      if (ok == 0) {
        return null;
      }
      final int available = slots[0];
      final int total = slots[1];
      if (total <= 0) {
        return null;
      }
      return (
        totalBytes: total,
        availableBytes:
            available < 0 ? 0 : (available > total ? total : available),
      );
    } finally {
      localFree(rawBuf);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[HostDiskProbe] GetDiskFreeSpaceExW failed: $err\n$stackTrace',
    );
    return null;
  }
}

/// Probes total and available disk space in bytes on POSIX hosts using `df -Pk`.
Future<({int totalBytes, int availableBytes})?> probePosixDiskSpaceBytesImpl({
  String? targetPath,
}) async {
  if (Platform.isWindows) {
    return null;
  }
  final String resolvedPath =
      (targetPath != null && targetPath.trim().isNotEmpty)
          ? targetPath.trim()
          : Directory.current.path;
  try {
    final ProcessResult res = await Process.run(
      _kDfExecutable,
      <String>[_kDfPosixKibibytesFlag, _kDfEndOfOptionsFlag, resolvedPath],
    );
    if (res.exitCode != 0) {
      debugPrint(
        '[HostDiskProbe] df $_kDfPosixKibibytesFlag ($resolvedPath) exited with ${res.exitCode}',
      );
      return null;
    }
    return parseDfPkOutput(res.stdout as String);
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[HostDiskProbe] df $_kDfPosixKibibytesFlag ($resolvedPath) failed: $err\n$stackTrace',
    );
    return null;
  }
}
