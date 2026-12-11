import 'dart:convert';
import 'dart:ffi';

import 'package:flutter/foundation.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../platform/platform_detector.dart';
import 'flm_native_library.dart';

const String _probeHardwareSymbol = NativeFfiConstants.symbolProbeHardware;
const String _lastHardwareProbePtrSymbol =
    NativeFfiConstants.symbolLastHardwareProbePtr;
const String _dispatchKeyActionSymbol =
    NativeFfiConstants.symbolDispatchKeyAction;
const String _lastKeyActionPtrSymbol =
    NativeFfiConstants.symbolLastKeyActionPtr;
const String _lastDomainRpcPtrSymbol =
    NativeFfiConstants.symbolLastDomainRpcPtr;
const String _lastStateBundleBytesPtrSymbol =
    NativeFfiConstants.symbolLastStateBundleBytesPtr;
const int _kBytesPerMib = 1024 * 1024;
const int _kIosRamCeilingMib = 6144;
const int _kResidentVramThresholdMib = 8192;
const int _kResidentRamThresholdMib = 12288;
const int _kMinProbedVramClampMib = 1024;
const int _kMaxProbedVramClampMib = 65536;
const String _kPresetResident = 'edge0-8b-q4';
const String _kPresetStreaming = 'edge0-8b-streaming';
const String _kTierResident = 'class_r_resident';
const String _kTierStreaming = 'class_s_streaming';
const String _kDefaultVulkanAcceleratorLabel = 'GPU / CPU';
const String _kCpuNoVulkanAcceleratorLabel = 'CPU (No Vulkan driver)';
const String _kDefaultHostCpuLabel = 'Host CPU';

typedef _LastPtrC = Pointer<Uint8> Function();
typedef _LastPtrDart = Pointer<Uint8> Function();
typedef _ProbeHardwareC = Size Function();
typedef _ProbeHardwareDart = int Function();
typedef _DispatchPayloadC = IntPtr Function(
  Pointer<Uint8> ptr,
  Size len,
);
typedef _DispatchPayloadDart = int Function(
  Pointer<Uint8> ptr,
  int len,
);
typedef _ExportStateBundleBytesC = IntPtr Function(
  Int32 trajectoryDays,
  Uint8 includeAttachments,
  Uint8 includeBoxVfs,
  Uint8 includeSecrets,
);
typedef _ExportStateBundleBytesDart = int Function(
  int trajectoryDays,
  int includeAttachments,
  int includeBoxVfs,
  int includeSecrets,
);
typedef _ImportStateBundleBytesC = IntPtr Function(
  Pointer<Uint8> bytesPtr,
  Size bytesLen,
  Uint8 replaceAll,
);
typedef _ImportStateBundleBytesDart = int Function(
  Pointer<Uint8> bytesPtr,
  int bytesLen,
  int replaceAll,
);
typedef _MallocDart = Pointer<Uint8> Function(int size);
typedef _FreeDart = void Function(Pointer<Uint8> ptr);

_ProbeHardwareDart? _probeHardwareFn;
_LastPtrDart? _lastHardwareProbePtrFn;
_DispatchPayloadDart? _dispatchKeyActionFn;
_LastPtrDart? _lastKeyActionPtrFn;
_LastPtrDart? _lastDomainRpcPtrFn;
_LastPtrDart? _lastStateBundleBytesPtrFn;
_ExportStateBundleBytesDart? _exportStateBundleBytesFn;
_ImportStateBundleBytesDart? _importStateBundleBytesFn;
final Map<String, _DispatchPayloadDart> _domainDispatchFns =
    <String, _DispatchPayloadDart>{};
_MallocDart? _mallocFn;
_FreeDart? _freeFn;
ExternalLibrary? _resolvedExternalLibrary;
bool _lookupAttempted = false;

void _tryLookupDomainSymbols(DynamicLibrary dylib) {
  try {
    _lastDomainRpcPtrFn = dylib
        .lookup<NativeFunction<_LastPtrC>>(_lastDomainRpcPtrSymbol)
        .asFunction<_LastPtrDart>();
    _lastStateBundleBytesPtrFn = dylib
        .lookup<NativeFunction<_LastPtrC>>(_lastStateBundleBytesPtrSymbol)
        .asFunction<_LastPtrDart>();
    _exportStateBundleBytesFn = dylib
        .lookup<NativeFunction<_ExportStateBundleBytesC>>(
          NativeFfiConstants.symbolExportStateBundleBytes,
        )
        .asFunction<_ExportStateBundleBytesDart>();
    _importStateBundleBytesFn = dylib
        .lookup<NativeFunction<_ImportStateBundleBytesC>>(
          NativeFfiConstants.symbolImportStateBundleBytes,
        )
        .asFunction<_ImportStateBundleBytesDart>();
    const List<String> domainSymbols = <String>[
      NativeFfiConstants.symbolSlashDispatch,
      NativeFfiConstants.symbolBenchmarkDispatch,
      NativeFfiConstants.symbolCatalogueDispatch,
      NativeFfiConstants.symbolConversationDispatch,
      NativeFfiConstants.symbolTurnControlDispatch,
      NativeFfiConstants.symbolDiagnosticsDispatch,
      NativeFfiConstants.symbolDeviceBridgeDispatch,
      NativeFfiConstants.symbolPersonalAssistantDispatch,
      NativeFfiConstants.symbolWorkspaceInspectDispatch,
      NativeFfiConstants.symbolStateBundleDispatch,
      NativeFfiConstants.symbolStorageDispatch,
      NativeFfiConstants.symbolTrainingDispatch,
      NativeFfiConstants.symbolEmbeddedServerDispatch,
    ];
    for (final String sym in domainSymbols) {
      _domainDispatchFns[sym] = dylib
          .lookup<NativeFunction<_DispatchPayloadC>>(sym)
          .asFunction<_DispatchPayloadDart>();
    }
  } catch (err, stackTrace) {
    debugPrint(
      '[DynamicLibraryChatRuntime] Optional domain RPC symbols note: $err\n$stackTrace',
    );
  }
}

bool _tryAssignSymbols(DynamicLibrary dylib) {
  try {
    _probeHardwareFn = dylib
        .lookup<NativeFunction<_ProbeHardwareC>>(_probeHardwareSymbol)
        .asFunction<_ProbeHardwareDart>();
    _lastHardwareProbePtrFn = dylib
        .lookup<NativeFunction<_LastPtrC>>(_lastHardwareProbePtrSymbol)
        .asFunction<_LastPtrDart>();
    try {
      _dispatchKeyActionFn = dylib
          .lookup<NativeFunction<_DispatchPayloadC>>(_dispatchKeyActionSymbol)
          .asFunction<_DispatchPayloadDart>();
      _lastKeyActionPtrFn = dylib
          .lookup<NativeFunction<_LastPtrC>>(_lastKeyActionPtrSymbol)
          .asFunction<_LastPtrDart>();
      _mallocFn = FlmNativeLibrary.instance.malloc;
      _freeFn = FlmNativeLibrary.instance.free;
    } catch (keyActionErr, stackTrace) {
      debugPrint(
        '[DynamicLibraryChatRuntime] Optional keybinding symbols not present in dynamic library: $keyActionErr\n$stackTrace',
      );
    }
    _tryLookupDomainSymbols(dylib);
    return true;
  } catch (err, stackTrace) {
    debugPrint(
      'DynamicLibrary symbol lookup for the hardware probe failed: $err\n$stackTrace',
    );
    return false;
  }
}

/// Service encapsulating `dart:ffi` [DynamicLibrary] loading (`LIBFLM_FFI_PATH`
/// and `CARGO_TARGET_DIR` overrides) and the C-ABI entry points of `libflm_ffi`.
class DynamicLibraryChatRuntimeService {
  DynamicLibraryChatRuntimeService._();

  /// Singleton runtime service backing native FFI library resolution.
  static final DynamicLibraryChatRuntimeService instance =
      DynamicLibraryChatRuntimeService._();

  /// Builds the ordered list of candidate library paths for [fileName].
  @visibleForTesting
  List<String> buildCandidatePaths(
    String fileName, {
    String? cargoTargetDir,
    String? explicitLibraryPath,
  }) {
    return FlmNativeLibrary.instance.buildCandidatePaths(
      fileName,
      cargoTargetDir: cargoTargetDir,
      explicitLibraryPath: explicitLibraryPath,
    );
  }

  /// Resolves the native `flm_ffi` [ExternalLibrary] across explicit overrides, app bundles, and target paths.
  ///
  /// In release builds (`[S-02]`), fails closed by delegating to
  /// [FlmNativeLibrary.resolveExternalLibrary] rather than returning `null`
  /// (which would fall through into FRB's untrusted default loader), even if
  /// an earlier [probeHardware] call already latched `_lookupAttempted`.
  ExternalLibrary? resolveExternalLibrary({bool isReleaseMode = kReleaseMode}) {
    if (isReleaseMode) {
      final ExternalLibrary lib =
          FlmNativeLibrary.instance.resolveExternalLibrary(isReleaseMode: true);
      _ensureLookedUp();
      return _resolvedExternalLibrary ?? lib;
    }
    _ensureLookedUp();
    return _resolvedExternalLibrary;
  }

  /// Whether the native C-ABI hardware probe symbols (`flm_ffi_probe_hardware` and
  /// `flm_ffi_last_hardware_probe_ptr`) are bound.
  bool get hasBoundSymbols {
    _ensureLookedUp();
    return _probeHardwareFn != null && _lastHardwareProbePtrFn != null;
  }

  /// Whether `_ensureLookedUp()` has been invoked since initialization or [resetForTesting].
  @visibleForTesting
  bool get debugLookupAttempted => _lookupAttempted;

  /// Queries native `flm_ffi_probe_hardware` directly without falling back to [_probeHostOsHardware].
  ///
  /// Returns `null` when native symbols are unbound or report no measured memory, preventing
  /// mutual recursion with [DefaultPlatformDetector] / `tryGetDeviceTelemetry` (`D-06`).
  HardwareProbeResult? tryProbeHardwareNativeOnly() {
    _ensureLookedUp();
    final _ProbeHardwareDart? probeFn = _probeHardwareFn;
    final _LastPtrDart? ptrFn = _lastHardwareProbePtrFn;
    if (probeFn == null || ptrFn == null) {
      return null;
    }
    final int len = probeFn();
    if (len <= 0) {
      return null;
    }
    final Pointer<Uint8> ptr = ptrFn();
    final String jsonStr = utf8.decode(ptr.asTypedList(len));
    try {
      final Object? decoded = jsonDecode(jsonStr);
      if (decoded is Map<String, dynamic>) {
        final HardwareProbeResult parsed =
            HardwareProbeResult.fromJson(decoded);
        if (parsed.totalRamMib > 0 || parsed.availableRamMib > 0) {
          return parsed;
        }
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[DynamicLibraryChatRuntime] Failed to decode hardware probe JSON: $err\n$stackTrace',
      );
    }
    return null;
  }

  /// Probes host hardware via native FFI or real OS telemetry (`L84.I.2`, `L125.D.1`, `L177.D.1`).
  HardwareProbeResult probeHardware({PlatformDetector? detector}) {
    if (detector == null) {
      final HardwareProbeResult? nativeProbe = tryProbeHardwareNativeOnly();
      if (nativeProbe != null) {
        return nativeProbe;
      }
    } else {
      _ensureLookedUp();
    }
    return _probeHostOsHardware(detector: detector);
  }

  /// Whether native hardware probe C-ABI symbols are bound.
  bool get hasBoundHardwareSymbols {
    _ensureLookedUp();
    return _probeHardwareFn != null && _lastHardwareProbePtrFn != null;
  }

  /// Whether native keybinding C-ABI symbols (`flm_ffi_dispatch_key_action` and `flm_ffi_last_key_action_ptr`) are bound.
  bool get hasBoundKeyActionSymbols {
    _ensureLookedUp();
    return _dispatchKeyActionFn != null &&
        _lastKeyActionPtrFn != null &&
        _mallocFn != null &&
        _freeFn != null;
  }

  /// Whether native domain RPC C-ABI symbols are bound.
  bool get hasBoundDomainRpcSymbols {
    _ensureLookedUp();
    return (_lastDomainRpcPtrFn != null && _domainDispatchFns.isNotEmpty) ||
        hasBoundKeyActionSymbols;
  }

  String _invokePayloadFn(
    _DispatchPayloadDart dispatchFn,
    _LastPtrDart lastPtrFn,
    String payloadText,
  ) {
    final _MallocDart? mallocFn = _mallocFn;
    final _FreeDart? freeFn = _freeFn;
    if (mallocFn == null || freeFn == null) {
      throw StateError('Native memory allocators are not bound in libflm_ffi.');
    }
    final Uint8List reqBytes = utf8.encode(payloadText);
    final Pointer<Uint8> buf = mallocFn(reqBytes.length + 1);
    try {
      buf.asTypedList(reqBytes.length).setAll(0, reqBytes);
      buf[reqBytes.length] = 0;
      final int signedLen = dispatchFn(buf, reqBytes.length);
      final int byteLen = signedLen.abs();
      final String payload = byteLen > 0
          ? utf8.decode(
              lastPtrFn().asTypedList(byteLen),
              allowMalformed: true,
            )
          : '';
      if (signedLen < 0) {
        throw StateError(payload);
      }
      return payload;
    } finally {
      freeFn(buf);
    }
  }

  /// Dispatches a canonical key action via native C-ABI (`flm_ffi_dispatch_key_action`).
  String dispatchKeyAction(String actionId) {
    _ensureLookedUp();
    final _DispatchPayloadDart? dispatchFn = _dispatchKeyActionFn;
    final _LastPtrDart? lastPtrFn = _lastKeyActionPtrFn;
    if (dispatchFn == null || lastPtrFn == null) {
      throw StateError(
        'Native flm_ffi_dispatch_key_action symbol is not bound in libflm_ffi.',
      );
    }
    return _invokePayloadFn(dispatchFn, lastPtrFn, actionId);
  }

  String _dispatchDomainSymbol(
    String symbolName,
    String payload,
  ) {
    _ensureLookedUp();
    final _DispatchPayloadDart? domainFn = _domainDispatchFns[symbolName];
    final _LastPtrDart? domainPtrFn = _lastDomainRpcPtrFn;
    if (domainFn != null && domainPtrFn != null) {
      return _invokePayloadFn(domainFn, domainPtrFn, payload);
    }
    throw StateError('Native $symbolName symbol is not bound in libflm_ffi.');
  }

  /// Dispatches a slash command payload to `flm_ffi_slash_dispatch` (`L168.A.2`).
  String dispatchSlashRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolSlashDispatch,
        payload,
      );

  /// Dispatches a benchmark payload to `flm_ffi_benchmark_dispatch` (`L168.A.2`).
  String dispatchBenchmarkRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolBenchmarkDispatch,
        payload,
      );

  /// Dispatches a catalogue payload to `flm_ffi_catalogue_dispatch` (`L168.A.2`).
  String dispatchCatalogueRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolCatalogueDispatch,
        payload,
      );

  /// Dispatches a conversation payload to `flm_ffi_conversation_dispatch` (`L168.A.2`).
  String dispatchConversationRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolConversationDispatch,
        payload,
      );

  /// Dispatches a turn-control payload to `flm_ffi_turn_control_dispatch` (`L168.A.2`).
  String dispatchTurnControlRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolTurnControlDispatch,
        payload,
      );

  /// Dispatches a diagnostics payload to `flm_ffi_diagnostics_dispatch` (`L168.A.2`).
  String dispatchDiagnosticsRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolDiagnosticsDispatch,
        payload,
      );

  /// Dispatches a host device bridge payload to `flm_ffi_device_bridge_dispatch` (`L168.A.2`).
  String dispatchDeviceBridgeRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolDeviceBridgeDispatch,
        payload,
      );

  /// Dispatches a personal assistant payload to `flm_ffi_personal_assistant_dispatch` (`L168.A.2`).
  String dispatchPersonalAssistantRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolPersonalAssistantDispatch,
        payload,
      );

  /// Dispatches a workspace inspect payload to `flm_ffi_workspace_inspect_dispatch` (`L168.A.2`).
  String dispatchWorkspaceInspectRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolWorkspaceInspectDispatch,
        payload,
      );

  /// Dispatches a state bundle payload to `flm_ffi_state_bundle_dispatch` (`L168.A.2`).
  String dispatchStateBundleRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolStateBundleDispatch,
        payload,
      );

  /// Dispatches a storage analyzer payload to `flm_ffi_storage_dispatch` (`L168.A.2`).
  String dispatchStorageRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolStorageDispatch,
        payload,
      );

  /// Dispatches a training studio / `LoRA` payload to `flm_ffi_training_dispatch` (`L168.A.2`).
  String dispatchTrainingRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolTrainingDispatch,
        payload,
      );

  /// Dispatches an embedded server payload to `flm_ffi_embedded_server_dispatch` (`L168.A.2`).
  String dispatchEmbeddedServerRpc(String payload) => _dispatchDomainSymbol(
        NativeFfiConstants.symbolEmbeddedServerDispatch,
        payload,
      );

  /// Exports `.flmstate` archive bytes directly via `flm_ffi_export_state_bundle_bytes` (`L168.A.2`).
  Uint8List exportStateBundleBytes({
    int? trajectoryDays,
    required bool includeAttachments,
    required bool includeBoxVfsWorkspace,
    required bool includeSecrets,
  }) {
    _ensureLookedUp();
    final _ExportStateBundleBytesDart? exportFn = _exportStateBundleBytesFn;
    final _LastPtrDart? bytesPtrFn = _lastStateBundleBytesPtrFn;
    final _LastPtrDart? errPtrFn = _lastDomainRpcPtrFn;
    if (exportFn != null && bytesPtrFn != null) {
      final int signedLen = exportFn(
        trajectoryDays ?? 0,
        includeAttachments ? 1 : 0,
        includeBoxVfsWorkspace ? 1 : 0,
        includeSecrets ? 1 : 0,
      );
      if (signedLen < 0) {
        final int errLen = signedLen.abs();
        final String errMsg = (errPtrFn != null && errLen > 0)
            ? utf8.decode(errPtrFn().asTypedList(errLen), allowMalformed: true)
            : 'flm_ffi_export_state_bundle_bytes failed';
        throw StateError(errMsg);
      }
      if (signedLen == 0) {
        return Uint8List(0);
      }
      return Uint8List.fromList(bytesPtrFn().asTypedList(signedLen));
    }
    final String rawJson = dispatchStateBundleRpc(
      jsonEncode(<String, Object?>{
        'op': 'export',
        'options': <String, Object?>{
          'trajectory_days': trajectoryDays,
          'include_attachments': includeAttachments,
          'include_box_vfs_workspace': includeBoxVfsWorkspace,
          'include_secrets': includeSecrets,
        },
      }),
    );
    final Map<String, dynamic> decoded =
        jsonDecode(rawJson) as Map<String, dynamic>;
    final List<int> rawBytes =
        (decoded['bytes'] as List<dynamic>? ?? const <dynamic>[])
            .map((Object? b) => (b as num).toInt())
            .toList(growable: false);
    return Uint8List.fromList(rawBytes);
  }

  /// Imports `.flmstate` archive bytes directly via `flm_ffi_import_state_bundle_bytes` (`L168.A.2`).
  String importStateBundleBytes({
    required List<int> bytes,
    required bool replaceAll,
  }) {
    _ensureLookedUp();
    final _ImportStateBundleBytesDart? importFn = _importStateBundleBytesFn;
    final _LastPtrDart? rpcPtrFn = _lastDomainRpcPtrFn;
    final _MallocDart? mallocFn = _mallocFn;
    final _FreeDart? freeFn = _freeFn;
    if (importFn != null &&
        rpcPtrFn != null &&
        mallocFn != null &&
        freeFn != null) {
      final Pointer<Uint8> buf = mallocFn(bytes.length + 1);
      try {
        buf.asTypedList(bytes.length).setAll(0, bytes);
        final int signedLen = importFn(buf, bytes.length, replaceAll ? 1 : 0);
        final int byteLen = signedLen.abs();
        final String payload = byteLen > 0
            ? utf8.decode(rpcPtrFn().asTypedList(byteLen), allowMalformed: true)
            : '';
        if (signedLen < 0) {
          throw StateError(payload);
        }
        return payload;
      } finally {
        freeFn(buf);
      }
    }
    return dispatchStateBundleRpc(
      jsonEncode(<String, Object?>{
        'op': 'import',
        'bytes': bytes,
        'policy': replaceAll ? 'ReplaceAll' : 'MergeKeepNewer',
      }),
    );
  }

  /// Simulates an environment where native `libflm_ffi` symbols are unavailable (e.g. pure Remote-Server / Web).
  @visibleForTesting
  void debugSimulateNoNativeLibraryForTesting() {
    resetForTesting();
    _lookupAttempted = true;
  }

  /// Simulates bound native hardware probe symbols whose `flm_ffi_probe_hardware` returns `0` bytes.
  @visibleForTesting
  void debugSimulateZeroRamNativeHardwareProbeForTesting() {
    resetForTesting();
    _lookupAttempted = true;
    _probeHardwareFn = () => 0;
    _lastHardwareProbePtrFn = () => Pointer<Uint8>.fromAddress(0);
  }

  /// Resets cached lookup state for testing.
  @visibleForTesting
  void resetForTesting() {
    _lookupAttempted = false;
    _probeHardwareFn = null;
    _lastHardwareProbePtrFn = null;
    _dispatchKeyActionFn = null;
    _lastKeyActionPtrFn = null;
    _lastDomainRpcPtrFn = null;
    _lastStateBundleBytesPtrFn = null;
    _exportStateBundleBytesFn = null;
    _importStateBundleBytesFn = null;
    _domainDispatchFns.clear();
    _mallocFn = null;
    _freeFn = null;
    _resolvedExternalLibrary = null;
    FlmNativeLibrary.instance.resetForTesting();
  }
}

/// Returns the singleton [DynamicLibraryChatRuntimeService] instance.
DynamicLibraryChatRuntimeService createDefaultChatRuntimeService() =>
    DynamicLibraryChatRuntimeService.instance;

void _ensureLookedUp() {
  if (_lookupAttempted) {
    return;
  }
  _lookupAttempted = true;

  try {
    final DynamicLibrary dylib = FlmNativeLibrary.instance.dynamicLibrary;
    _resolvedExternalLibrary = FlmNativeLibrary.instance.externalLibrary;
    _tryAssignSymbols(dylib);
  } catch (err, stackTrace) {
    debugPrint(
      '[DynamicLibraryChatRuntime] FlmNativeLibrary resolution note: $err\n$stackTrace',
    );
    _probeHardwareFn = null;
    _lastHardwareProbePtrFn = null;
    _dispatchKeyActionFn = null;
    _lastKeyActionPtrFn = null;
    _lastDomainRpcPtrFn = null;
    _lastStateBundleBytesPtrFn = null;
    _exportStateBundleBytesFn = null;
    _importStateBundleBytesFn = null;
    _domainDispatchFns.clear();
    _mallocFn = null;
    _freeFn = null;
    _resolvedExternalLibrary = null;
  }
}

/// Hardware probe result representing host GPU/NPU memory and tier classification (`L84.I.2`, `L125.D.1`).
class HardwareProbeResult {
  final String gpuOrNpuName;
  final int availableVramMib;
  final int availableRamMib;
  final int? _totalRamMib;
  final String recommendedModelPreset;
  final String hardwareTier;
  final bool isIosRam6GbCeiling;

  const HardwareProbeResult({
    required this.gpuOrNpuName,
    required this.availableVramMib,
    required this.availableRamMib,
    required this.recommendedModelPreset,
    required this.hardwareTier,
    int? totalRamMib,
    this.isIosRam6GbCeiling = false,
  }) : _totalRamMib = totalRamMib;

  /// Total physical RAM in MiB (`totalRamMb`).
  int get totalRamMib => _totalRamMib ?? availableRamMib;

  /// Total physical RAM in MiB (`totalRamMb`).
  int get totalRamMb => totalRamMib;

  /// Available physical RAM in MiB (`availableRamMb`).
  int get availableRamMb => availableRamMib;

  bool get isResident =>
      hardwareTier == _kTierResident ||
      recommendedModelPreset == _kPresetResident;

  factory HardwareProbeResult.fromJson(Map<String, dynamic> json) {
    final int availVram = (json['available_vram_mib'] as num?)?.toInt() ?? 0;
    final int availRam = (json['available_ram_mib'] as num?)?.toInt() ?? 0;
    final int totalRam = (json['total_ram_mib'] as num?)?.toInt() ?? availRam;
    final bool isResident = availVram >= _kResidentVramThresholdMib ||
        availRam >= _kResidentRamThresholdMib;
    final String rawGpuName =
        (json['gpu_or_npu_name'] as String?)?.trim() ?? '';
    final String resolvedGpuName = rawGpuName.isNotEmpty
        ? rawGpuName
        : (availVram > 0
            ? _kDefaultVulkanAcceleratorLabel
            : _kCpuNoVulkanAcceleratorLabel);
    final String rawPreset =
        (json['recommended_model_preset'] as String?)?.trim() ?? '';
    final String rawTier = (json['hardware_tier'] as String?)?.trim() ?? '';
    return HardwareProbeResult(
      gpuOrNpuName: resolvedGpuName,
      availableVramMib: availVram,
      availableRamMib: availRam,
      totalRamMib: totalRam,
      recommendedModelPreset: rawPreset.isNotEmpty
          ? rawPreset
          : (isResident ? _kPresetResident : _kPresetStreaming),
      hardwareTier: rawTier.isNotEmpty
          ? rawTier
          : (isResident ? _kTierResident : _kTierStreaming),
      isIosRam6GbCeiling: json['is_ios_ram_6gb_ceiling'] as bool? ?? false,
    );
  }
}

HardwareProbeResult _probeHostOsHardware({PlatformDetector? detector}) {
  final PlatformDetector resolvedDetector =
      detector ?? const DefaultPlatformDetector();
  final Map<String, dynamic> info = resolvedDetector.getDeviceInfo();
  final int totalRamMib = resolvedDetector is DefaultPlatformDetector
      ? resolvedDetector.totalRamMb
      : (resolvedDetector.getDeviceMemoryBytes() ~/ _kBytesPerMib);
  final int availableRamMib = resolvedDetector is DefaultPlatformDetector
      ? resolvedDetector.availableRamMb
      : ((totalRamMib * 3) ~/ 4);
  final Map<String, dynamic>? gpuMap = info['gpu'] as Map<String, dynamic>?;
  final bool hasVulkan = (gpuMap?['has_vulkan'] as bool?) ??
      (resolvedDetector.checkVulkanSupport() == VulkanSupportStatus.supported);
  final int availableVramMib = hasVulkan
      ? (availableRamMib ~/ 2)
          .clamp(_kMinProbedVramClampMib, _kMaxProbedVramClampMib)
      : 0;
  final bool isResidentTier = availableVramMib >= _kResidentVramThresholdMib ||
      availableRamMib >= _kResidentRamThresholdMib;
  final String cpuName = info['cpu'] as String? ?? _kDefaultHostCpuLabel;
  final String gpuName = gpuMap?['name'] as String? ??
      (hasVulkan
          ? _kDefaultVulkanAcceleratorLabel
          : _kCpuNoVulkanAcceleratorLabel);
  final String acceleratorLabel =
      cpuName != _kDefaultHostCpuLabel ? '$gpuName ($cpuName)' : gpuName;

  return HardwareProbeResult(
    gpuOrNpuName: acceleratorLabel,
    availableVramMib: availableVramMib,
    availableRamMib: availableRamMib,
    totalRamMib: totalRamMib,
    recommendedModelPreset:
        isResidentTier ? _kPresetResident : _kPresetStreaming,
    hardwareTier: isResidentTier ? _kTierResident : _kTierStreaming,
    isIosRam6GbCeiling: resolvedDetector is DefaultPlatformDetector
        ? resolvedDetector.isIosRam6GbCeiling
        : (resolvedDetector.currentPlatform == TargetPlatformType.ios &&
            totalRamMib <= _kIosRamCeilingMib),
  );
}

/// Unified FFI facade for hardware telemetry (`L125.D.1`).
class FrbChatEventFfi {
  const FrbChatEventFfi._();

  /// Probes host hardware capabilities via FFI or OS telemetry.
  static HardwareProbeResult probeHardware({PlatformDetector? detector}) =>
      DynamicLibraryChatRuntimeService.instance.probeHardware(
        detector: detector,
      );
}

/// Resolves the native `flm_ffi` [ExternalLibrary], failing closed in release builds (`[S-02]`).
ExternalLibrary? resolveNativeFlmFfiExternalLibrary({
  bool isReleaseMode = kReleaseMode,
}) =>
    DynamicLibraryChatRuntimeService.instance.resolveExternalLibrary(
      isReleaseMode: isReleaseMode,
    );

/// Probes host hardware via native FFI or falls back to system heuristics (`L84.I.2`).
HardwareProbeResult flmFfiProbeHardware() =>
    DynamicLibraryChatRuntimeService.instance.probeHardware();
