import 'host_wire_map.dart';

export 'host_personal_context_models.dart';
export 'host_vision_ocr_models.dart';
export 'host_wire_map.dart';

typedef _HostWireMap = HostWireMap;

/// Represents host device hardware, platform, display, and system environment info (`L73.B.1`).
class HostDeviceInfo {
  /// Operating system family (`android`, `ios`, `macos`, `linux`, `windows`).
  final String osFamily;

  /// Operating system version string.
  final String osVersion;

  /// Optional Android API level (e.g. 35).
  final int? apiLevel;

  /// Optional iOS systemVersion or general system version.
  final String? systemVersion;

  /// Commercial device model identifier.
  final String deviceModel;

  /// Device hardware manufacturer.
  final String manufacturer;

  /// Target CPU architecture.
  final String cpuArch;

  /// Number of logical CPU cores.
  final int cpuCores;

  /// Optional number of physical CPU cores.
  final int? physicalCores;

  /// Primary GPU or NPU adapter name.
  final String? gpuNpuAdapter;

  /// GPU driver vendor and version string.
  final String? gpuDriverInfo;

  /// Total physical RAM installed on host in bytes.
  final int totalRamBytes;

  /// Optional virtual swap capacity ceiling in bytes.
  final int? swapCeilingBytes;

  /// Physical display resolution width in pixels.
  final int? displayWidthPx;

  /// Physical display resolution height in pixels.
  final int? displayHeightPx;

  /// Display density in dots per inch.
  final double? displayDpi;

  /// Display refresh rate in Hertz.
  final double? displayRefreshRateHz;

  /// User system locale (e.g. `en_US`).
  final String locale;

  /// IANA timezone identifier (e.g. `Europe/Zurich`).
  final String timezone;

  /// Application package version string.
  final String appVersion;

  /// Application build number.
  final String appBuildNumber;

  /// Wire keys.
  static const String osFamilyKey = 'os_family', osVersionKey = 'os_version';
  static const String apiLevelKey = 'api_level',
      androidApiLevelKey = 'android_api_level';
  static const String systemVersionKey = 'system_version',
      iosSystemVersionKey = 'ios_system_version';
  static const String deviceModelKey = 'device_model',
      manufacturerKey = 'manufacturer';
  static const String cpuArchKey = 'cpu_arch',
      cpuArchitectureKey = 'cpu_architecture';
  static const String cpuCoresKey = 'cpu_cores',
      physicalCoresKey = 'physical_cores';
  static const String gpuNpuAdapterKey = 'gpu_npu_adapter',
      gpuDriverInfoKey = 'gpu_driver_info';
  static const String totalRamBytesKey = 'total_ram_bytes',
      totalPhysicalRamBytesKey = 'total_physical_ram_bytes';
  static const String swapCeilingBytesKey = 'swap_ceiling_bytes';
  static const String displayWidthPxKey = 'display_width_px',
      displayHeightPxKey = 'display_height_px';
  static const String displayDpiKey = 'display_dpi',
      displayRefreshRateHzKey = 'display_refresh_rate_hz';
  static const String localeKey = 'locale', systemLocaleKey = 'system_locale';
  static const String timezoneKey = 'timezone',
      ianaTimezoneKey = 'iana_timezone';
  static const String appVersionKey = 'app_version',
      appBuildKey = 'app_build',
      appBuildNumberKey = 'app_build_number';

  /// Creates a [HostDeviceInfo].
  const HostDeviceInfo({
    required this.osFamily,
    required this.osVersion,
    this.apiLevel,
    this.systemVersion,
    required this.deviceModel,
    required this.manufacturer,
    required this.cpuArch,
    required this.cpuCores,
    this.physicalCores,
    this.gpuNpuAdapter,
    this.gpuDriverInfo,
    required this.totalRamBytes,
    this.swapCeilingBytes,
    this.displayWidthPx,
    this.displayHeightPx,
    this.displayDpi,
    this.displayRefreshRateHz,
    required this.locale,
    required this.timezone,
    required this.appVersion,
    required this.appBuildNumber,
  });

  /// Serializes to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        osFamilyKey: osFamily,
        osVersionKey: osVersion,
        apiLevelKey: apiLevel,
        systemVersionKey: systemVersion,
        deviceModelKey: deviceModel,
        manufacturerKey: manufacturer,
        cpuArchKey: cpuArch,
        cpuCoresKey: cpuCores,
        physicalCoresKey: physicalCores,
        gpuNpuAdapterKey: gpuNpuAdapter,
        gpuDriverInfoKey: gpuDriverInfo,
        totalRamBytesKey: totalRamBytes,
        swapCeilingBytesKey: swapCeilingBytes,
        displayWidthPxKey: displayWidthPx,
        displayHeightPxKey: displayHeightPx,
        displayDpiKey: displayDpi,
        displayRefreshRateHzKey: displayRefreshRateHz,
        localeKey: locale,
        timezoneKey: timezone,
        appVersionKey: appVersion,
        appBuildNumberKey: appBuildNumber,
      };

  /// Deserializes a [HostDeviceInfo] from a platform channel map.
  factory HostDeviceInfo.fromMap(Map<Object?, Object?> map) {
    final _HostWireMap wire = _HostWireMap('HostDeviceInfo', map);
    final String osFamily = map.containsKey(osFamilyKey)
        ? wire.requireString(osFamilyKey)
        : (map.containsKey('family')
            ? wire.requireString('family')
            : 'unknown');
    final String osVersion = map.containsKey(osVersionKey)
        ? wire.requireString(osVersionKey)
        : (map.containsKey('os') ? wire.requireString('os') : '1.0');
    final int? apiLevel =
        wire.optionalInt(apiLevelKey) ?? wire.optionalInt(androidApiLevelKey);
    final String? sysVer = wire.optionalString(systemVersionKey) ??
        wire.optionalString(iosSystemVersionKey);
    final String model = map.containsKey(deviceModelKey)
        ? wire.requireString(deviceModelKey)
        : 'Generic Device';
    final String manufacturer = map.containsKey(manufacturerKey)
        ? wire.requireString(manufacturerKey)
        : 'Generic';
    final String cpuArch = map.containsKey(cpuArchKey)
        ? wire.requireString(cpuArchKey)
        : (map.containsKey(cpuArchitectureKey)
            ? wire.requireString(cpuArchitectureKey)
            : (map.containsKey('arch')
                ? wire.requireString('arch')
                : 'unknown'));
    final int cpuCores = map.containsKey(cpuCoresKey)
        ? wire.requireInt(cpuCoresKey)
        : (map.containsKey('num_cpus') ? wire.requireInt('num_cpus') : 1);
    final int totalRam = map.containsKey(totalRamBytesKey)
        ? wire.requireInt(totalRamBytesKey)
        : (map.containsKey(totalPhysicalRamBytesKey)
            ? wire.requireInt(totalPhysicalRamBytesKey)
            : 0);
    final String locale = map.containsKey(localeKey)
        ? wire.requireString(localeKey)
        : (map.containsKey(systemLocaleKey)
            ? wire.requireString(systemLocaleKey)
            : 'en_US');
    final String timezone = map.containsKey(timezoneKey)
        ? wire.requireString(timezoneKey)
        : (map.containsKey(ianaTimezoneKey)
            ? wire.requireString(ianaTimezoneKey)
            : 'UTC');
    final String appVersion = map.containsKey(appVersionKey)
        ? wire.requireString(appVersionKey)
        : '0.1.0';
    final String appBuild = wire.optionalString(appBuildKey) ??
        wire.optionalString(appBuildNumberKey) ??
        '1';

    return HostDeviceInfo(
      osFamily: osFamily,
      osVersion: osVersion,
      apiLevel: apiLevel,
      systemVersion: sysVer,
      deviceModel: model,
      manufacturer: manufacturer,
      cpuArch: cpuArch,
      cpuCores: cpuCores,
      physicalCores: wire.optionalInt(physicalCoresKey),
      gpuNpuAdapter: wire.optionalString(gpuNpuAdapterKey),
      gpuDriverInfo: wire.optionalString(gpuDriverInfoKey),
      totalRamBytes: totalRam,
      swapCeilingBytes: wire.optionalInt(swapCeilingBytesKey),
      displayWidthPx: wire.optionalInt(displayWidthPxKey),
      displayHeightPx: wire.optionalInt(displayHeightPxKey),
      displayDpi: wire.optionalDouble(displayDpiKey),
      displayRefreshRateHz: wire.optionalDouble(displayRefreshRateHzKey),
      locale: locale,
      timezone: timezone,
      appVersion: appVersion,
      appBuildNumber: appBuild,
    );
  }
}

/// Represents host battery, thermal, network, and system status telemetry (`L65.4`, `L73.B.1`).
class HostDeviceStatus {
  /// Battery charge percentage (0..100).
  final int batteryLevelPercent;

  /// Whether the device is plugged into external power.
  final bool isCharging;

  /// Strongly-typed charging lifecycle status (`charging`, `discharging`, `full`, `unplugged`).
  final String chargingStatus;

  /// Whether OS low-power / battery-saver mode is active.
  final bool isLowPowerMode;

  /// Battery temperature in degrees Celsius (`°C`).
  final double? batteryTemperatureCelsius;

  /// Instantaneous battery current draw in microamperes (`µA`).
  final int? batteryCurrentMicroamps;

  /// Network connectivity type (`wifi`, `cellular`, `ethernet`, `none`).
  final String networkType;

  /// Whether the active connection is metered by the OS.
  final bool isMeteredConnection;

  /// Free storage space in bytes on the application data volume.
  final int freeStorageBytes;

  /// Total storage capacity in bytes on the application data volume.
  final int? totalStorageBytes;

  /// Free storage space on external/SD storage in bytes.
  final int? externalFreeStorageBytes;

  /// Total storage capacity on external/SD storage in bytes.
  final int? externalTotalStorageBytes;

  /// Optional host thermal pressure tier (`nominal`, `fair`, `serious`, `critical`).
  final String? thermalState;

  /// Process Resident Set Size (RSS) memory in bytes.
  final int? processRssBytes;

  /// Optional available host RAM in bytes.
  final int? availableRamBytes;

  /// Last Android memory trim warning level (e.g. `TRIM_MEMORY_RUNNING_CRITICAL`).
  final String? memoryTrimLevel;

  /// Count of iOS `didReceiveMemoryWarning` signals delivered to the process.
  final int? memoryWarningCount;

  /// Application lifecycle state (`foreground`, `background`, `headless_service`).
  final String? appLifecycleState;

  /// Current audio routing destination (e.g. `builtin_speaker`, `bluetooth_a2dp`).
  final String? audioOutputRoute;

  /// Wire keys of the status fields.
  static const String batteryLevelPercentKey = 'battery_level_percent',
      batteryPercentKey = 'battery_percent';
  static const String isChargingKey = 'is_charging',
      chargingStatusKey = 'charging_status';
  static const String isLowPowerModeKey = 'is_low_power_mode';
  static const String batteryTemperatureCelsiusKey =
          'battery_temperature_celsius',
      batteryTemperatureKey = 'battery_temperature';
  static const String batteryCurrentMicroampsKey = 'battery_current_microamps';
  static const String networkTypeKey = 'network_type';
  static const String isMeteredConnectionKey = 'is_metered_connection',
      isMeteredKey = 'is_metered',
      isMeteredNetworkKey = 'is_metered_network';
  static const String freeStorageBytesKey = 'free_storage_bytes',
      totalStorageBytesKey = 'total_storage_bytes';
  static const String externalFreeStorageBytesKey =
          'external_free_storage_bytes',
      externalTotalStorageBytesKey = 'external_total_storage_bytes';
  static const String thermalStateKey = 'thermal_state',
      processRssBytesKey = 'process_rss_bytes';
  static const String availableRamBytesKey = 'available_ram_bytes';
  static const String memoryTrimLevelKey = 'memory_trim_level',
      lastOnTrimMemoryLevelKey = 'last_on_trim_memory_level';
  static const String memoryWarningCountKey = 'memory_warning_count',
      appLifecycleStateKey = 'app_lifecycle_state';
  static const String audioOutputRouteKey = 'audio_output_route';

  /// Creates a [HostDeviceStatus].
  const HostDeviceStatus({
    required this.batteryLevelPercent,
    required this.isCharging,
    this.chargingStatus = 'unplugged',
    required this.isLowPowerMode,
    this.batteryTemperatureCelsius,
    this.batteryCurrentMicroamps,
    required this.networkType,
    required this.isMeteredConnection,
    required this.freeStorageBytes,
    this.totalStorageBytes,
    this.externalFreeStorageBytes,
    this.externalTotalStorageBytes,
    this.thermalState,
    this.processRssBytes,
    this.availableRamBytes,
    this.memoryTrimLevel,
    this.memoryWarningCount,
    this.appLifecycleState,
    this.audioOutputRoute,
  });

  /// Serializes to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        batteryLevelPercentKey: batteryLevelPercent,
        batteryPercentKey: batteryLevelPercent,
        isChargingKey: isCharging,
        chargingStatusKey: chargingStatus,
        isLowPowerModeKey: isLowPowerMode,
        batteryTemperatureCelsiusKey: batteryTemperatureCelsius,
        batteryCurrentMicroampsKey: batteryCurrentMicroamps,
        networkTypeKey: networkType,
        isMeteredConnectionKey: isMeteredConnection,
        isMeteredKey: isMeteredConnection,
        isMeteredNetworkKey: isMeteredConnection,
        freeStorageBytesKey: freeStorageBytes,
        totalStorageBytesKey: totalStorageBytes,
        externalFreeStorageBytesKey: externalFreeStorageBytes,
        externalTotalStorageBytesKey: externalTotalStorageBytes,
        thermalStateKey: thermalState,
        processRssBytesKey: processRssBytes,
        availableRamBytesKey: availableRamBytes,
        memoryTrimLevelKey: memoryTrimLevel,
        memoryWarningCountKey: memoryWarningCount,
        appLifecycleStateKey: appLifecycleState,
        audioOutputRouteKey: audioOutputRoute,
      };

  /// Deserializes [HostDeviceStatus] from a platform channel map.
  factory HostDeviceStatus.fromMap(Map<Object?, Object?> map) {
    final _HostWireMap wire = _HostWireMap('HostDeviceStatus', map);
    final int battery = map.containsKey(batteryLevelPercentKey)
        ? wire.requireInt(batteryLevelPercentKey)
        : wire.requireInt(batteryPercentKey);
    final bool charging = wire.requireBool(isChargingKey);
    final String chStatus = wire.optionalString(chargingStatusKey) ??
        (charging ? 'charging' : 'unplugged');
    final bool metered = map.containsKey(isMeteredConnectionKey)
        ? wire.requireBool(isMeteredConnectionKey)
        : (map.containsKey(isMeteredNetworkKey)
            ? wire.requireBool(isMeteredNetworkKey)
            : (map.containsKey(isMeteredKey)
                ? wire.requireBool(isMeteredKey)
                : false));
    final bool lowPower = map.containsKey(isLowPowerModeKey)
        ? wire.requireBool(isLowPowerModeKey)
        : (map.containsKey('is_battery_saver_active')
            ? wire.requireBool('is_battery_saver_active')
            : (map.containsKey('low_power_mode')
                ? wire.requireBool('low_power_mode')
                : false));

    return HostDeviceStatus(
      batteryLevelPercent: battery,
      isCharging: charging,
      chargingStatus: chStatus,
      isLowPowerMode: lowPower,
      batteryTemperatureCelsius:
          wire.optionalDouble(batteryTemperatureCelsiusKey) ??
              wire.optionalDouble(batteryTemperatureKey),
      batteryCurrentMicroamps: wire.optionalInt(batteryCurrentMicroampsKey) ??
          wire.optionalInt('instantaneous_current_ua') ??
          wire.optionalInt('battery_current_ua'),
      networkType: wire.requireString(networkTypeKey),
      isMeteredConnection: metered,
      freeStorageBytes: map.containsKey(freeStorageBytesKey)
          ? wire.requireInt(freeStorageBytesKey)
          : (map.containsKey('free_disk_space_bytes')
              ? wire.requireInt('free_disk_space_bytes')
              : (map.containsKey('free_disk_bytes')
                  ? wire.requireInt('free_disk_bytes')
                  : 0)),
      totalStorageBytes: wire.optionalInt(totalStorageBytesKey) ??
          wire.optionalInt('total_disk_space_bytes') ??
          wire.optionalInt('total_disk_bytes'),
      externalFreeStorageBytes: wire.optionalInt(externalFreeStorageBytesKey),
      externalTotalStorageBytes: wire.optionalInt(externalTotalStorageBytesKey),
      thermalState: wire.optionalString(thermalStateKey),
      processRssBytes: wire.optionalInt(processRssBytesKey),
      availableRamBytes: wire.optionalInt(availableRamBytesKey) ??
          wire.optionalInt('available_system_ram_bytes'),
      memoryTrimLevel: wire.optionalString(memoryTrimLevelKey) ??
          wire.optionalString(lastOnTrimMemoryLevelKey),
      memoryWarningCount: wire.optionalInt(memoryWarningCountKey),
      appLifecycleState: wire.optionalString(appLifecycleStateKey),
      audioOutputRoute: wire.optionalString(audioOutputRouteKey),
    );
  }
}

/// Why a [FlutterHostDeviceBridge] call could not produce a value.
enum HostBridgeUnavailableReason {
  /// No native implementation of the host device channel is registered on this platform.
  missingPlugin('no host device bridge plugin registered on this platform'),

  /// The native side answered the method with `null` instead of a payload.
  nullResponse('host device bridge returned null');

  const HostBridgeUnavailableReason(this.description);

  /// Human-readable explanation for logs and UI.
  final String description;
}

/// Outcome of a host bridge call: a decoded [HostBridgeValue] or a typed
/// [HostBridgeUnavailable]. Malformed payloads propagate as [FormatException].
sealed class HostBridgeResult<T> {
  const HostBridgeResult();
}

/// The host answered with a well-formed [value].
final class HostBridgeValue<T> extends HostBridgeResult<T> {
  const HostBridgeValue(this.value);

  /// Decoded payload.
  final T value;
}

/// The host could not answer; see [reason] and the [method] that was invoked.
final class HostBridgeUnavailable<T> extends HostBridgeResult<T> {
  const HostBridgeUnavailable(this.reason, {required this.method});

  /// Typed cause of the unavailability.
  final HostBridgeUnavailableReason reason;

  /// Channel method name that was invoked.
  final String method;
}

/// Status of the Android Termux `com.termux.RUN_COMMAND` IPC bridge.
class TermuxBridgeStatus {
  final bool installed;
  final bool runCommandPermissionGranted;
  final String prefixDir;
  final String binDir;
  final String homeDir;
  final String aptPath;
  final String pkgPath;
  final String bashPath;
  final bool prefixAccessible;
  final String serviceComponent;

  const TermuxBridgeStatus({
    required this.installed,
    required this.runCommandPermissionGranted,
    required this.prefixDir,
    required this.binDir,
    required this.homeDir,
    required this.aptPath,
    required this.pkgPath,
    required this.bashPath,
    required this.prefixAccessible,
    required this.serviceComponent,
  });

  factory TermuxBridgeStatus.fromWire(Map<dynamic, dynamic> map) {
    final _HostWireMap wire =
        _HostWireMap('TermuxBridgeStatus', map.cast<Object?, Object?>());
    return TermuxBridgeStatus(
      installed: wire.optionalBool('installed') ?? false,
      runCommandPermissionGranted:
          wire.optionalBool('run_command_permission_granted') ?? false,
      prefixDir: wire.optionalString('prefix_dir') ?? '',
      binDir: wire.optionalString('bin_dir') ?? '',
      homeDir: wire.optionalString('home_dir') ?? '',
      aptPath: wire.optionalString('apt_path') ?? '',
      pkgPath: wire.optionalString('pkg_path') ?? '',
      bashPath: wire.optionalString('bash_path') ?? '',
      prefixAccessible: wire.optionalBool('prefix_accessible') ?? false,
      serviceComponent: wire.optionalString('service_component') ?? '',
    );
  }
}

/// Result of executing a command through the Android Termux `RUN_COMMAND` IPC service.
class TermuxRunCommandResult {
  final bool dispatched;
  final String action;
  final String serviceComponent;
  final String commandPath;
  final List<String> arguments;
  final String workdir;
  final bool background;
  final String runner;
  final String stdout;
  final String stderr;
  final int exitCode;
  final int errCode;
  final String error;

  const TermuxRunCommandResult({
    required this.dispatched,
    required this.action,
    required this.serviceComponent,
    required this.commandPath,
    required this.arguments,
    required this.workdir,
    required this.background,
    required this.runner,
    required this.stdout,
    required this.stderr,
    required this.exitCode,
    required this.errCode,
    required this.error,
  });

  factory TermuxRunCommandResult.fromWire(Map<dynamic, dynamic> map) {
    final _HostWireMap wire =
        _HostWireMap('TermuxRunCommandResult', map.cast<Object?, Object?>());
    final dynamic rawArgs = map['arguments'];
    final List<String> parsedArgs = rawArgs is List
        ? rawArgs.map((dynamic e) => e.toString()).toList()
        : const <String>[];
    return TermuxRunCommandResult(
      dispatched: wire.optionalBool('dispatched') ?? false,
      action: wire.optionalString('action') ?? '',
      serviceComponent: wire.optionalString('service_component') ?? '',
      commandPath: wire.optionalString('command_path') ?? '',
      arguments: parsedArgs,
      workdir: wire.optionalString('workdir') ?? '',
      background: wire.optionalBool('background') ?? true,
      runner: wire.optionalString('runner') ?? '',
      stdout: wire.optionalString('stdout') ?? '',
      stderr: wire.optionalString('stderr') ?? '',
      exitCode: wire.optionalInt('exit_code') ?? 0,
      errCode: wire.optionalInt('err_code') ?? 0,
      error: wire.optionalString('error') ?? '',
    );
  }
}
