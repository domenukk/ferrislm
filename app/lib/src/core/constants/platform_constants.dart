/// Centralized constants for Platform targets, Vulkan requirements, lifecycle rules, and memory limits.
library;

/// Platform identifier strings matching benchmark and trace schemas.
const String kPlatformMacos = 'macos';
const String kPlatformLinux = 'linux';
const String kPlatformWindows = 'windows';
const String kPlatformAndroid = 'android';
const String kPlatformIos = 'ios';
const String kPlatformWeb = 'web';
const String kPlatformUnknown = 'unknown';

/// Vulkan specification requirements.
const String kRequiredVulkanApiVersion = '1.2';
const int kRequiredVulkanVersionMajor = 1;
const int kRequiredVulkanVersionMinor = 2;
const int kRequiredVulkanVersionPatch = 0;

/// Android-specific requirements.
const int kAndroid16KiBPageSize = 16384;
const int kAndroidDefault4KiBPageSize = 4096;
const String kAndroidForegroundServiceType = 'dataSync';
const String kAndroidForegroundNotificationChannelId = 'flm_generation';
const String kAndroidForegroundNotificationChannelName = 'Inference Generation';
const String kAndroidForegroundNotificationTitle = 'ferrisLM Generating';
const String kAndroidWorkManagerDownloadTag = 'flm_model_download';

/// iOS-specific memory and lifecycle limits.
/// 6 GB total physical memory budget ceiling in bytes.
const int kIosMemoryBudgetCeilingBytes = 6442450944;

/// 5 GB safety warning threshold in bytes for iOS devices.
const int kIosWarningMemoryThresholdBytes = 5368709120;

/// Error and status messages for platform constraints.
const String kVulkanOutdatedMessage =
    'This device reports Vulkan 1.1 — ferrisLM requires Vulkan 1.2';

const String kVulkanNotFoundMessage =
    'No Vulkan driver detected on this system';

const String kLinuxNoLoaderMessage =
    'Vulkan driver (libvulkan.so.1) not found in system library paths';

const String kIosBackgroundGpuForbiddenMessage =
    'Metal command submission in background is not permitted on iOS — execution checkpointed and paused';

const String kIosMemoryWarningMessage =
    'Low device memory — using compact context';

const String kDesktopShutdownMessage =
    'Desktop local backend cleanly stopped and resources released';

/// Execution path identifiers.
const String kExecutionPathGpuVulkan = 'gpu_vulkan';
const String kExecutionPathCpuReference = 'cpu_reference';
const String kExecutionPathRemote = 'remote';
const String kExecutionPathMock = 'mock';

/// Default model specification details for metadata.
const String kDefaultModelId = 'edge0-8b';
const String kDefaultArchitecture = 'BailingMoeV3ForCausalLM';
const String kDefaultQuantScheme = '4bit-affine-g64';

/// Test environment detection constants.
const String kEnvFlutterTest = 'FLUTTER_TEST';
const String kTestScriptSuffix = '_test.dart';
const String kFlutterTestScriptFragment = 'flutter_test';
const String kTestBindingSubstring = 'Test';
