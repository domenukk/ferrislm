import 'dart:async';

import 'package:flutter/foundation.dart' show TargetPlatform, kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../../core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'onboarding_svg_icons.dart';

/// Canonical generic probe placeholder emitted when no discrete/integrated GPU name is known.
const String kGenericHardwareProbeLabel = 'Integrated Vulkan / CPU SIMD';

const String _kHardwareTierCpuOnly = 'cpu_only';
const String _kBrowserStorageWebGpuLabel = 'Browser storage · WebGPU';
const String _kRamUnavailableLabel = 'RAM unavailable';
const String _kMetalGpuLabel = 'Metal GPU';
const String _kWebGpuLabel = 'WebGPU';
const String _kGenericGpuLabel = 'GPU';

const List<String> _kSoftwareOrCpuSubstrings = <String>[
  'llvmpipe',
  'lavapipe',
  'swiftshader',
  'softpipe',
  'microsoft basic render',
  'microsoft warp',
  'cpu simd',
  'cpu only',
  'cpu reference',
  'software raster',
  'fallback',
];

final RegExp _kWarpWordPattern = RegExp(r'(?:^|\b)warp(?:\b|$)');

const Set<String> _kExactCpuOrEmptyNames = <String>{
  '',
  'cpu',
  'warp',
  'none',
  'unknown',
  'software',
  'fallback',
};

/// Returns `true` when [rawDeviceName] denotes a CPU, software rasterizer, or empty/fallback adapter.
bool isSoftwareOrCpuAdapterName(String rawDeviceName) {
  final String cleaned = rawDeviceName
      .replaceAll(RegExp(r'\s*\([^)]*\)'), '')
      .trim()
      .toLowerCase();
  if (_kExactCpuOrEmptyNames.contains(cleaned) ||
      cleaned == kGenericHardwareProbeLabel.toLowerCase()) {
    return true;
  }
  for (final String token in _kSoftwareOrCpuSubstrings) {
    if (cleaned.contains(token)) {
      return true;
    }
  }
  if (_kWarpWordPattern.hasMatch(cleaned)) {
    return true;
  }
  if (RegExp(r'(?:^|\b)cpu(?:\b|$)').hasMatch(cleaned) &&
      !cleaned.contains('gpu') &&
      !cleaned.contains('npu') &&
      !cleaned.contains('metal') &&
      !cleaned.contains('radeon') &&
      !cleaned.contains('geforce') &&
      !cleaned.contains('rtx') &&
      !cleaned.contains('gtx') &&
      !cleaned.contains('adreno') &&
      !cleaned.contains('mali') &&
      !cleaned.contains('arc')) {
    return true;
  }
  return false;
}

/// Detects genuine hardware GPU/NPU acceleration from [probe] without ever inferring
/// GPU presence from `recommendedModelPreset` (`L181.D`).
bool hasHardwareGpuAcceleration(ffi_bridge.HardwareProbeResult probe) {
  final String tier = probe.hardwareTier.trim().toLowerCase();
  if (tier == _kHardwareTierCpuOnly) {
    return false;
  }
  final String rawName = probe.gpuOrNpuName.trim();
  final bool softwareOrCpu = isSoftwareOrCpuAdapterName(rawName);
  if (!softwareOrCpu) {
    return true;
  }
  if (rawName.isEmpty ||
      rawName.toLowerCase() == kGenericHardwareProbeLabel.toLowerCase()) {
    return probe.availableVramMib > 0;
  }
  return false;
}

/// Compact hardware summary strip showing detected GPU/compute device and VRAM/RAM with vector icons.
class OnboardingHardwareProbeBanner extends StatefulWidget {
  const OnboardingHardwareProbeBanner({
    this.overrideProbe,
    super.key,
  });

  final ffi_bridge.HardwareProbeResult? overrideProbe;

  @override
  State<OnboardingHardwareProbeBanner> createState() =>
      _OnboardingHardwareProbeBannerState();
}

class _OnboardingHardwareProbeBannerState
    extends State<OnboardingHardwareProbeBanner> {
  static const double _mibPerGib = 1024.0;
  static const double _bannerBgAlpha = 0.50;
  static const String _genericProbeLabel = kGenericHardwareProbeLabel;
  static const String _detectingDeviceLabel = 'Detecting compute device…';
  static const String _unmeasuredMemoryLabel = 'Memory budget unmeasured';

  static ffi_bridge.HardwareProbeResult? _cachedProbe;
  ffi_bridge.HardwareProbeResult? _probedResult;

  @override
  void initState() {
    super.initState();
    _probedResult = widget.overrideProbe ?? _cachedProbe;
    if (_probedResult == null) {
      unawaited(_hydrateHardwareProbe());
    }
  }

  @override
  void didUpdateWidget(covariant OnboardingHardwareProbeBanner oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.overrideProbe != oldWidget.overrideProbe &&
        widget.overrideProbe != null) {
      _probedResult = widget.overrideProbe;
    }
  }

  Future<void> _hydrateHardwareProbe() async {
    final ffi_bridge.HardwareProbeResult resolved =
        await Future<ffi_bridge.HardwareProbeResult>.microtask(
      ffi_bridge.flmFfiProbeHardware,
    );
    _cachedProbe = resolved;
    if (mounted && widget.overrideProbe == null) {
      setState(() {
        _probedResult = resolved;
      });
    }
  }

  static String _formatCompactGb(int mib) {
    final double gb = mib / _mibPerGib;
    if ((gb - gb.roundToDouble()).abs() < 0.05) {
      return '${gb.round()} GB';
    }
    return '${gb.toStringAsFixed(1)} GB';
  }

  static String _platformGpuLabel(TargetPlatform platform) {
    if (kIsWeb) {
      return _kWebGpuLabel;
    }
    return switch (platform) {
      TargetPlatform.iOS || TargetPlatform.macOS => _kMetalGpuLabel,
      TargetPlatform.android ||
      TargetPlatform.linux =>
        ToolActionConstants.onboardingClassRResidentLabel,
      TargetPlatform.windows || TargetPlatform.fuchsia => _kGenericGpuLabel,
    };
  }

  static String _resolveDeviceLabel(
    ffi_bridge.HardwareProbeResult probe,
    bool hasGpuAcceleration,
    TargetPlatform platform,
  ) {
    final String raw =
        probe.gpuOrNpuName.replaceAll(RegExp(r'\s*\([^)]*\)'), '').trim();
    if (!hasGpuAcceleration) {
      return ToolActionConstants.onboardingClassSStreamingLabel;
    }
    if (raw.isEmpty || raw == _genericProbeLabel) {
      return _platformGpuLabel(platform);
    }
    return raw;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final ffi_bridge.HardwareProbeResult? probe =
        widget.overrideProbe ?? _probedResult ?? _cachedProbe;
    final bool hasGpu;
    final String deviceLabel;
    final String memoryText;
    if (probe == null) {
      hasGpu = false;
      deviceLabel = _detectingDeviceLabel;
      memoryText = _unmeasuredMemoryLabel;
    } else {
      hasGpu = hasHardwareGpuAcceleration(probe);
      deviceLabel = _resolveDeviceLabel(probe, hasGpu, theme.platform);
      final String vramGb = _formatCompactGb(probe.availableVramMib);
      final String ramGb = _formatCompactGb(probe.availableRamMib);
      final bool showVram = hasGpu && probe.availableVramMib > 0;
      final bool isBrowserProbe = kIsWeb ||
          probe.hardwareTier.toLowerCase().contains('webgpu') ||
          probe.gpuOrNpuName.toLowerCase().contains('webgpu');
      memoryText = switch ((showVram, probe.availableRamMib > 0)) {
        (true, true) => '$vramGb VRAM · $ramGb RAM',
        (true, false) => '$vramGb VRAM',
        (false, true) => '$ramGb RAM',
        (false, false) =>
          isBrowserProbe ? _kBrowserStorageWebGpuLabel : _kRamUnavailableLabel,
      };
    }
    final Color monochromeIconColor = theme.colorScheme.onSurfaceVariant;

    return Container(
      key: const Key('onboarding_modal_hardware_banner'),
      padding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium,
        vertical: 7.0,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow
            .withValues(alpha: _bannerBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        children: <Widget>[
          if (hasGpu)
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.gpuSilicon,
              fallbackIcon: Icons.memory_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: monochromeIconColor,
              accentColor: monochromeIconColor,
            )
          else
            Icon(
              Icons.memory_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: monochromeIconColor,
            ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Wrap(
              spacing: isCompact
                  ? LayoutConstants.spacingSmall
                  : LayoutConstants.spacingMedium,
              runSpacing: LayoutConstants.spacingMicro,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: <Widget>[
                Text(
                  deviceLabel,
                  key: const Key('onboarding_modal_hardware_tier_badge'),
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.memoryChip,
                      size: LayoutConstants.iconSizeMini,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    Flexible(
                      child: Text(
                        memoryText,
                        key: const Key(
                          'onboarding_modal_recommended_preset_badge',
                        ),
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                          fontFeatures: const <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
