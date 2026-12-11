import '../../../core/constants/models_backend_constants.dart';

/// Runtime shader bounds-check policy for native GPU compute kernels
/// (`[engine].wgpu_shader_bounds`, `L192.B`).
///
/// Mirrors `flm_config::WgpuShaderBoundsConfig`; [wireName] is the canonical
/// TOML/FFI spelling.
enum WgpuShaderBoundsOption {
  checked(
    wireName: ModelsBackendConstants.wgpuShaderBoundsCheckedWire,
    displayName: ModelsBackendConstants.wgpuShaderBoundsCheckedLabel,
    compactLabel: ModelsBackendConstants.wgpuShaderBoundsCheckedCompactLabel,
    description: ModelsBackendConstants.wgpuShaderBoundsCheckedDescription,
  ),
  trusted(
    wireName: ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
    displayName: ModelsBackendConstants.wgpuShaderBoundsTrustedLabel,
    compactLabel: ModelsBackendConstants.wgpuShaderBoundsTrustedCompactLabel,
    description: ModelsBackendConstants.wgpuShaderBoundsTrustedDescription,
  );

  const WgpuShaderBoundsOption({
    required this.wireName,
    required this.displayName,
    required this.compactLabel,
    required this.description,
  });

  /// Canonical wire spelling shared with `agent.toml`, CLI, and FFI.
  final String wireName;

  /// Friendly label for wide Settings selectors.
  final String displayName;

  /// Short label for compact phone widths (320–360 dp) and card summaries.
  final String compactLabel;

  /// Concise plain-English explanation shown beneath the selector.
  final String description;

  /// Parses a canonical wire spelling, returning `null` for an unknown value.
  static WgpuShaderBoundsOption? tryParseWire(String raw) {
    return switch (raw.trim()) {
      ModelsBackendConstants.wgpuShaderBoundsCheckedWire =>
        WgpuShaderBoundsOption.checked,
      ModelsBackendConstants.wgpuShaderBoundsTrustedWire =>
        WgpuShaderBoundsOption.trusted,
      _ => null,
    };
  }

  /// Parses [raw] or falls back to [WgpuShaderBoundsOption.checked].
  static WgpuShaderBoundsOption fromWireOrDefault(String raw) =>
      tryParseWire(raw) ?? WgpuShaderBoundsOption.checked;
}
