//! Domain-agnostic [`WgpuShaderBoundsPolicy`] and opt-in trusted WGSL shader-module creation
//! for the native `wgpu` backend (`L192.B`, closing `L188.M(a)`).
//!
//! Lives outside [`crate::wgpu`] because that module tree is `#![forbid(unsafe_code)]` and
//! `wgpu::Device::create_shader_module_trusted` is `unsafe`.

use core::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};
use std::ffi::OsStr;

use serde::{Deserialize, Serialize};

/// Environment variable overriding programmatic [`WgpuShaderBoundsPolicy`] on native hosts.
///
/// - `"1"` or `"true"` (case-insensitive) forces [`WgpuShaderBoundsPolicy::Trusted`].
/// - `"0"` or `"false"` (case-insensitive) forces [`WgpuShaderBoundsPolicy::Checked`] as an
///   emergency kill-switch even when a context opted into [`WgpuShaderBoundsPolicy::Trusted`].
/// - Unset or blank defers to the per-context programmatic [`WgpuShaderBoundsPolicy`].
/// - Ignored on `wasm32` (browser WebGPU always enforces [`WgpuShaderBoundsPolicy::Checked`]).
pub const ENV_WGPU_TRUSTED_SHADERS: &str = "GPU_COMPUTE_WGPU_TRUSTED_SHADERS";

/// Canonical lowercase wire string for [`WgpuShaderBoundsPolicy::Checked`].
pub const WGPU_BOUNDS_POLICY_CHECKED_STR: &str = "checked";
/// Canonical lowercase wire string for [`WgpuShaderBoundsPolicy::Trusted`].
pub const WGPU_BOUNDS_POLICY_TRUSTED_STR: &str = "trusted";

const ENV_TRUTHY_ONE: &str = "1";
const ENV_TRUTHY_TRUE: &str = "true";
const ENV_FALSY_ZERO: &str = "0";
const ENV_FALSY_FALSE: &str = "false";

const CACHE_TAG_CHECKED: u8 = 0;
const CACHE_TAG_TRUSTED: u8 = 1;

static CHECKED_MODULES_CREATED: AtomicU64 = AtomicU64::new(0);
static TRUSTED_MODULES_CREATED: AtomicU64 = AtomicU64::new(0);

/// Shader runtime bounds-checking policy for `wgpu` compute kernel compilation (`L192.B`).
///
/// Only use [`Self::Trusted`] for audited first-party shaders: an out-of-bounds buffer access or
/// an unbounded loop in an unchecked shader is undefined behaviour on the GPU. On `wasm32`,
/// [`resolve_wgpu_shader_bounds_policy`] always resolves to [`Self::Checked`] because browser
/// WebGPU never exposes `create_shader_module_trusted`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum WgpuShaderBoundsPolicy {
    /// Keep Naga's injected runtime bounds checks and loop bounding enabled (safe default).
    #[default]
    Checked,
    /// Omit Naga's injected runtime bounds checks and loop bounding on native targets via
    /// `create_shader_module_trusted`, matching the Vulkan backend's shader codegen.
    Trusted,
}

impl WgpuShaderBoundsPolicy {
    /// Returns the recommended programmatic default for audited first-party shaders on a target
    /// described by `(is_apple_vendor, is_wasm32)` (`L196.B`).
    ///
    /// Native macOS and iOS hosts select [`Self::Trusted`] to eliminate Naga's injected Metal
    /// buffer-bounds and loop-clamping overhead (`~35%` compute-dispatch penalty on Apple Silicon),
    /// while browser `wasm32` targets unconditionally enforce [`Self::Checked`] and other native
    /// targets keep [`Self::Checked`] unless opted in.
    #[must_use]
    pub const fn default_for_target(is_apple_vendor: bool, is_wasm32: bool) -> Self {
        if is_apple_vendor && !is_wasm32 {
            Self::Trusted
        } else {
            Self::Checked
        }
    }

    /// Returns the recommended programmatic default for audited first-party shaders on the active
    /// compilation target (`Trusted` on native Apple macOS/iOS, `Checked` elsewhere; `L196.B`).
    ///
    /// Always remains overridable via explicit configuration (`wgpu_shader_bounds = "checked"`) or
    /// `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0|false`, and is unconditionally [`Self::Checked`] on
    /// `wasm32`.
    #[must_use]
    pub const fn default_for_native_platform() -> Self {
        Self::default_for_target(cfg!(target_vendor = "apple"), cfg!(target_arch = "wasm32"))
    }

    /// Returns the canonical lowercase identifier (`"checked"` or `"trusted"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checked => WGPU_BOUNDS_POLICY_CHECKED_STR,
            Self::Trusted => WGPU_BOUNDS_POLICY_TRUSTED_STR,
        }
    }

    /// Returns `true` when this policy is [`Self::Trusted`].
    #[must_use]
    pub const fn is_trusted(self) -> bool {
        matches!(self, Self::Trusted)
    }

    /// Stable 1-byte domain discriminator mixed into pipeline cache keys and envelopes.
    #[must_use]
    pub const fn cache_tag(self) -> u8 {
        match self {
            Self::Checked => CACHE_TAG_CHECKED,
            Self::Trusted => CACHE_TAG_TRUSTED,
        }
    }
}

impl fmt::Display for WgpuShaderBoundsPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pure, side-effect-free resolver computing the effective [`WgpuShaderBoundsPolicy`] for an
/// explicit `env_value` and `is_wasm32` target flag.
#[must_use]
pub fn resolve_wgpu_shader_bounds_policy_for_target(
    programmatic: WgpuShaderBoundsPolicy,
    env_value: Option<&OsStr>,
    is_wasm32: bool,
) -> WgpuShaderBoundsPolicy {
    if is_wasm32 {
        return WgpuShaderBoundsPolicy::Checked;
    }
    let Some(raw) = env_value else {
        return programmatic;
    };
    let Some(text) = raw.to_str() else {
        tracing::warn!(
            env = ENV_WGPU_TRUSTED_SHADERS,
            fallback = %programmatic,
            "ignoring non-UTF-8 GPU_COMPUTE_WGPU_TRUSTED_SHADERS value"
        );
        return programmatic;
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return programmatic;
    }
    if trimmed == ENV_TRUTHY_ONE || trimmed.eq_ignore_ascii_case(ENV_TRUTHY_TRUE) {
        return WgpuShaderBoundsPolicy::Trusted;
    }
    if trimmed == ENV_FALSY_ZERO || trimmed.eq_ignore_ascii_case(ENV_FALSY_FALSE) {
        return WgpuShaderBoundsPolicy::Checked;
    }
    tracing::warn!(
        env = ENV_WGPU_TRUSTED_SHADERS,
        value = %trimmed,
        fallback = %programmatic,
        "unrecognized GPU_COMPUTE_WGPU_TRUSTED_SHADERS value (expected 0/false or 1/true); keeping programmatic policy"
    );
    programmatic
}

/// Pure resolver evaluating `programmatic` against a caller-supplied [`ENV_WGPU_TRUSTED_SHADERS`]
/// value for the active compilation target (`Checked` unconditionally on `wasm32`).
#[must_use]
pub fn resolve_wgpu_shader_bounds_policy_with_env(
    programmatic: WgpuShaderBoundsPolicy,
    env_value: Option<&OsStr>,
) -> WgpuShaderBoundsPolicy {
    resolve_wgpu_shader_bounds_policy_for_target(
        programmatic,
        env_value,
        cfg!(target_arch = "wasm32"),
    )
}

/// Resolves the effective [`WgpuShaderBoundsPolicy`] from `programmatic` and the process
/// [`ENV_WGPU_TRUSTED_SHADERS`] environment override (`Checked` unconditionally on `wasm32`).
#[must_use]
pub fn resolve_wgpu_shader_bounds_policy(
    programmatic: WgpuShaderBoundsPolicy,
) -> WgpuShaderBoundsPolicy {
    #[cfg(target_arch = "wasm32")]
    {
        resolve_wgpu_shader_bounds_policy_with_env(programmatic, None)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let env_value = std::env::var_os(ENV_WGPU_TRUSTED_SHADERS);
        resolve_wgpu_shader_bounds_policy_with_env(programmatic, env_value.as_deref())
    }
}

/// Monotonic count of `wgpu` shader modules compiled through `Device::create_shader_module`
/// ([`WgpuShaderBoundsPolicy::Checked`]) in this process.
#[must_use]
pub fn checked_shader_module_count() -> u64 {
    CHECKED_MODULES_CREATED.load(Ordering::Relaxed)
}

/// Monotonic count of native `wgpu` shader modules compiled through
/// `Device::create_shader_module_trusted` ([`WgpuShaderBoundsPolicy::Trusted`]) in this process.
#[must_use]
pub fn trusted_shader_module_count() -> u64 {
    TRUSTED_MODULES_CREATED.load(Ordering::Relaxed)
}

/// Creates a `wgpu` shader module honoring `policy` (`Checked` -> `create_shader_module`,
/// native `Trusted` -> `create_shader_module_trusted` with `ShaderRuntimeChecks::unchecked()`),
/// returning both the compiled module and the exact [`WgpuShaderBoundsPolicy`] path executed.
#[cfg(feature = "wgpu")]
pub(crate) fn create_shader_module(
    device: &::wgpu::Device,
    descriptor: ::wgpu::ShaderModuleDescriptor<'_>,
    policy: WgpuShaderBoundsPolicy,
) -> (::wgpu::ShaderModule, WgpuShaderBoundsPolicy) {
    #[cfg(target_arch = "wasm32")]
    {
        if policy.is_trusted() {
            tracing::debug!("clamping Trusted WgpuShaderBoundsPolicy to Checked on wasm32");
        }
        CHECKED_MODULES_CREATED.fetch_add(1, Ordering::Relaxed);
        (
            device.create_shader_module(descriptor),
            WgpuShaderBoundsPolicy::Checked,
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        match policy {
            WgpuShaderBoundsPolicy::Checked => {
                CHECKED_MODULES_CREATED.fetch_add(1, Ordering::Relaxed);
                (
                    device.create_shader_module(descriptor),
                    WgpuShaderBoundsPolicy::Checked,
                )
            }
            WgpuShaderBoundsPolicy::Trusted => {
                TRUSTED_MODULES_CREATED.fetch_add(1, Ordering::Relaxed);
                // SAFETY: The caller explicitly selected `WgpuShaderBoundsPolicy::Trusted` (and
                // `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0|false` did not override it), asserting that
                // every compiled shader stays within its bound buffers and terminates all loops,
                // satisfying `create_shader_module_trusted` with `ShaderRuntimeChecks::unchecked()`.
                let module = unsafe {
                    device.create_shader_module_trusted(
                        descriptor,
                        ::wgpu::ShaderRuntimeChecks::unchecked(),
                    )
                };
                (module, WgpuShaderBoundsPolicy::Trusted)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy_for_target};

    #[test]
    fn test_trusted_shader_env_override_precedence() {
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Checked,
                None,
                false
            ),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Trusted,
                None,
                false
            ),
            WgpuShaderBoundsPolicy::Trusted
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Checked,
                Some(OsStr::new("1")),
                false
            ),
            WgpuShaderBoundsPolicy::Trusted
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Checked,
                Some(OsStr::new("true")),
                false
            ),
            WgpuShaderBoundsPolicy::Trusted
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Trusted,
                Some(OsStr::new("0")),
                false
            ),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Trusted,
                Some(OsStr::new("false")),
                false
            ),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Trusted,
                Some(OsStr::new("1")),
                true
            ),
            WgpuShaderBoundsPolicy::Checked
        );
    }

    #[test]
    fn test_default_for_native_platform_and_target_matrix() {
        // Generic library Default stays Checked everywhere.
        assert_eq!(
            WgpuShaderBoundsPolicy::default(),
            WgpuShaderBoundsPolicy::Checked
        );
        // Native Apple (macOS / iOS) defaults first-party shaders to Trusted.
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_target(true, false),
            WgpuShaderBoundsPolicy::Trusted
        );
        // Env kill-switch overrides Apple Trusted default back to Checked.
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::default_for_target(true, false),
                Some(OsStr::new("0")),
                false,
            ),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::default_for_target(true, false),
                Some(OsStr::new("false")),
                false,
            ),
            WgpuShaderBoundsPolicy::Checked
        );
        // Non-Apple native defaults to Checked and honors explicit 1/true.
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_target(false, false),
            WgpuShaderBoundsPolicy::Checked
        );
        // wasm32 ALWAYS enforces Checked even if is_apple_vendor were true.
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_target(true, true),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_target(false, true),
            WgpuShaderBoundsPolicy::Checked
        );
        #[cfg(all(target_vendor = "apple", not(target_arch = "wasm32")))]
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_native_platform(),
            WgpuShaderBoundsPolicy::Trusted
        );
        #[cfg(not(all(target_vendor = "apple", not(target_arch = "wasm32"))))]
        assert_eq!(
            WgpuShaderBoundsPolicy::default_for_native_platform(),
            WgpuShaderBoundsPolicy::Checked
        );
    }
}
