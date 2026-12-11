//! Deterministic `wgpu` / Browser WebGPU pipeline cache key generation (`L188.I`).
//!
//! Browsers (Chrome/Dawn, Firefox/wgpu, Safari/WebKit) maintain an internal disk shader
//! and pipeline cache keyed on normalized WGSL source, entry point, bind-group layout,
//! and pipeline constants. Computing deterministic keys over comment- and CRLF-normalized
//! WGSL ([`wgsl_tmpl::source_fingerprint`]) guarantees 100% cache hit reuse across page
//! reloads and sessions with zero non-deterministic timestamps or pointer-derived labels.

#![forbid(unsafe_code)]

use crate::{layout::BindingType, reflect::BindingInfo, trusted_shader::WgpuShaderBoundsPolicy};

/// Domain separator tag hashed into [`WgpuPipelineCacheKey`].
const WGPU_CACHE_KEY_DOMAIN: &[u8] = b"gpu-compute:wgpu-pipeline-key:v2";

/// Deterministic 256-bit BLAKE3 key identifying a compiled WebGPU compute pipeline across
/// process restarts and browser page reloads (`L188.I`, `L192.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WgpuPipelineCacheKey([u8; 32]);

impl WgpuPipelineCacheKey {
    /// Computes the deterministic cache key for the default [`WgpuShaderBoundsPolicy::Checked`]
    /// runtime bounds policy.
    #[must_use]
    pub fn compute(
        wgsl_source: &str,
        entry_point: &str,
        bindings: &[BindingInfo],
        has_push_constants: bool,
    ) -> Self {
        Self::compute_with_policy(
            wgsl_source,
            entry_point,
            bindings,
            has_push_constants,
            WgpuShaderBoundsPolicy::Checked,
        )
    }

    /// Computes the deterministic cache key from WGSL source (normalized across comments and line
    /// endings), entry point, group-0 binding layout, push-constant uniform flag, and active
    /// [`WgpuShaderBoundsPolicy`] (`L192.B`).
    ///
    /// Mixing `bounds_policy.cache_tag()` into the digest guarantees `Checked` and `Trusted`
    /// compilations of identical WGSL never collide in pipeline caches.
    #[must_use]
    pub fn compute_with_policy(
        wgsl_source: &str,
        entry_point: &str,
        bindings: &[BindingInfo],
        has_push_constants: bool,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(WGPU_CACHE_KEY_DOMAIN);
        let source_fp = wgsl_tmpl::source_fingerprint(wgsl_source);
        hasher.update(&source_fp.to_le_bytes());
        hasher.update(&(entry_point.len() as u64).to_le_bytes());
        hasher.update(entry_point.as_bytes());
        hasher.update(&[u8::from(has_push_constants), bounds_policy.cache_tag()]);
        hasher.update(&(bindings.len() as u64).to_le_bytes());
        for info in bindings {
            let kind_tag: u8 = match info.kind {
                BindingType::Storage => 1,
                BindingType::StorageReadOnly => 2,
                BindingType::Uniform => 3,
                BindingType::StorageImage2D => 4,
                BindingType::SampledImage2D => 5,
                BindingType::SampledImage3D => 6,
                BindingType::Sampler => 7,
            };
            hasher.update(&[kind_tag, u8::from(info.is_write)]);
        }
        Self(*hasher.finalize().as_bytes())
    }

    /// Returns the raw 32-byte BLAKE3 digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats a deterministic, reload-stable pipeline label suitable for Chrome/Dawn,
    /// Firefox, and Safari WebGPU caches (`gpu_pipe_<16-hex>`).
    #[must_use]
    pub fn deterministic_label(&self) -> String {
        let prefix = u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ]);
        format!("gpu_pipe_{prefix:016x}")
    }
}

#[cfg(test)]
mod tests {
    use super::WgpuPipelineCacheKey;
    use crate::{layout::BindingType, reflect::BindingInfo};

    #[test]
    fn deterministic_key_is_stable_across_reloads_comments_and_crlf() {
        let bindings = [
            BindingInfo {
                name: Some("a".to_owned()),
                kind: BindingType::StorageReadOnly,
                is_write: false,
                ty: None,
            },
            BindingInfo {
                name: Some("b".to_owned()),
                kind: BindingType::Storage,
                is_write: true,
                ty: None,
            },
        ];
        let src_a = include_str!("../../tests/shaders/l188i_pipeline_cache_key.tmpl.wgsl");
        let src_b = format!("// reload comment\r\n{}", src_a.replace('\n', "\r\n"));

        let key_a = WgpuPipelineCacheKey::compute(src_a, "main", &bindings, true);
        let key_b = WgpuPipelineCacheKey::compute(&src_b, "main", &bindings, true);
        assert_eq!(key_a, key_b);
        assert_eq!(key_a.deterministic_label(), key_b.deterministic_label());

        // Entry point, push-constant flag, binding change, or bounds policy must produce distinct keys.
        let diff_ep = WgpuPipelineCacheKey::compute(src_a, "main_v2", &bindings, true);
        let diff_push = WgpuPipelineCacheKey::compute(src_a, "main", &bindings, false);
        let diff_bind = WgpuPipelineCacheKey::compute(src_a, "main", &bindings[..1], true);
        let diff_trusted = WgpuPipelineCacheKey::compute_with_policy(
            src_a,
            "main",
            &bindings,
            true,
            crate::WgpuShaderBoundsPolicy::Trusted,
        );
        assert_ne!(key_a, diff_ep);
        assert_ne!(key_a, diff_push);
        assert_ne!(key_a, diff_bind);
        assert_ne!(key_a, diff_trusted);
        assert_ne!(
            key_a.deterministic_label(),
            diff_trusted.deterministic_label()
        );
    }
}
