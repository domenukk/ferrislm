//! Per-shader content-hash incremental build cache for [`super::embed_shader_dir_to_with_config`].
//!
//! Each shader's cache key folds together:
//! 1. Cache format version, crate version, and [`PrecompiledPointsMode`].
//! 2. The shader's own stem, relative path, fragment classification, raw source bytes, and
//!    resolved [`Header`] (capturing cross-template `<stem>.<Type>` domain references).
//! 3. The full transitive closure of `//!include` dependencies (raw source bytes and headers),
//!    so editing an included fragment immediately invalidates every dependent shader while
//!    unrelated shaders remain cache hits.
//! 4. When any transitively included fragment declares `requires:` interface contracts, a
//!    directory-wide digest over all shaders so cross-unit contract checks never return stale hits.

mod codec;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::{PrecompiledPointsMode, Shader};
use crate::{
    header::{Header, IncludeRequirement, RequiredItemKind, RequiredVarKind},
    key::extract_direct_includes_from_body,
    param::{ScalarType, ScalarValue, ValueConstraint},
    reflect::KernelPointLayouts,
};

/// Subdirectory inside `out_dir` storing per-module incremental build caches.
pub(super) const CACHE_DIR_NAME: &str = ".wgsl_tmpl_cache";

/// File extension of a serialized per-module build cache.
const CACHE_FILE_EXTENSION: &str = "cache";

/// Binary cache schema version; bump on any wire-format or semantics change.
pub(super) const CACHE_FORMAT_VERSION: u32 = 9;

/// Wire discriminant tags for [`ScalarType`].
const SCALAR_TAG_U32: u8 = 0;
const SCALAR_TAG_I32: u8 = 1;
const SCALAR_TAG_F32: u8 = 2;
const SCALAR_TAG_F16: u8 = 3;
const SCALAR_TAG_BOOL: u8 = 4;

/// Wire discriminant tags for [`ValueConstraint`].
const CONSTRAINT_TAG_UNCONSTRAINED: u8 = 0;
const CONSTRAINT_TAG_ENUM: u8 = 1;
const CONSTRAINT_TAG_RANGE: u8 = 2;
const CONSTRAINT_TAG_SYMBOLIC: u8 = 3;

/// Wire discriminant tags for [`RequiredItemKind`].
const REQ_ITEM_TAG_FN: u8 = 0;
const REQ_ITEM_TAG_STRUCT: u8 = 1;
const REQ_ITEM_TAG_ALIAS: u8 = 2;
const REQ_ITEM_TAG_CONST: u8 = 3;
const REQ_ITEM_TAG_VAR: u8 = 4;

/// Wire discriminant tags for [`RequiredVarKind`].
const REQ_VAR_TAG_ANY: u8 = 0;
const REQ_VAR_TAG_STORAGE: u8 = 1;
const REQ_VAR_TAG_STORAGE_READ: u8 = 2;
const REQ_VAR_TAG_STORAGE_READ_WRITE: u8 = 3;
const REQ_VAR_TAG_UNIFORM: u8 = 4;
const REQ_VAR_TAG_WORKGROUP: u8 = 5;
const REQ_VAR_TAG_PRIVATE: u8 = 6;
const REQ_VAR_TAG_PUSH_CONSTANT: u8 = 7;

/// Wire presence tags for `Option<T>`.
pub(super) const OPTION_NONE: u8 = 0;
pub(super) const OPTION_SOME: u8 = 1;

/// Counter making temporary atomic-rename filenames unique across concurrent threads.
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Deterministic 192-bit non-cryptographic content digest (`FNV-1a-128` + hashed byte count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ContentDigest {
    pub(super) hash_128: u128,
    pub(super) byte_len: u64,
}

/// Incremental 128-bit FNV-1a hasher with length-prefixed framing backed by [`tmpl_core::hash::Hasher128`].
struct Fnv1a128 {
    inner: tmpl_core::hash::Hasher128,
    bytes_fed: u64,
}

#[must_use]
pub(super) const fn usize_to_u64(value: usize) -> u64 {
    const {
        assert!(usize::BITS <= u64::BITS);
    }
    value as u64
}

impl Fnv1a128 {
    #[must_use]
    const fn new() -> Self {
        Self {
            inner: tmpl_core::hash::Hasher128::new(),
            bytes_fed: 0,
        }
    }

    const fn update_bytes(&mut self, bytes: &[u8]) {
        self.inner.write_bytes(bytes);
        self.bytes_fed = self.bytes_fed.wrapping_add(usize_to_u64(bytes.len()));
    }

    const fn update_u8(&mut self, value: u8) {
        self.update_bytes(&[value]);
    }

    const fn update_bool(&mut self, value: bool) {
        self.update_u8(if value { 1 } else { 0 });
    }

    const fn update_u32(&mut self, value: u32) {
        self.update_bytes(&value.to_le_bytes());
    }

    const fn update_u64(&mut self, value: u64) {
        self.update_bytes(&value.to_le_bytes());
    }

    const fn update_usize(&mut self, value: usize) {
        self.update_u64(usize_to_u64(value));
    }

    const fn update_str(&mut self, value: &str) {
        self.update_usize(value.len());
        self.update_bytes(value.as_bytes());
    }

    const fn update_digest(&mut self, digest: ContentDigest) {
        self.update_bytes(&digest.hash_128.to_le_bytes());
        self.update_u64(digest.byte_len);
    }

    #[must_use]
    const fn finish(self) -> ContentDigest {
        ContentDigest {
            hash_128: self.inner.finish(),
            byte_len: self.bytes_fed,
        }
    }
}

/// Computes the 128-bit FNV-1a checksum of a raw cache payload.
#[must_use]
pub(super) const fn payload_checksum(bytes: &[u8]) -> u128 {
    tmpl_core::hash::fnv1a_128(bytes)
}

/// Hashes a [`ScalarType`] deterministically.
const fn hash_scalar_type(hasher: &mut Fnv1a128, ty: ScalarType) {
    let tag = match ty {
        ScalarType::U32 => SCALAR_TAG_U32,
        ScalarType::I32 => SCALAR_TAG_I32,
        ScalarType::F32 => SCALAR_TAG_F32,
        ScalarType::F16 => SCALAR_TAG_F16,
        ScalarType::Bool => SCALAR_TAG_BOOL,
    };
    hasher.update_u8(tag);
}

/// Hashes a [`ScalarValue`] deterministically (using IEEE-754 bit patterns for floats).
const fn hash_scalar_value(hasher: &mut Fnv1a128, value: ScalarValue) {
    match value {
        ScalarValue::U32(v) => {
            hasher.update_u8(SCALAR_TAG_U32);
            hasher.update_u32(v);
        }
        ScalarValue::I32(v) => {
            hasher.update_u8(SCALAR_TAG_I32);
            hasher.update_bytes(&v.to_le_bytes());
        }
        ScalarValue::F32(v) => {
            hasher.update_u8(SCALAR_TAG_F32);
            hasher.update_u32(v.to_bits());
        }
        ScalarValue::F16(v) => {
            hasher.update_u8(SCALAR_TAG_F16);
            hasher.update_u32(v.to_bits());
        }
        ScalarValue::Bool(v) => {
            hasher.update_u8(SCALAR_TAG_BOOL);
            hasher.update_bool(v);
        }
    }
}

/// Hashes an [`IncludeRequirement`] deterministically.
fn hash_requirement(hasher: &mut Fnv1a128, req: &IncludeRequirement) {
    match req.kind {
        RequiredItemKind::Fn => hasher.update_u8(REQ_ITEM_TAG_FN),
        RequiredItemKind::Struct => hasher.update_u8(REQ_ITEM_TAG_STRUCT),
        RequiredItemKind::Alias => hasher.update_u8(REQ_ITEM_TAG_ALIAS),
        RequiredItemKind::Const => hasher.update_u8(REQ_ITEM_TAG_CONST),
        RequiredItemKind::Var(var_kind) => {
            hasher.update_u8(REQ_ITEM_TAG_VAR);
            let var_tag = match var_kind {
                RequiredVarKind::Any => REQ_VAR_TAG_ANY,
                RequiredVarKind::Storage => REQ_VAR_TAG_STORAGE,
                RequiredVarKind::StorageRead => REQ_VAR_TAG_STORAGE_READ,
                RequiredVarKind::StorageReadWrite => REQ_VAR_TAG_STORAGE_READ_WRITE,
                RequiredVarKind::Uniform => REQ_VAR_TAG_UNIFORM,
                RequiredVarKind::Workgroup => REQ_VAR_TAG_WORKGROUP,
                RequiredVarKind::Private => REQ_VAR_TAG_PRIVATE,
                RequiredVarKind::PushConstant => REQ_VAR_TAG_PUSH_CONSTANT,
            };
            hasher.update_u8(var_tag);
        }
    }
    hasher.update_str(&req.name);
    hasher.update_usize(req.line);
}

fn hash_constraint(hasher: &mut Fnv1a128, constraint: &ValueConstraint) {
    match constraint {
        ValueConstraint::Unconstrained => hasher.update_u8(CONSTRAINT_TAG_UNCONSTRAINED),
        ValueConstraint::Enum(values) => {
            hasher.update_u8(CONSTRAINT_TAG_ENUM);
            hasher.update_usize(values.len());
            for &val in values {
                hash_scalar_value(hasher, val);
            }
        }
        ValueConstraint::Symbolic {
            type_name,
            variants,
        } => {
            hasher.update_u8(CONSTRAINT_TAG_SYMBOLIC);
            match type_name {
                Some(t) => {
                    hasher.update_u8(OPTION_SOME);
                    hasher.update_str(t);
                }
                None => hasher.update_u8(OPTION_NONE),
            }
            hasher.update_usize(variants.len());
            for v in variants {
                hasher.update_str(v);
            }
        }
        ValueConstraint::Range {
            min,
            max,
            inclusive_max,
        } => {
            hasher.update_u8(CONSTRAINT_TAG_RANGE);
            hash_scalar_value(hasher, *min);
            hash_scalar_value(hasher, *max);
            hasher.update_bool(*inclusive_max);
        }
    }
}

/// Hashes `metadata:`, `types:`, symbolic `enums`, `consts:`, and `params:` sections of a parsed [`Header`].
fn hash_header_declarations(hasher: &mut Fnv1a128, header: &Header) {
    match &header.metadata {
        Some(meta) => {
            hasher.update_u8(OPTION_SOME);
            hasher.update_str(&meta.name);
            hasher.update_str(&meta.description);
        }
        None => hasher.update_u8(OPTION_NONE),
    }

    hasher.update_usize(header.types.len());
    for (name, tp) in &header.types {
        hasher.update_str(name);
        hasher.update_usize(tp.variants.len());
        for variant in &tp.variants {
            hasher.update_str(variant.as_str());
        }
        hasher.update_usize(tp.struct_variants.len());
        for st in &tp.struct_variants {
            hasher.update_str(st);
        }
        match tp.default_binding() {
            Some(def) => {
                hasher.update_u8(OPTION_SOME);
                hasher.update_str(&def.domain_spelling());
            }
            None => hasher.update_u8(OPTION_NONE),
        }
        hasher.update_usize(tp.line);
    }

    hasher.update_usize(header.enums.len());
    for (name, sym) in &header.enums {
        hasher.update_str(name);
        hasher.update_usize(sym.variants.len());
        for v in &sym.variants {
            hasher.update_str(v);
        }
        hasher.update_usize(sym.line);
    }

    hasher.update_usize(header.consts.len());
    for (name, c) in &header.consts {
        hasher.update_str(name);
        hash_scalar_type(hasher, c.ty);
        hash_constraint(hasher, &c.constraint);
        hash_scalar_value(hasher, c.value);
        hasher.update_usize(c.line);
    }

    hasher.update_usize(header.params.len());
    for (name, vp) in &header.params {
        hasher.update_str(name);
        hash_scalar_type(hasher, vp.ty);
        hash_constraint(hasher, &vp.constraint);
        match vp.default {
            Some(def) => {
                hasher.update_u8(OPTION_SOME);
                hash_scalar_value(hasher, def);
            }
            None => hasher.update_u8(OPTION_NONE),
        }
        hasher.update_usize(vp.line);
    }
}

/// Hashes `overrides:`, `requires:`, `webgpu-push-slot:`, `test-matrix:`, and `end_line`.
fn hash_header_contracts_and_matrix(hasher: &mut Fnv1a128, header: &Header) {
    hasher.update_usize(header.overrides.len());
    for (name, ov) in &header.overrides {
        hasher.update_str(name);
        hasher.update_u32(ov.id);
        hash_scalar_type(hasher, ov.ty);
        hash_constraint(hasher, &ov.constraint);
        match ov.default {
            Some(def) => {
                hasher.update_u8(OPTION_SOME);
                hash_scalar_value(hasher, def);
            }
            None => hasher.update_u8(OPTION_NONE),
        }
        hasher.update_usize(ov.line);
    }

    hasher.update_usize(header.requires.len());
    for req in &header.requires {
        hash_requirement(hasher, req);
    }

    match header.webgpu_push_slot {
        Some(slot) => {
            hasher.update_u8(OPTION_SOME);
            hasher.update_u32(slot.group);
            hasher.update_u32(slot.binding);
        }
        None => hasher.update_u8(OPTION_NONE),
    }

    hasher.update_bool(header.require_portable_fallback);
    hasher.update_usize(header.test_matrix.len());
    for pt in &header.test_matrix {
        hasher.update_usize(pt.types.len());
        for (k, v) in &pt.types {
            hasher.update_str(k);
            hasher.update_str(v.as_str());
        }
        hasher.update_usize(pt.struct_types.len());
        for (k, v) in &pt.struct_types {
            hasher.update_str(k);
            hasher.update_str(v);
        }
        hasher.update_usize(pt.enums.len());
        for (k, v) in &pt.enums {
            hasher.update_str(k);
            hasher.update_str(v);
        }
        hasher.update_usize(pt.params.len());
        for (k, &v) in &pt.params {
            hasher.update_str(k);
            hash_scalar_value(hasher, v);
        }
        hasher.update_usize(pt.line);
    }
    hasher.update_usize(header.end_line);
}

/// Hashes one shader's identity, exact source text, and resolved header.
fn hash_shader_unit(hasher: &mut Fnv1a128, shader: &Shader) {
    hasher.update_str(&shader.name);
    hasher.update_str(&shader.relative_with_ext);
    hasher.update_bool(shader.is_fragment);
    hasher.update_str(&shader.source);
    hash_header_declarations(hasher, &shader.header);
    hash_header_contracts_and_matrix(hasher, &shader.header);
}

/// Computes the deterministic per-shader incremental cache key for every shader in `shaders`,
/// folding in all transitive on-disk AND cross-crate [`super::FragmentLibrary`] dependencies.
#[must_use]
pub(super) fn compute_shader_cache_keys(
    shaders: &[Shader],
    external_includes: &[(String, String)],
    known_headers: &BTreeMap<String, Header>,
    mode: PrecompiledPointsMode,
) -> BTreeMap<String, ContentDigest> {
    let by_stem: BTreeMap<&str, &Shader> = shaders.iter().map(|s| (s.name.as_str(), s)).collect();
    let ext_by_stem: BTreeMap<&str, &str> = external_includes
        .iter()
        .map(|(n, s)| (crate::header::include_stem(n), s.as_str()))
        .collect();
    let mut direct_includes: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (&stem, &src) in &ext_by_stem {
        let end_line = known_headers.get(stem).map_or(0, |h| h.end_line);
        direct_includes.insert(stem, extract_direct_includes_from_body(src, end_line));
    }
    for s in shaders {
        direct_includes.insert(
            s.name.as_str(),
            extract_direct_includes_from_body(&s.source, s.header.end_line),
        );
    }

    let mut global_hasher = Fnv1a128::new();
    global_hasher.update_usize(shaders.len());
    for shader in shaders {
        hash_shader_unit(&mut global_hasher, shader);
    }
    global_hasher.update_usize(ext_by_stem.len());
    for (&stem, &src) in &ext_by_stem {
        global_hasher.update_str(stem);
        global_hasher.update_str(src);
        if let Some(hdr) = known_headers.get(stem) {
            hash_header_declarations(&mut global_hasher, hdr);
            hash_header_contracts_and_matrix(&mut global_hasher, hdr);
        }
    }
    let global_digest = global_hasher.finish();

    let mut keys = BTreeMap::new();
    for shader in shaders {
        let mut transitive: BTreeSet<&str> = BTreeSet::new();
        let mut queue: Vec<&str> = Vec::new();
        if let Some(direct) = direct_includes.get(shader.name.as_str()) {
            for inc in direct {
                if transitive.insert(inc.as_str()) {
                    queue.push(inc.as_str());
                }
            }
        }
        while let Some(stem) = queue.pop() {
            if let Some(next_incs) = direct_includes.get(stem) {
                for next in next_incs {
                    if transitive.insert(next.as_str()) {
                        queue.push(next.as_str());
                    }
                }
            }
        }

        let needs_global_requires = transitive.iter().any(|stem| {
            by_stem
                .get(stem)
                .is_some_and(|dep| !dep.header.requires.is_empty())
                || known_headers
                    .get(*stem)
                    .is_some_and(|hdr| !hdr.requires.is_empty())
        });

        let mut hasher = Fnv1a128::new();
        hasher.update_u32(CACHE_FORMAT_VERSION);
        hasher.update_str(env!("CARGO_PKG_VERSION"));
        hasher.update_u8(mode.wire_tag());
        hash_shader_unit(&mut hasher, shader);

        hasher.update_usize(transitive.len());
        for dep_stem in &transitive {
            if let Some(dep_shader) = by_stem.get(dep_stem) {
                hasher.update_u8(OPTION_SOME);
                hash_shader_unit(&mut hasher, dep_shader);
            } else if let Some(&ext_src) = ext_by_stem.get(dep_stem) {
                hasher.update_u8(2);
                hasher.update_str(dep_stem);
                hasher.update_str(ext_src);
                if let Some(hdr) = known_headers.get(*dep_stem) {
                    hash_header_declarations(&mut hasher, hdr);
                    hash_header_contracts_and_matrix(&mut hasher, hdr);
                }
            } else {
                hasher.update_u8(OPTION_NONE);
                hasher.update_str(dep_stem);
            }
        }

        hasher.update_bool(needs_global_requires);
        if needs_global_requires {
            hasher.update_digest(global_digest);
        }

        keys.insert(shader.name.clone(), hasher.finish());
    }
    keys
}

/// Hit/miss counters recorded by one incremental build pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CacheStats {
    /// Number of shaders satisfied directly from the on-disk incremental cache.
    pub(super) hits: usize,
    /// Number of shaders validated and reflected freshly during this pass.
    pub(super) misses: usize,
}

/// One cached validation/reflection record for a single shader stem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CachedShaderEntry {
    pub(super) name: String,
    pub(super) digest: ContentDigest,
    /// `Some` for top-level kernels; `None` for shared `include/` fragments.
    pub(super) layouts: Option<KernelPointLayouts>,
}

/// On-disk per-module incremental build cache stored under `out_dir/.wgsl_tmpl_cache/`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct ShaderBuildCache {
    pub(super) entries: BTreeMap<String, CachedShaderEntry>,
}

impl ShaderBuildCache {
    /// Returns the path of the cache file for `module_name` inside `out_dir`.
    #[must_use]
    pub(super) fn path_for(out_dir: &Path, module_name: &str) -> PathBuf {
        out_dir
            .join(CACHE_DIR_NAME)
            .join(format!("{module_name}.{CACHE_FILE_EXTENSION}"))
    }

    /// Loads the cache from disk, returning an empty cache if missing, incompatible, or corrupt.
    #[must_use]
    pub(super) fn load(out_dir: &Path, module_name: &str) -> Self {
        let path = Self::path_for(out_dir, module_name);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) => {
                if err.kind() != io::ErrorKind::NotFound {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err,
                        "wgsl-tmpl: unreadable incremental build cache; rebuilding cold",
                    );
                }
                return Self::default();
            }
        };

        if let Some(cache) = codec::decode_cache(&bytes) {
            cache
        } else {
            tracing::debug!(
                path = %path.display(),
                byte_len = bytes.len(),
                "wgsl-tmpl: invalid or outdated incremental build cache; rebuilding cold",
            );
            Self::default()
        }
    }

    /// Looks up a validated cache entry matching both `name` and `digest`.
    #[must_use]
    pub(super) fn get(&self, name: &str, digest: ContentDigest) -> Option<&CachedShaderEntry> {
        self.entries
            .get(name)
            .filter(|entry| entry.digest == digest)
    }

    /// Inserts or updates a cached shader entry.
    pub(super) fn insert(&mut self, entry: CachedShaderEntry) {
        self.entries.insert(entry.name.clone(), entry);
    }

    /// Drops entries whose stems no longer exist in the shader directory.
    pub(super) fn retain_stems(&mut self, active: &BTreeSet<&str>) {
        self.entries
            .retain(|name, _| active.contains(name.as_str()));
    }

    /// Atomically writes this cache to disk via a temporary file + rename.
    pub(super) fn save(&self, out_dir: &Path, module_name: &str) -> io::Result<()> {
        let dir = out_dir.join(CACHE_DIR_NAME);
        fs::create_dir_all(&dir)?;
        let dest = Self::path_for(out_dir, module_name);
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            "{module_name}.{CACHE_FILE_EXTENSION}.tmp.{}.{seq}",
            std::process::id()
        ));
        let encoded = codec::encode_cache(self);
        fs::write(&tmp, encoded)?;
        if let Err(err) = fs::rename(&tmp, &dest) {
            if let Err(cleanup_err) = fs::remove_file(&tmp) {
                tracing::debug!(
                    path = %tmp.display(),
                    error = %cleanup_err,
                    "wgsl-tmpl: failed cleaning up temporary cache file after rename error",
                );
            }
            return Err(err);
        }
        Ok(())
    }
}
