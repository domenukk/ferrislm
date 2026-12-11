//! Bounds-checked, checksum-protected binary wire codec for [`ShaderBuildCache`].

use std::collections::BTreeMap;

use super::{
    CACHE_FORMAT_VERSION, CachedShaderEntry, ContentDigest, OPTION_NONE, OPTION_SOME,
    ShaderBuildCache, payload_checksum,
};
use crate::reflect::{
    BindingAccess, BindingSlot, KernelPointLayouts, PrecompiledPointData, ReflectedRustField,
    ReflectedRustStruct, ReflectedShaderLayout, ShaderStage,
};

/// Magic header identifying a `wgsl-tmpl` incremental cache file.
const CACHE_MAGIC: &[u8; 8] = b"WGTMC001";

/// Length in bytes of the trailing FNV-1a-128 integrity checksum.
const CHECKSUM_BYTES: usize = 16;

/// Defensive cap on any single decoded string in a cache file (64 MiB).
const MAX_CACHE_STRING_BYTES: usize = 64 * 1024 * 1024;

/// Defensive cap on any single decoded collection length in a cache file.
const MAX_CACHE_COLLECTION_LEN: usize = 1_000_000;

/// Wire discriminant tags for [`BindingAccess`].
const ACCESS_TAG_STORAGE_READ: u8 = 0;
const ACCESS_TAG_STORAGE_READ_WRITE: u8 = 1;
const ACCESS_TAG_UNIFORM: u8 = 2;
const ACCESS_TAG_TEXTURE: u8 = 3;
const ACCESS_TAG_STORAGE_TEXTURE: u8 = 4;
const ACCESS_TAG_SAMPLER: u8 = 5;

/// Wire discriminant tags for [`ShaderStage`].
const STAGE_TAG_COMPUTE: u8 = 0;
const STAGE_TAG_VERTEX: u8 = 1;
const STAGE_TAG_FRAGMENT: u8 = 2;

/// Binary encoder for [`ShaderBuildCache`].
struct Encoder {
    buf: Vec<u8>,
}

impl Encoder {
    #[must_use]
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn write_u128(&mut self, value: u128) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(super::usize_to_u64(value));
    }

    fn write_str(&mut self, value: &str) {
        self.write_usize(value.len());
        self.buf.extend_from_slice(value.as_bytes());
    }

    fn write_opt_str(&mut self, value: Option<&str>) {
        match value {
            Some(s) => {
                self.write_u8(OPTION_SOME);
                self.write_str(s);
            }
            None => self.write_u8(OPTION_NONE),
        }
    }

    fn write_binding_slot(&mut self, slot: BindingSlot) {
        self.write_u32(slot.group);
        self.write_u32(slot.binding);
        let access_tag = match slot.access {
            BindingAccess::StorageRead => ACCESS_TAG_STORAGE_READ,
            BindingAccess::StorageReadWrite => ACCESS_TAG_STORAGE_READ_WRITE,
            BindingAccess::Uniform => ACCESS_TAG_UNIFORM,
            BindingAccess::Texture => ACCESS_TAG_TEXTURE,
            BindingAccess::StorageTexture => ACCESS_TAG_STORAGE_TEXTURE,
            BindingAccess::Sampler => ACCESS_TAG_SAMPLER,
        };
        self.write_u8(access_tag);
    }

    fn write_rust_struct(&mut self, s: &ReflectedRustStruct) {
        self.write_str(&s.wgsl_name);
        self.write_str(&s.rust_name);
        self.write_usize(s.fields.len());
        for field in &s.fields {
            self.write_str(&field.ident);
            self.write_str(&field.ty);
            self.write_str(&field.doc);
        }
        self.write_usize(s.size);
        self.write_usize(s.align);
        self.write_bool(s.has_floats);
    }

    fn write_shader_layout(&mut self, layout: &ReflectedShaderLayout) {
        self.write_usize(layout.bindings.len());
        for &slot in &layout.bindings {
            self.write_binding_slot(slot);
        }
        self.write_usize(layout.named_bindings.len());
        for (name, slot) in &layout.named_bindings {
            self.write_str(name);
            self.write_binding_slot(*slot);
        }
        self.write_usize(layout.push_constant_bytes);
        self.write_opt_str(layout.push_constant_ty.as_deref());
        self.write_usize(layout.structs.len());
        for s in &layout.structs {
            self.write_rust_struct(s);
        }
        self.write_usize(layout.entry_points.len());
        for ep in &layout.entry_points {
            self.write_str(ep);
        }
        self.write_usize(layout.entry_point_stages.len());
        for (ep, stage) in &layout.entry_point_stages {
            self.write_str(ep);
            self.write_shader_stage(*stage);
        }
        self.write_usize(layout.wesl_imports.len());
        for imp in &layout.wesl_imports {
            self.write_str(imp);
        }
        self.write_usize(layout.wesl_features.len());
        for feat in &layout.wesl_features {
            self.write_str(feat);
        }
    }

    fn write_shader_stage(&mut self, stage: ShaderStage) {
        let tag = match stage {
            ShaderStage::Compute => STAGE_TAG_COMPUTE,
            ShaderStage::Vertex => STAGE_TAG_VERTEX,
            ShaderStage::Fragment => STAGE_TAG_FRAGMENT,
        };
        self.write_u8(tag);
    }

    fn write_precompiled_point(&mut self, pt: &PrecompiledPointData) {
        self.write_str(&pt.vulkan_source);
        self.write_str(&pt.webgpu_source);
        self.write_opt_str(pt.wesl_source.as_deref());
        self.write_opt_str(pt.msl_source.as_deref());
        self.write_opt_str(pt.glsl_source.as_deref());
        self.write_bool(pt.has_push_constants);
    }

    fn write_kernel_layouts(&mut self, layouts: &KernelPointLayouts) {
        self.write_shader_layout(&layouts.primary);
        self.write_usize(layouts.primary_named_bindings.len());
        for (name, slot) in &layouts.primary_named_bindings {
            self.write_str(name);
            self.write_binding_slot(*slot);
        }
        self.write_usize(layouts.points.len());
        for pt in &layouts.points {
            self.write_shader_layout(pt);
        }
        self.write_usize(layouts.precompiled_points.len());
        for pre in &layouts.precompiled_points {
            self.write_precompiled_point(pre);
        }
        self.write_usize(layouts.entry_points.len());
        for ep in &layouts.entry_points {
            self.write_str(ep);
        }
        self.write_usize(layouts.entry_point_stages.len());
        for (ep, stage) in &layouts.entry_point_stages {
            self.write_str(ep);
            self.write_shader_stage(*stage);
        }
        self.write_usize(layouts.wesl_imports.len());
        for imp in &layouts.wesl_imports {
            self.write_str(imp);
        }
        self.write_usize(layouts.wesl_features.len());
        for feat in &layouts.wesl_features {
            self.write_str(feat);
        }
        self.write_usize(layouts.point_required_features.len());
        for &feat in &layouts.point_required_features {
            self.write_u32(feat.bits());
        }
        self.write_usize(layouts.point_webgpu_features.len());
        for &feat in &layouts.point_webgpu_features {
            self.write_u32(feat.bits());
        }
        self.write_bool(layouts.has_portable_fallback);
        self.write_usize(layouts.declared_type_names.len());
        for name in &layouts.declared_type_names {
            self.write_str(name);
        }
    }
}

/// Encodes `cache` into a checksum-protected binary buffer.
#[must_use]
pub(super) fn encode_cache(cache: &ShaderBuildCache) -> Vec<u8> {
    let mut enc = Encoder::new();
    enc.buf.extend_from_slice(CACHE_MAGIC);
    enc.write_u32(CACHE_FORMAT_VERSION);
    enc.write_str(env!("CARGO_PKG_VERSION"));
    enc.write_usize(cache.entries.len());
    for entry in cache.entries.values() {
        enc.write_str(&entry.name);
        enc.write_u128(entry.digest.hash_128);
        enc.write_u64(entry.digest.byte_len);
        match &entry.layouts {
            Some(layouts) => {
                enc.write_u8(OPTION_SOME);
                enc.write_kernel_layouts(layouts);
            }
            None => enc.write_u8(OPTION_NONE),
        }
    }
    let checksum = payload_checksum(&enc.buf);
    enc.write_u128(checksum);
    enc.buf
}

/// Strongly-typed decode outcome for an optional string field (avoids `Option<Option<String>>`).
enum DecodedOptStr {
    Absent,
    Present(String),
}

impl DecodedOptStr {
    #[must_use]
    fn into_option(self) -> Option<String> {
        match self {
            Self::Absent => None,
            Self::Present(value) => Some(value),
        }
    }
}

/// Bounds-checked binary decoder for [`ShaderBuildCache`] (zero panics or indexing).
struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    #[must_use]
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn take_array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let slice = self.take(N)?;
        match <[u8; N]>::try_from(slice) {
            Ok(arr) => Some(arr),
            Err(err) => {
                tracing::debug!(error = %err, expected = N, "wgsl-tmpl: cache array slice conversion failed");
                None
            }
        }
    }

    #[must_use]
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Option<u8> {
        self.take(1)?.first().copied()
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take_array::<4>()?))
    }

    fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take_array::<8>()?))
    }

    fn read_u128(&mut self) -> Option<u128> {
        Some(u128::from_le_bytes(self.take_array::<16>()?))
    }

    fn read_usize(&mut self) -> Option<usize> {
        let raw = self.read_u64()?;
        match usize::try_from(raw) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::debug!(error = %err, raw, "wgsl-tmpl: cache length exceeds host usize");
                None
            }
        }
    }

    fn read_collection_len(&mut self) -> Option<usize> {
        let len = self.read_usize()?;
        if len > MAX_CACHE_COLLECTION_LEN || len > self.remaining() {
            return None;
        }
        Some(len)
    }

    fn read_str(&mut self) -> Option<String> {
        let len = self.read_usize()?;
        if len > MAX_CACHE_STRING_BYTES || len > self.remaining() {
            return None;
        }
        let raw = self.take(len)?;
        match std::str::from_utf8(raw) {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "wgsl-tmpl: non-UTF-8 string in build cache");
                None
            }
        }
    }

    fn read_opt_str(&mut self) -> Option<DecodedOptStr> {
        match self.read_u8()? {
            OPTION_NONE => Some(DecodedOptStr::Absent),
            OPTION_SOME => Some(DecodedOptStr::Present(self.read_str()?)),
            _ => None,
        }
    }

    fn read_binding_slot(&mut self) -> Option<BindingSlot> {
        let group = self.read_u32()?;
        let binding = self.read_u32()?;
        let access = match self.read_u8()? {
            ACCESS_TAG_STORAGE_READ => BindingAccess::StorageRead,
            ACCESS_TAG_STORAGE_READ_WRITE => BindingAccess::StorageReadWrite,
            ACCESS_TAG_UNIFORM => BindingAccess::Uniform,
            ACCESS_TAG_TEXTURE => BindingAccess::Texture,
            ACCESS_TAG_STORAGE_TEXTURE => BindingAccess::StorageTexture,
            ACCESS_TAG_SAMPLER => BindingAccess::Sampler,
            _ => return None,
        };
        Some(BindingSlot {
            group,
            binding,
            access,
        })
    }

    fn read_rust_struct(&mut self) -> Option<ReflectedRustStruct> {
        let wgsl_name = self.read_str()?;
        let rust_name = self.read_str()?;
        let field_count = self.read_collection_len()?;
        let mut fields = Vec::with_capacity(field_count);
        for _ in 0..field_count {
            fields.push(ReflectedRustField {
                ident: self.read_str()?,
                ty: self.read_str()?,
                doc: self.read_str()?,
            });
        }
        let size = self.read_usize()?;
        let align = self.read_usize()?;
        let has_floats = self.read_bool()?;
        Some(ReflectedRustStruct {
            wgsl_name,
            rust_name,
            fields,
            size,
            align,
            has_floats,
        })
    }

    fn read_shader_layout(&mut self) -> Option<ReflectedShaderLayout> {
        let binding_count = self.read_collection_len()?;
        let mut bindings = Vec::with_capacity(binding_count);
        for _ in 0..binding_count {
            bindings.push(self.read_binding_slot()?);
        }
        let named_count = self.read_collection_len()?;
        let mut named_bindings = Vec::with_capacity(named_count);
        for _ in 0..named_count {
            named_bindings.push((self.read_str()?, self.read_binding_slot()?));
        }
        let push_constant_bytes = self.read_usize()?;
        let push_constant_ty = self.read_opt_str()?.into_option();
        let struct_count = self.read_collection_len()?;
        let mut structs = Vec::with_capacity(struct_count);
        for _ in 0..struct_count {
            structs.push(self.read_rust_struct()?);
        }
        let ep_count = self.read_collection_len()?;
        let mut entry_points = Vec::with_capacity(ep_count);
        for _ in 0..ep_count {
            entry_points.push(self.read_str()?);
        }
        let stage_count = self.read_collection_len()?;
        let mut entry_point_stages = Vec::with_capacity(stage_count);
        for _ in 0..stage_count {
            entry_point_stages.push((self.read_str()?, self.read_shader_stage()?));
        }
        let imp_count = self.read_collection_len()?;
        let mut wesl_imports = Vec::with_capacity(imp_count);
        for _ in 0..imp_count {
            wesl_imports.push(self.read_str()?);
        }
        let feat_count = self.read_collection_len()?;
        let mut wesl_features = Vec::with_capacity(feat_count);
        for _ in 0..feat_count {
            wesl_features.push(self.read_str()?);
        }
        Some(ReflectedShaderLayout {
            bindings,
            named_bindings,
            push_constant_bytes,
            push_constant_ty,
            structs,
            entry_points,
            entry_point_stages,
            wesl_imports,
            wesl_features,
        })
    }

    fn read_shader_stage(&mut self) -> Option<ShaderStage> {
        match self.read_u8()? {
            STAGE_TAG_COMPUTE => Some(ShaderStage::Compute),
            STAGE_TAG_VERTEX => Some(ShaderStage::Vertex),
            STAGE_TAG_FRAGMENT => Some(ShaderStage::Fragment),
            _ => None,
        }
    }

    fn read_precompiled_point(&mut self) -> Option<PrecompiledPointData> {
        Some(PrecompiledPointData {
            vulkan_source: self.read_str()?,
            webgpu_source: self.read_str()?,
            wesl_source: self.read_opt_str()?.into_option(),
            msl_source: self.read_opt_str()?.into_option(),
            glsl_source: self.read_opt_str()?.into_option(),
            has_push_constants: self.read_bool()?,
        })
    }

    fn read_kernel_layouts(&mut self) -> Option<KernelPointLayouts> {
        let primary = self.read_shader_layout()?;
        let named_count = self.read_collection_len()?;
        let mut primary_named_bindings = Vec::with_capacity(named_count);
        for _ in 0..named_count {
            primary_named_bindings.push((self.read_str()?, self.read_binding_slot()?));
        }
        let point_count = self.read_collection_len()?;
        let mut points = Vec::with_capacity(point_count);
        for _ in 0..point_count {
            points.push(self.read_shader_layout()?);
        }
        let pre_count = self.read_collection_len()?;
        let mut precompiled_points = Vec::with_capacity(pre_count);
        for _ in 0..pre_count {
            precompiled_points.push(self.read_precompiled_point()?);
        }
        let ep_count = self.read_collection_len()?;
        let mut entry_points = Vec::with_capacity(ep_count);
        for _ in 0..ep_count {
            entry_points.push(self.read_str()?);
        }
        let stage_count = self.read_collection_len()?;
        let mut entry_point_stages = Vec::with_capacity(stage_count);
        for _ in 0..stage_count {
            entry_point_stages.push((self.read_str()?, self.read_shader_stage()?));
        }
        let imp_count = self.read_collection_len()?;
        let mut wesl_imports = Vec::with_capacity(imp_count);
        for _ in 0..imp_count {
            wesl_imports.push(self.read_str()?);
        }
        let wf_count = self.read_collection_len()?;
        let mut wesl_features = Vec::with_capacity(wf_count);
        for _ in 0..wf_count {
            wesl_features.push(self.read_str()?);
        }
        let req_count = self.read_collection_len()?;
        let mut point_required_features = Vec::with_capacity(req_count);
        for _ in 0..req_count {
            point_required_features.push(crate::features::DeviceFeatures::from_bits_truncate(
                self.read_u32()?,
            ));
        }
        let wgpu_req_count = self.read_collection_len()?;
        let mut point_webgpu_features = Vec::with_capacity(wgpu_req_count);
        for _ in 0..wgpu_req_count {
            point_webgpu_features.push(crate::features::DeviceFeatures::from_bits_truncate(
                self.read_u32()?,
            ));
        }
        let has_portable_fallback = self.read_bool()?;
        let decl_count = self.read_collection_len()?;
        let mut declared_type_names = Vec::with_capacity(decl_count);
        for _ in 0..decl_count {
            declared_type_names.push(self.read_str()?);
        }
        Some(KernelPointLayouts {
            primary,
            primary_named_bindings,
            points,
            precompiled_points,
            entry_points,
            entry_point_stages,
            wesl_imports,
            wesl_features,
            point_required_features,
            point_webgpu_features,
            has_portable_fallback,
            declared_type_names,
        })
    }

    #[must_use]
    const fn is_exhausted(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

/// Decodes and integrity-checks a serialized [`ShaderBuildCache`].
#[must_use]
pub(super) fn decode_cache(bytes: &[u8]) -> Option<ShaderBuildCache> {
    let payload_len = bytes.len().checked_sub(CHECKSUM_BYTES)?;
    let payload = bytes.get(..payload_len)?;
    let checksum_slice = bytes.get(payload_len..)?;
    let expected_raw = match <[u8; CHECKSUM_BYTES]>::try_from(checksum_slice) {
        Ok(arr) => arr,
        Err(err) => {
            tracing::debug!(error = %err, "wgsl-tmpl: cache checksum slice length mismatch");
            return None;
        }
    };
    if payload_checksum(payload) != u128::from_le_bytes(expected_raw) {
        return None;
    }

    let mut dec = Decoder::new(payload);
    if dec.take(CACHE_MAGIC.len())? != CACHE_MAGIC {
        return None;
    }
    if dec.read_u32()? != CACHE_FORMAT_VERSION {
        return None;
    }
    if dec.read_str()? != env!("CARGO_PKG_VERSION") {
        return None;
    }

    let entry_count = dec.read_collection_len()?;
    let mut entries = BTreeMap::new();
    for _ in 0..entry_count {
        let name = dec.read_str()?;
        let hash_128 = dec.read_u128()?;
        let byte_len = dec.read_u64()?;
        let layouts = match dec.read_u8()? {
            OPTION_NONE => None,
            OPTION_SOME => Some(dec.read_kernel_layouts()?),
            _ => return None,
        };
        entries.insert(
            name.clone(),
            CachedShaderEntry {
                name,
                digest: ContentDigest { hash_128, byte_len },
                layouts,
            },
        );
    }

    dec.is_exhausted().then_some(ShaderBuildCache { entries })
}
