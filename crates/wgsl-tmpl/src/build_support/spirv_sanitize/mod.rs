//! Pure-Rust SPIR-V word-stream normalizer and validator enforcing Khronos
//! `VUID-StandaloneSpirv-None-10684` explicit-layout rules.
//!
//! `naga::back::spv::write_vec` unconditionally decorates every `OpTypeArray` with
//! `OpDecorate ArrayStride` and every `OpTypeStruct` member with `OpMemberDecorate Offset`
//! (plus `ColMajor`/`MatrixStride`), even when instantiated in non-explicit-layout storage
//! classes (`Workgroup` without `WorkgroupMemoryExplicitLayoutKHR` + `Block`, `Private`, and
//! `Function`). Khronos SPIRV-Tools (`spirv-val >= 2025.x`) rejects such modules under
//! `VUID-StandaloneSpirv-None-10684`.
//!
//! [`strip_workgroup_array_strides`] strips layout decorations from non-shared local/workgroup
//! types in place and clones shared composite types into fresh undecorated SPIR-V IDs while
//! keeping `StorageBuffer`/`Uniform`/`PushConstant`/`PhysicalStorageBuffer` layout decorations
//! 100% intact.

mod parse;

use std::collections::{BTreeMap, BTreeSet};

use parse::{
    CompositeDef, ConstDef, OP_ACCESS_CHAIN, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONSTANT_COMPOSITE, OP_CONSTANT_NULL, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_COPY_OBJECT,
    OP_DECORATE, OP_FUNCTION_PARAMETER, OP_GROUP_DECORATE, OP_GROUP_MEMBER_DECORATE,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_IN_BOUNDS_PTR_ACCESS_CHAIN, OP_LOAD, OP_MEMBER_DECORATE, OP_PHI,
    OP_PTR_ACCESS_CHAIN, OP_SELECT, OP_SPEC_CONSTANT_COMPOSITE, OP_STORE, OP_TYPE_ARRAY,
    OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_UNDEF, OP_VARIABLE, ParsedSpirv,
    RawInst, SPIRV_BOUND_INDEX, decoration_name, encode_fixed_op, encode_var_op,
    is_member_layout_decoration, is_type_layout_decoration, parse_spirv, storage_class_name,
};
pub use parse::{
    DECORATION_ARRAY_STRIDE, DECORATION_MATRIX_STRIDE, DECORATION_OFFSET, SPIRV_HEADER_WORDS,
    STORAGE_CLASS_FUNCTION, STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER, STORAGE_CLASS_PRIVATE,
    STORAGE_CLASS_PUSH_CONSTANT, STORAGE_CLASS_STORAGE_BUFFER, STORAGE_CLASS_UNIFORM,
    STORAGE_CLASS_WORKGROUP, SpirvSanitizeError,
};

struct IdAlloc {
    next: u32,
}

impl IdAlloc {
    fn alloc(&mut self) -> Result<u32, SpirvSanitizeError> {
        let id = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or(SpirvSanitizeError::IdBoundOverflow)?;
        Ok(id)
    }
}

struct CleanTypePlan<'a> {
    parsed: &'a ParsedSpirv,
    explicit: &'a BTreeSet<u32>,
    non_explicit: &'a BTreeSet<u32>,
    id_alloc: &'a mut IdAlloc,
    shared_clones: BTreeMap<u32, u32>,
    strip_in_place: BTreeSet<u32>,
    visited: BTreeSet<u32>,
}

impl CleanTypePlan<'_> {
    fn ensure_clean(&mut self, ty: u32) -> Result<(), SpirvSanitizeError> {
        if !self.visited.insert(ty) || !self.non_explicit.contains(&ty) {
            return Ok(());
        }
        let mut child_cloned = false;
        if let Some(comp) = self.parsed.composites.get(&ty) {
            for child in comp.children() {
                self.ensure_clean(child)?;
                if self.shared_clones.contains_key(&child) {
                    child_cloned = true;
                }
            }
        }
        let needs_clean = self.parsed.has_direct_layout_decoration(ty) || child_cloned;
        if !needs_clean {
            return Ok(());
        }
        if self.explicit.contains(&ty) || child_cloned {
            if matches!(
                self.parsed.composites.get(&ty),
                Some(
                    CompositeDef::Array { .. }
                        | CompositeDef::RuntimeArray { .. }
                        | CompositeDef::Struct { .. }
                )
            ) {
                let fresh = self.id_alloc.alloc()?;
                self.shared_clones.insert(ty, fresh);
            }
            if !self.explicit.contains(&ty) && self.parsed.has_direct_layout_decoration(ty) {
                self.strip_in_place.insert(ty);
            }
        } else {
            self.strip_in_place.insert(ty);
        }
        Ok(())
    }
}

fn emit_cloned_composite(
    out: &mut Vec<u32>,
    fresh_id: u32,
    comp: &CompositeDef,
    shared_clones: &BTreeMap<u32, u32>,
) -> Result<(), SpirvSanitizeError> {
    let map_ty = |id: u32| shared_clones.get(&id).copied().unwrap_or(id);
    match comp {
        CompositeDef::Array { elem_ty, len_id } => {
            out.extend_from_slice(&[
                encode_fixed_op(4, OP_TYPE_ARRAY),
                fresh_id,
                map_ty(*elem_ty),
                *len_id,
            ]);
        }
        CompositeDef::RuntimeArray { elem_ty } => {
            out.extend_from_slice(&[
                encode_fixed_op(3, OP_TYPE_RUNTIME_ARRAY),
                fresh_id,
                map_ty(*elem_ty),
            ]);
        }
        CompositeDef::Struct { member_tys } => {
            out.push(encode_var_op(
                member_tys.len().saturating_add(2),
                OP_TYPE_STRUCT,
            )?);
            out.push(fresh_id);
            for &m in member_tys {
                out.push(map_ty(m));
            }
        }
        CompositeDef::Matrix { .. } => {}
    }
    Ok(())
}

struct ConversionCtx<'a> {
    parsed: &'a ParsedSpirv,
    shared_clones: &'a BTreeMap<u32, u32>,
    id_alloc: &'a mut IdAlloc,
}

impl ConversionCtx<'_> {
    fn emit_extracted_list(
        &mut self,
        out: &mut Vec<u32>,
        src_val: u32,
        src_is_clean: bool,
        child_tys: &[u32],
    ) -> Result<Vec<u32>, SpirvSanitizeError> {
        let mut results = Vec::with_capacity(child_tys.len());
        for (idx, &child_ty) in child_tys.iter().enumerate() {
            let child_cloned = self.shared_clones.get(&child_ty).copied();
            let extracted_ty = if src_is_clean {
                child_cloned.unwrap_or(child_ty)
            } else {
                child_ty
            };
            let ext_id = self.id_alloc.alloc()?;
            let idx_u32 = u32::try_from(idx).map_err(|overflow_err| {
                SpirvSanitizeError::CompositeIndexOverflow {
                    index: idx,
                    source: overflow_err,
                }
            })?;
            out.extend_from_slice(&[
                encode_fixed_op(5, OP_COMPOSITE_EXTRACT),
                extracted_ty,
                ext_id,
                src_val,
                idx_u32,
            ]);
            if child_cloned.is_some() {
                let conv = self.id_alloc.alloc()?;
                self.emit(out, ext_id, child_ty, src_is_clean, conv)?;
                results.push(conv);
            } else {
                results.push(ext_id);
            }
        }
        Ok(results)
    }

    fn emit(
        &mut self,
        out: &mut Vec<u32>,
        src_val: u32,
        src_orig_ty: u32,
        src_is_clean: bool,
        dst_id: u32,
    ) -> Result<(), SpirvSanitizeError> {
        let dst_ty = if src_is_clean {
            src_orig_ty
        } else {
            self.shared_clones
                .get(&src_orig_ty)
                .copied()
                .unwrap_or(src_orig_ty)
        };
        match self.parsed.composites.get(&src_orig_ty) {
            Some(CompositeDef::Array { elem_ty, len_id }) => {
                let count = self.parsed.u32_constants.get(len_id).copied().ok_or(
                    SpirvSanitizeError::NonConstantSharedArrayCopy {
                        type_id: src_orig_ty,
                        length_id: *len_id,
                    },
                )?;
                let repeated = vec![*elem_ty; count];
                let elems = self.emit_extracted_list(out, src_val, src_is_clean, &repeated)?;
                out.push(encode_var_op(
                    elems.len().saturating_add(3),
                    OP_COMPOSITE_CONSTRUCT,
                )?);
                out.push(dst_ty);
                out.push(dst_id);
                out.extend_from_slice(&elems);
                Ok(())
            }
            Some(CompositeDef::Struct { member_tys }) => {
                let members = self.emit_extracted_list(out, src_val, src_is_clean, member_tys)?;
                out.push(encode_var_op(
                    members.len().saturating_add(3),
                    OP_COMPOSITE_CONSTRUCT,
                )?);
                out.push(dst_ty);
                out.push(dst_id);
                out.extend_from_slice(&members);
                Ok(())
            }
            _ => {
                out.extend_from_slice(&[
                    encode_fixed_op(4, OP_COPY_OBJECT),
                    dst_ty,
                    dst_id,
                    src_val,
                ]);
                Ok(())
            }
        }
    }
}

fn plan_cloned_constant(
    const_id: u32,
    parsed: &ParsedSpirv,
    shared_clones: &BTreeMap<u32, u32>,
    const_clones: &mut BTreeMap<u32, u32>,
    id_alloc: &mut IdAlloc,
) -> Result<usize, SpirvSanitizeError> {
    if const_clones.contains_key(&const_id) {
        return Ok(0);
    }
    let Some(cdef) = parsed.const_defs.get(&const_id) else {
        return Ok(0);
    };
    let mut sub_clones = 0usize;
    let orig_ty = match cdef {
        ConstDef::Null { ty } | ConstDef::Undef { ty } => *ty,
        ConstDef::Composite { ty, constituents } => {
            for &sub in constituents {
                sub_clones = sub_clones.saturating_add(plan_cloned_constant(
                    sub,
                    parsed,
                    shared_clones,
                    const_clones,
                    id_alloc,
                )?);
            }
            *ty
        }
    };
    if !shared_clones.contains_key(&orig_ty) {
        return Ok(sub_clones);
    }
    let fresh = id_alloc.alloc()?;
    const_clones.insert(const_id, fresh);
    Ok(sub_clones.saturating_add(1))
}

struct RewriteState<'a> {
    parsed: &'a ParsedSpirv,
    shared_clones: BTreeMap<u32, u32>,
    inverse_clones: BTreeMap<u32, u32>,
    strip_in_place: BTreeSet<u32>,
    rewritten_ptr_pointee: BTreeMap<u32, u32>,
    const_clones: BTreeMap<u32, u32>,
    ptr_value_types: BTreeMap<u32, u32>,
    id_alloc: IdAlloc,
    stripped_decorations: usize,
    out: Vec<u32>,
}

impl RewriteState<'_> {
    fn pointee_of(&self, ptr_id: u32) -> Option<u32> {
        self.ptr_value_types
            .get(&ptr_id)
            .and_then(|pty| self.rewritten_ptr_pointee.get(pty))
            .copied()
    }

    fn emit_conversion(
        &mut self,
        src_val: u32,
        src_orig_ty: u32,
        src_is_clean: bool,
        dst_id: u32,
    ) -> Result<(), SpirvSanitizeError> {
        let mut conv = ConversionCtx {
            parsed: self.parsed,
            shared_clones: &self.shared_clones,
            id_alloc: &mut self.id_alloc,
        };
        conv.emit(&mut self.out, src_val, src_orig_ty, src_is_clean, dst_id)
    }

    fn rewrite_annotation(
        &mut self,
        inst: RawInst,
        s: &[u32],
        total_words: usize,
    ) -> Result<bool, SpirvSanitizeError> {
        match (inst.opcode, s) {
            (OP_DECORATE, [_, target, dec, ..])
                if self.strip_in_place.contains(target) && is_type_layout_decoration(*dec) =>
            {
                self.stripped_decorations += 1;
                Ok(true)
            }
            (OP_MEMBER_DECORATE, [_, struct_ty, _member, dec, ..])
                if self.strip_in_place.contains(struct_ty) && is_member_layout_decoration(*dec) =>
            {
                self.stripped_decorations += 1;
                Ok(true)
            }
            (OP_GROUP_DECORATE, [_, grp, targets @ ..])
                if self.parsed.decorated_layout_types.contains_key(grp) =>
            {
                let kept: Vec<u32> = targets
                    .iter()
                    .copied()
                    .filter(|t| !self.strip_in_place.contains(t))
                    .collect();
                self.stripped_decorations += targets.len().saturating_sub(kept.len());
                if !kept.is_empty() {
                    self.out.push(encode_var_op(
                        kept.len().saturating_add(2),
                        OP_GROUP_DECORATE,
                    )?);
                    self.out.push(*grp);
                    self.out.extend_from_slice(&kept);
                }
                Ok(true)
            }
            (OP_GROUP_MEMBER_DECORATE, [_, grp, pairs @ ..])
                if self.parsed.decorated_layout_types.contains_key(grp) =>
            {
                let mut kept = Vec::new();
                let (chunks, rem) = pairs.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(SpirvSanitizeError::MalformedInstruction {
                        offset: inst.offset,
                        opcode: inst.opcode,
                        word_count: inst.word_count,
                        total_words,
                    });
                }
                for &[struct_ty, member] in chunks {
                    if self.strip_in_place.contains(&struct_ty) {
                        self.stripped_decorations += 1;
                    } else {
                        kept.extend_from_slice(&[struct_ty, member]);
                    }
                }
                if !kept.is_empty() {
                    self.out.push(encode_var_op(
                        kept.len().saturating_add(2),
                        OP_GROUP_MEMBER_DECORATE,
                    )?);
                    self.out.push(*grp);
                    self.out.extend_from_slice(&kept);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn rewrite_memory_op(&mut self, opcode: u16, s: &[u32]) -> Result<bool, SpirvSanitizeError> {
        if self.shared_clones.is_empty() {
            return Ok(false);
        }
        match (opcode, s) {
            (OP_LOAD, [w0, res_ty, res_id, ptr_id, tail @ ..]) => {
                if self.rewritten_ptr_pointee.contains_key(res_ty) {
                    self.ptr_value_types.insert(*res_id, *res_ty);
                }
                if let Some(clean_ty) = self.pointee_of(*ptr_id)
                    && clean_ty != *res_ty
                    && self.inverse_clones.get(&clean_ty) == Some(res_ty)
                {
                    let raw_id = self.id_alloc.alloc()?;
                    self.out
                        .extend_from_slice(&[*w0, clean_ty, raw_id, *ptr_id]);
                    self.out.extend_from_slice(tail);
                    self.emit_conversion(raw_id, *res_ty, true, *res_id)?;
                } else {
                    self.out.extend_from_slice(s);
                }
                Ok(true)
            }
            (OP_STORE, [w0, ptr_id, obj_id, tail @ ..]) => {
                if let Some(clean_ty) = self.pointee_of(*ptr_id)
                    && let Some(&orig_ty) = self.inverse_clones.get(&clean_ty)
                {
                    let conv_id = self.id_alloc.alloc()?;
                    self.emit_conversion(*obj_id, orig_ty, false, conv_id)?;
                    self.out.extend_from_slice(&[*w0, *ptr_id, conv_id]);
                    self.out.extend_from_slice(tail);
                } else {
                    self.out.extend_from_slice(s);
                }
                Ok(true)
            }
            (OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED, [_, dst_ptr, src_ptr, ..]) => {
                let split_pair = match (self.pointee_of(*src_ptr), self.pointee_of(*dst_ptr)) {
                    (Some(sp), Some(dp)) if sp != dp => {
                        if let Some(&orig) = self.inverse_clones.get(&sp) {
                            (orig == dp).then_some((sp, orig, true))
                        } else if let Some(&orig) = self.inverse_clones.get(&dp) {
                            (orig == sp).then_some((sp, orig, false))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((load_ty, orig_ty, src_is_clean)) = split_pair {
                    let loaded = self.id_alloc.alloc()?;
                    let converted = self.id_alloc.alloc()?;
                    self.out.extend_from_slice(&[
                        encode_fixed_op(4, OP_LOAD),
                        load_ty,
                        loaded,
                        *src_ptr,
                    ]);
                    self.emit_conversion(loaded, orig_ty, src_is_clean, converted)?;
                    self.out.extend_from_slice(&[
                        encode_fixed_op(3, OP_STORE),
                        *dst_ptr,
                        converted,
                    ]);
                } else {
                    self.out.extend_from_slice(s);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn rewrite_inst(&mut self, inst: RawInst, words: &[u32]) -> Result<(), SpirvSanitizeError> {
        let s = inst.slice(words);
        if self.rewrite_annotation(inst, s, words.len())?
            || self.rewrite_memory_op(inst.opcode, s)?
        {
            return Ok(());
        }
        match (inst.opcode, s) {
            (OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY | OP_TYPE_STRUCT, [_, ty_id, ..]) => {
                self.out.extend_from_slice(s);
                if let (Some(&fresh), Some(comp)) = (
                    self.shared_clones.get(ty_id),
                    self.parsed.composites.get(ty_id),
                ) {
                    emit_cloned_composite(&mut self.out, fresh, comp, &self.shared_clones)?;
                }
            }
            (OP_TYPE_POINTER, [w0, ptr_id, sc, pt]) => {
                let updated = self
                    .rewritten_ptr_pointee
                    .get(ptr_id)
                    .copied()
                    .unwrap_or(*pt);
                self.out.extend_from_slice(&[*w0, *ptr_id, *sc, updated]);
            }
            (OP_CONSTANT_NULL | OP_UNDEF, [_, ty_id, res_id]) => {
                self.out.extend_from_slice(s);
                if let (Some(&fresh_c), Some(&fresh_ty)) =
                    (self.const_clones.get(res_id), self.shared_clones.get(ty_id))
                {
                    self.out.extend_from_slice(&[
                        encode_fixed_op(3, inst.opcode),
                        fresh_ty,
                        fresh_c,
                    ]);
                }
                if self.rewritten_ptr_pointee.contains_key(ty_id) {
                    self.ptr_value_types.insert(*res_id, *ty_id);
                }
            }
            (OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE, [_, ty_id, res_id, subs @ ..]) => {
                self.out.extend_from_slice(s);
                if let (Some(&fresh_c), Some(&fresh_ty)) =
                    (self.const_clones.get(res_id), self.shared_clones.get(ty_id))
                {
                    self.out.push(encode_var_op(s.len(), inst.opcode)?);
                    self.out.push(fresh_ty);
                    self.out.push(fresh_c);
                    for &sub in subs {
                        self.out
                            .push(self.const_clones.get(&sub).copied().unwrap_or(sub));
                    }
                }
            }
            (OP_VARIABLE, [w0, ptr_ty, var_id, sc, rest @ ..]) => {
                self.ptr_value_types.insert(*var_id, *ptr_ty);
                if let [init_id, tail @ ..] = rest
                    && let Some(&fresh_init) = self.const_clones.get(init_id)
                    && self
                        .parsed
                        .pointers
                        .get(ptr_ty)
                        .is_some_and(|&(psc, pt)| self.parsed.is_non_explicit_pointer(psc, pt))
                {
                    self.out
                        .extend_from_slice(&[*w0, *ptr_ty, *var_id, *sc, fresh_init]);
                    self.out.extend_from_slice(tail);
                } else {
                    self.out.extend_from_slice(s);
                }
            }
            (
                OP_FUNCTION_PARAMETER
                | OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                | OP_COPY_OBJECT
                | OP_SELECT
                | OP_PHI,
                [_, res_ty, res_id, ..],
            ) => {
                if self.rewritten_ptr_pointee.contains_key(res_ty) {
                    self.ptr_value_types.insert(*res_id, *res_ty);
                }
                self.out.extend_from_slice(s);
            }
            _ => self.out.extend_from_slice(s),
        }
        Ok(())
    }
}

/// Strips forbidden layout decorations from `Workgroup`, `Private`, and `Function` SPIR-V types.
///
/// Composite types shared with `StorageBuffer`, `Uniform`, `PushConstant`, or
/// `PhysicalStorageBuffer` are split into fresh undecorated IDs so interface buffer layouts stay
/// intact (`VUID-StandaloneSpirv-None-10684`). Returns the number of stripped
/// decorations plus cloned shared composite types (`0` when no changes were needed).
///
/// # Errors
///
/// Returns [`SpirvSanitizeError`] if `words` is malformed or ID allocation overflows `u32::MAX`.
pub fn strip_workgroup_array_strides(words: &mut Vec<u32>) -> Result<usize, SpirvSanitizeError> {
    let parsed = parse_spirv(words)?;
    let explicit = parsed.explicit_type_closure();
    let non_explicit = parsed.non_explicit_type_closure(&explicit);

    let mut id_alloc = IdAlloc { next: parsed.bound };
    let (shared_clones, strip_in_place) = {
        let mut plan = CleanTypePlan {
            parsed: &parsed,
            explicit: &explicit,
            non_explicit: &non_explicit,
            id_alloc: &mut id_alloc,
            shared_clones: BTreeMap::new(),
            strip_in_place: BTreeSet::new(),
            visited: BTreeSet::new(),
        };
        for &ty in &non_explicit {
            plan.ensure_clean(ty)?;
        }
        (plan.shared_clones, plan.strip_in_place)
    };

    if shared_clones.is_empty() && strip_in_place.is_empty() {
        return Ok(0);
    }

    let inverse_clones: BTreeMap<u32, u32> = shared_clones.iter().map(|(&k, &v)| (v, k)).collect();

    let mut rewritten_ptr_pointee = BTreeMap::new();
    for (&ptr_ty, &(sc, pointee)) in &parsed.pointers {
        let updated = if parsed.is_non_explicit_pointer(sc, pointee) {
            shared_clones.get(&pointee).copied().unwrap_or(pointee)
        } else {
            pointee
        };
        rewritten_ptr_pointee.insert(ptr_ty, updated);
    }

    let mut const_clones = BTreeMap::new();
    let mut planned_const_clones = 0usize;
    if !shared_clones.is_empty() {
        for &inst in &parsed.insts {
            if inst.opcode == OP_VARIABLE
                && let [_, ptr_ty, _var, _sc, init_id, ..] = inst.slice(words)
                && parsed
                    .pointers
                    .get(ptr_ty)
                    .is_some_and(|&(sc, pt)| parsed.is_non_explicit_pointer(sc, pt))
            {
                planned_const_clones = planned_const_clones.saturating_add(plan_cloned_constant(
                    *init_id,
                    &parsed,
                    &shared_clones,
                    &mut const_clones,
                    &mut id_alloc,
                )?);
            }
        }
    }
    if planned_const_clones > 0 {
        tracing::trace!(
            planned_const_clones,
            "planned cloned SPIR-V composite constants for non-explicit storage classes"
        );
    }

    let mut out = Vec::with_capacity(words.len().saturating_add(shared_clones.len() * 8));
    if let Some(header) = words.get(..SPIRV_HEADER_WORDS) {
        out.extend_from_slice(header);
    }

    let mut state = RewriteState {
        parsed: &parsed,
        shared_clones,
        inverse_clones,
        strip_in_place,
        rewritten_ptr_pointee,
        const_clones,
        ptr_value_types: BTreeMap::new(),
        id_alloc,
        stripped_decorations: 0,
        out,
    };
    for &inst in &parsed.insts {
        state.rewrite_inst(inst, words)?;
    }

    if let Some(bound_slot) = state.out.get_mut(SPIRV_BOUND_INDEX) {
        *bound_slot = state.id_alloc.next;
    }
    let total_changes = state
        .stripped_decorations
        .saturating_add(state.shared_clones.len());
    *words = state.out;
    Ok(total_changes)
}

fn collect_storage_class_layout_violations(
    parsed: &ParsedSpirv,
    include_private_and_function: bool,
) -> Vec<String> {
    let target_classes: &[u32] = if include_private_and_function {
        &[
            STORAGE_CLASS_WORKGROUP,
            STORAGE_CLASS_PRIVATE,
            STORAGE_CLASS_FUNCTION,
        ]
    } else {
        &[STORAGE_CLASS_WORKGROUP]
    };

    let mut violations = Vec::new();
    for &target_sc in target_classes {
        let mut seeds = Vec::new();
        for &(sc, pointee) in parsed.pointers.values() {
            if sc == target_sc && parsed.is_non_explicit_pointer(sc, pointee) {
                seeds.push(pointee);
            }
        }
        for &(ptr_ty, _var_id, sc) in &parsed.variables {
            if sc == target_sc
                && let Some(&(_psc, pointee)) = parsed.pointers.get(&ptr_ty)
                && parsed.is_non_explicit_pointer(sc, pointee)
            {
                seeds.push(pointee);
            }
        }
        if seeds.is_empty() {
            continue;
        }
        let sc_label = storage_class_name(target_sc);
        for ty in parsed.expand_closure(seeds) {
            if let Some(decs) = parsed.decorated_layout_types.get(&ty) {
                for &dec in decs {
                    violations.push(format!(
                        "VUID-StandaloneSpirv-None-10684: type %{ty} reachable from StorageClass::{sc_label} ({target_sc}) carries forbidden OpDecorate {} ({dec})",
                        decoration_name(dec)
                    ));
                }
            }
            if let Some(mdecs) = parsed.member_layout_types.get(&ty) {
                for &(member, dec) in mdecs {
                    violations.push(format!(
                        "VUID-StandaloneSpirv-None-10684: struct %{ty} member {member} reachable from StorageClass::{sc_label} ({target_sc}) carries forbidden OpMemberDecorate {} ({dec})",
                        decoration_name(dec)
                    ));
                }
            }
        }
    }
    violations
}

/// Rejects SPIR-V modules with `ArrayStride`, `MatrixStride`, or `Offset` on `Workgroup` types.
///
/// Deterministically enforces Khronos `VUID-StandaloneSpirv-None-10684` even when an older host
/// `spirv-val` binary is installed (`L192.B`). Explicit layout is allowed on `Workgroup` only when
/// `WorkgroupMemoryExplicitLayoutKHR` is declared on a `Block`-decorated struct.
///
/// # Errors
///
/// Returns every conformance violation (or SPIR-V parse error) encountered.
pub fn audit_no_workgroup_layout_decorations(spirv_words: &[u32]) -> Result<(), Vec<String>> {
    let parsed = parse_spirv(spirv_words).map_err(|err| vec![err.to_string()])?;
    let violations = collect_storage_class_layout_violations(&parsed, false);
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Rejects SPIR-V modules with explicit layout decorations on `Workgroup`, `Private`, or `Function` types.
///
/// # Errors
///
/// Returns every conformance violation (or SPIR-V parse error) encountered.
pub fn audit_no_non_explicit_layout_decorations(spirv_words: &[u32]) -> Result<(), Vec<String>> {
    let parsed = parse_spirv(spirv_words).map_err(|err| vec![err.to_string()])?;
    let violations = collect_storage_class_layout_violations(&parsed, true);
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}
