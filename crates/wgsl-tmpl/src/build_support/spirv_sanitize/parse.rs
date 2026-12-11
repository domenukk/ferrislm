//! SPIR-V word-stream parser, opcode/decoration constants, and storage-class reachability
//! closures backing [`super::strip_workgroup_array_strides`].

use std::collections::{BTreeMap, BTreeSet};

use super::super::prebake::SPIRV_MAGIC_WORD;

/// Number of 32-bit words in the mandatory SPIR-V module header.
pub const SPIRV_HEADER_WORDS: usize = 5;

pub(super) const SPIRV_BOUND_INDEX: usize = 3;
pub(super) const WORD_COUNT_SHIFT: u32 = 16;
const OPCODE_MASK: u32 = 0xFFFF;
const HIGH_WORD_SHIFT: u32 = 32;

// SPIR-V StorageClass discriminants (SPIR-V 1.6 Unified Spec §3.7).
const SC_INPUT: u32 = 1;
/// SPIR-V `StorageClass::Uniform` (`2`).
pub const STORAGE_CLASS_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
/// SPIR-V `StorageClass::Workgroup` (`4`).
pub const STORAGE_CLASS_WORKGROUP: u32 = 4;
/// SPIR-V `StorageClass::Private` (`6`).
pub const STORAGE_CLASS_PRIVATE: u32 = 6;
/// SPIR-V `StorageClass::Function` (`7`).
pub const STORAGE_CLASS_FUNCTION: u32 = 7;
/// SPIR-V `StorageClass::PushConstant` (`9`).
pub const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
/// SPIR-V `StorageClass::StorageBuffer` (`12`).
pub const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const SC_SHADER_RECORD_BUFFER_KHR: u32 = 5343;
/// SPIR-V `StorageClass::PhysicalStorageBuffer` (`5349`).
pub const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

// SPIR-V Capability discriminants (SPIR-V 1.6 Unified Spec §3.31).
const CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR: u32 = 4428;

// SPIR-V Decoration discriminants (SPIR-V 1.6 Unified Spec §3.20).
const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ROW_MAJOR: u32 = 4;
const DEC_COL_MAJOR: u32 = 5;
/// SPIR-V `Decoration::ArrayStride` (`6`).
pub const DECORATION_ARRAY_STRIDE: u32 = 6;
/// SPIR-V `Decoration::MatrixStride` (`7`).
pub const DECORATION_MATRIX_STRIDE: u32 = 7;
const DEC_GLSL_SHARED: u32 = 8;
const DEC_GLSL_PACKED: u32 = 9;
/// SPIR-V `Decoration::Offset` (`35`).
pub const DECORATION_OFFSET: u32 = 35;

// SPIR-V Opcode discriminants (SPIR-V 1.6 Unified Spec §3.32).
pub(super) const OP_UNDEF: u16 = 1;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_MATRIX: u16 = 24;
pub(super) const OP_TYPE_ARRAY: u16 = 28;
pub(super) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(super) const OP_TYPE_STRUCT: u16 = 30;
pub(super) const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
pub(super) const OP_CONSTANT_COMPOSITE: u16 = 44;
pub(super) const OP_CONSTANT_NULL: u16 = 46;
pub(super) const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
pub(super) const OP_FUNCTION_PARAMETER: u16 = 55;
pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_LOAD: u16 = 61;
pub(super) const OP_STORE: u16 = 62;
pub(super) const OP_COPY_MEMORY: u16 = 63;
pub(super) const OP_COPY_MEMORY_SIZED: u16 = 64;
pub(super) const OP_ACCESS_CHAIN: u16 = 65;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
pub(super) const OP_PTR_ACCESS_CHAIN: u16 = 67;
pub(super) const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;
pub(super) const OP_GROUP_DECORATE: u16 = 74;
pub(super) const OP_GROUP_MEMBER_DECORATE: u16 = 75;
pub(super) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(super) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_COPY_OBJECT: u16 = 83;
pub(super) const OP_SELECT: u16 = 169;
pub(super) const OP_PHI: u16 = 245;

/// Errors returned when parsing or normalizing a SPIR-V word stream.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpirvSanitizeError {
    /// Module has fewer than [`SPIRV_HEADER_WORDS`] words.
    #[error("SPIR-V stream truncated: got {word_count} words (minimum {SPIRV_HEADER_WORDS})")]
    HeaderTooShort {
        /// Actual word count supplied.
        word_count: usize,
    },
    /// First word does not equal [`SPIRV_MAGIC_WORD`] (`0x07230203`).
    #[error("invalid SPIR-V magic word {found:#010x} (expected {SPIRV_MAGIC_WORD:#010x})")]
    InvalidMagic {
        /// Actual first word encountered.
        found: u32,
    },
    /// Header ID bound is zero.
    #[error("SPIR-V header ID bound must be non-zero")]
    ZeroBound,
    /// Instruction declares zero word count or extends past end of buffer.
    #[error(
        "malformed SPIR-V instruction at word {offset}: opcode {opcode}, word_count {word_count}, total_words {total_words}"
    )]
    MalformedInstruction {
        /// Word offset of the malformed instruction.
        offset: usize,
        /// Decoded 16-bit opcode.
        opcode: u16,
        /// Decoded 16-bit instruction length in words.
        word_count: usize,
        /// Total module word count.
        total_words: usize,
    },
    /// Synthesized instruction exceeds the 16-bit SPIR-V word-count field (`65535`).
    #[error(
        "synthesized SPIR-V instruction opcode {opcode} exceeds u16 word count ({word_count}): {source}"
    )]
    InstructionLengthOverflow {
        /// SPIR-V opcode being encoded.
        opcode: u16,
        /// Requested word count.
        word_count: usize,
        /// Integer conversion error.
        #[source]
        source: std::num::TryFromIntError,
    },
    /// Composite member or element index exceeded `u32::MAX` while emitting `OpCompositeExtract`.
    #[error("SPIR-V composite index {index} overflowed u32::MAX: {source}")]
    CompositeIndexOverflow {
        /// Out-of-range composite index.
        index: usize,
        /// Integer conversion error.
        #[source]
        source: std::num::TryFromIntError,
    },
    /// Allocating a fresh SPIR-V result ID overflowed `u32::MAX`.
    #[error("SPIR-V header ID bound overflowed u32::MAX while cloning shared composite types")]
    IdBoundOverflow,
    /// Whole-array copy between shared explicit and non-explicit array lacks a constant length.
    #[error(
        "cannot synthesize whole-array conversion for shared SPIR-V array type %{type_id} with non-constant length %{length_id}"
    )]
    NonConstantSharedArrayCopy {
        /// Original array type ID.
        type_id: u32,
        /// Length operand ID on `OpTypeArray`.
        length_id: u32,
    },
}

#[derive(Clone, Copy)]
pub(super) struct RawInst {
    pub(super) offset: usize,
    pub(super) word_count: usize,
    pub(super) opcode: u16,
}

impl RawInst {
    pub(super) fn slice(self, words: &[u32]) -> &[u32] {
        words
            .get(self.offset..self.offset.saturating_add(self.word_count))
            .unwrap_or(&[])
    }
}

#[derive(Clone)]
pub(super) enum CompositeDef {
    Matrix { col_ty: u32 },
    Array { elem_ty: u32, len_id: u32 },
    RuntimeArray { elem_ty: u32 },
    Struct { member_tys: Vec<u32> },
}

impl CompositeDef {
    pub(super) fn children(&self) -> Vec<u32> {
        match self {
            Self::Matrix { col_ty } => vec![*col_ty],
            Self::Array { elem_ty, .. } | Self::RuntimeArray { elem_ty } => vec![*elem_ty],
            Self::Struct { member_tys } => member_tys.clone(),
        }
    }
}

#[derive(Clone)]
pub(super) enum ConstDef {
    Null { ty: u32 },
    Undef { ty: u32 },
    Composite { ty: u32, constituents: Vec<u32> },
}

#[derive(Default)]
pub(super) struct ParsedSpirv {
    pub(super) insts: Vec<RawInst>,
    pub(super) bound: u32,
    has_wg_explicit_layout_cap: bool,
    block_types: BTreeSet<u32>,
    group_decs: BTreeMap<u32, Vec<u32>>,
    pub(super) decorated_layout_types: BTreeMap<u32, Vec<u32>>,
    pub(super) member_layout_types: BTreeMap<u32, Vec<(u32, u32)>>,
    pub(super) composites: BTreeMap<u32, CompositeDef>,
    pub(super) pointers: BTreeMap<u32, (u32, u32)>,
    pub(super) u32_constants: BTreeMap<u32, usize>,
    pub(super) const_defs: BTreeMap<u32, ConstDef>,
    pub(super) variables: Vec<(u32, u32, u32)>,
}

pub(super) const fn encode_fixed_op(word_count: u16, opcode: u16) -> u32 {
    ((word_count as u32) << WORD_COUNT_SHIFT) | (opcode as u32)
}

pub(super) fn encode_var_op(word_count: usize, opcode: u16) -> Result<u32, SpirvSanitizeError> {
    let wc_u16 = u16::try_from(word_count).map_err(|overflow_err| {
        SpirvSanitizeError::InstructionLengthOverflow {
            opcode,
            word_count,
            source: overflow_err,
        }
    })?;
    Ok(encode_fixed_op(wc_u16, opcode))
}

pub(super) const fn is_type_layout_decoration(dec: u32) -> bool {
    matches!(
        dec,
        DEC_BLOCK
            | DEC_BUFFER_BLOCK
            | DECORATION_ARRAY_STRIDE
            | DECORATION_MATRIX_STRIDE
            | DEC_GLSL_SHARED
            | DEC_GLSL_PACKED
            | DECORATION_OFFSET
    )
}

pub(super) const fn is_member_layout_decoration(dec: u32) -> bool {
    matches!(
        dec,
        DECORATION_OFFSET
            | DECORATION_MATRIX_STRIDE
            | DEC_ROW_MAJOR
            | DEC_COL_MAJOR
            | DEC_GLSL_SHARED
            | DEC_GLSL_PACKED
    )
}

pub(super) const fn decoration_name(dec: u32) -> &'static str {
    match dec {
        DEC_BLOCK => "Block",
        DEC_BUFFER_BLOCK => "BufferBlock",
        DEC_ROW_MAJOR => "RowMajor",
        DEC_COL_MAJOR => "ColMajor",
        DECORATION_ARRAY_STRIDE => "ArrayStride",
        DECORATION_MATRIX_STRIDE => "MatrixStride",
        DEC_GLSL_SHARED => "GLSLShared",
        DEC_GLSL_PACKED => "GLSLPacked",
        DECORATION_OFFSET => "Offset",
        _ => "LayoutDecoration",
    }
}

pub(super) const fn storage_class_name(sc: u32) -> &'static str {
    match sc {
        STORAGE_CLASS_WORKGROUP => "Workgroup",
        STORAGE_CLASS_PRIVATE => "Private",
        STORAGE_CLASS_FUNCTION => "Function",
        _ => "NonExplicit",
    }
}

fn record_instruction(
    parsed: &mut ParsedSpirv,
    inst: RawInst,
    s: &[u32],
    total_words: usize,
) -> Result<(), SpirvSanitizeError> {
    match (inst.opcode, s) {
        (OP_CAPABILITY, [_, CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR, ..]) => {
            parsed.has_wg_explicit_layout_cap = true;
        }
        (OP_DECORATE, [_, target, dec, ..]) => {
            if matches!(*dec, DEC_BLOCK | DEC_BUFFER_BLOCK) {
                parsed.block_types.insert(*target);
            }
            if is_type_layout_decoration(*dec) {
                parsed
                    .decorated_layout_types
                    .entry(*target)
                    .or_default()
                    .push(*dec);
                parsed.group_decs.entry(*target).or_default().push(*dec);
            }
        }
        (OP_MEMBER_DECORATE, [_, struct_ty, member, dec, ..]) => {
            if is_member_layout_decoration(*dec) {
                parsed
                    .member_layout_types
                    .entry(*struct_ty)
                    .or_default()
                    .push((*member, *dec));
            }
        }
        (OP_GROUP_DECORATE, [_, grp, targets @ ..]) => {
            if let Some(decs) = parsed.group_decs.get(grp).cloned() {
                let has_blk = decs
                    .iter()
                    .any(|&d| matches!(d, DEC_BLOCK | DEC_BUFFER_BLOCK));
                for &target in targets {
                    if has_blk {
                        parsed.block_types.insert(target);
                    }
                    parsed
                        .decorated_layout_types
                        .entry(target)
                        .or_default()
                        .extend(decs.iter().copied());
                }
            }
        }
        (OP_GROUP_MEMBER_DECORATE, [_, grp, pairs @ ..]) => {
            let (chunks, rem) = pairs.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(SpirvSanitizeError::MalformedInstruction {
                    offset: inst.offset,
                    opcode: inst.opcode,
                    word_count: inst.word_count,
                    total_words,
                });
            }
            if let Some(decs) = parsed.group_decs.get(grp).cloned() {
                for &[struct_ty, member] in chunks {
                    for &dec in &decs {
                        if is_member_layout_decoration(dec) {
                            parsed
                                .member_layout_types
                                .entry(struct_ty)
                                .or_default()
                                .push((member, dec));
                        }
                    }
                }
            }
        }
        (OP_TYPE_MATRIX, [_, id, col_ty, _]) => {
            parsed
                .composites
                .insert(*id, CompositeDef::Matrix { col_ty: *col_ty });
        }
        (OP_TYPE_ARRAY, [_, id, elem_ty, len_id]) => {
            parsed.composites.insert(
                *id,
                CompositeDef::Array {
                    elem_ty: *elem_ty,
                    len_id: *len_id,
                },
            );
        }
        (OP_TYPE_RUNTIME_ARRAY, [_, id, elem_ty]) => {
            parsed
                .composites
                .insert(*id, CompositeDef::RuntimeArray { elem_ty: *elem_ty });
        }
        (OP_TYPE_STRUCT, [_, id, members @ ..]) => {
            parsed.composites.insert(
                *id,
                CompositeDef::Struct {
                    member_tys: members.to_vec(),
                },
            );
        }
        (OP_TYPE_POINTER, [_, id, sc, pointee]) => {
            parsed.pointers.insert(*id, (*sc, *pointee));
        }
        (OP_CONSTANT, [_, _ty, id, lo]) => match usize::try_from(*lo) {
            Ok(len) => {
                parsed.u32_constants.insert(*id, len);
            }
            Err(err) => {
                tracing::trace!(error = %err, lo, "32-bit SPIR-V constant exceeds usize");
            }
        },
        (OP_CONSTANT, [_, _ty, id, lo, hi]) => {
            let val64 = u64::from(*lo) | (u64::from(*hi) << HIGH_WORD_SHIFT);
            match usize::try_from(val64) {
                Ok(len) => {
                    parsed.u32_constants.insert(*id, len);
                }
                Err(err) => {
                    tracing::trace!(error = %err, val64, "64-bit SPIR-V constant exceeds usize");
                }
            }
        }
        (OP_CONSTANT_NULL, [_, ty, id]) => {
            parsed.const_defs.insert(*id, ConstDef::Null { ty: *ty });
        }
        (OP_UNDEF, [_, ty, id]) => {
            parsed.const_defs.insert(*id, ConstDef::Undef { ty: *ty });
        }
        (OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE, [_, ty, id, subs @ ..]) => {
            parsed.const_defs.insert(
                *id,
                ConstDef::Composite {
                    ty: *ty,
                    constituents: subs.to_vec(),
                },
            );
        }
        (OP_VARIABLE, [_, ptr_ty, var_id, sc, ..]) => {
            parsed.variables.push((*ptr_ty, *var_id, *sc));
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn parse_spirv(words: &[u32]) -> Result<ParsedSpirv, SpirvSanitizeError> {
    let &[magic, _version, _generator, bound, _schema, ..] = words else {
        return Err(SpirvSanitizeError::HeaderTooShort {
            word_count: words.len(),
        });
    };
    if magic != SPIRV_MAGIC_WORD {
        return Err(SpirvSanitizeError::InvalidMagic { found: magic });
    }
    if bound == 0 {
        return Err(SpirvSanitizeError::ZeroBound);
    }

    let mut parsed = ParsedSpirv {
        bound,
        ..ParsedSpirv::default()
    };

    let mut offset = SPIRV_HEADER_WORDS;
    while let Some(&w0) = words.get(offset) {
        let word_count = (w0 >> WORD_COUNT_SHIFT) as usize;
        let opcode = (w0 & OPCODE_MASK) as u16;
        let end = offset.saturating_add(word_count);
        let Some(s) = (word_count > 0).then(|| words.get(offset..end)).flatten() else {
            return Err(SpirvSanitizeError::MalformedInstruction {
                offset,
                opcode,
                word_count,
                total_words: words.len(),
            });
        };
        let inst = RawInst {
            offset,
            word_count,
            opcode,
        };
        record_instruction(&mut parsed, inst, s, words.len())?;
        parsed.insts.push(inst);
        offset = end;
    }

    Ok(parsed)
}

impl ParsedSpirv {
    pub(super) fn is_explicit_pointer(&self, sc: u32, pointee: u32) -> bool {
        match sc {
            STORAGE_CLASS_UNIFORM
            | STORAGE_CLASS_PUSH_CONSTANT
            | STORAGE_CLASS_STORAGE_BUFFER
            | SC_SHADER_RECORD_BUFFER_KHR
            | STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER
            | SC_TASK_PAYLOAD_WORKGROUP_EXT => true,
            SC_INPUT | SC_OUTPUT => self.block_types.contains(&pointee),
            STORAGE_CLASS_WORKGROUP => {
                self.has_wg_explicit_layout_cap && self.block_types.contains(&pointee)
            }
            _ => false,
        }
    }

    pub(super) fn is_non_explicit_pointer(&self, sc: u32, pointee: u32) -> bool {
        match sc {
            STORAGE_CLASS_WORKGROUP => {
                !(self.has_wg_explicit_layout_cap && self.block_types.contains(&pointee))
            }
            STORAGE_CLASS_PRIVATE | STORAGE_CLASS_FUNCTION => true,
            _ => false,
        }
    }

    pub(super) fn has_direct_layout_decoration(&self, ty: u32) -> bool {
        self.decorated_layout_types.contains_key(&ty) || self.member_layout_types.contains_key(&ty)
    }

    pub(super) fn expand_closure(&self, seeds: impl IntoIterator<Item = u32>) -> BTreeSet<u32> {
        let mut visited = BTreeSet::new();
        let mut stack: Vec<u32> = seeds.into_iter().collect();
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            if let Some(comp) = self.composites.get(&ty) {
                for child in comp.children() {
                    if !visited.contains(&child) {
                        stack.push(child);
                    }
                }
            }
        }
        visited
    }

    pub(super) fn explicit_type_closure(&self) -> BTreeSet<u32> {
        let mut seeds = Vec::new();
        for &(sc, pointee) in self.pointers.values() {
            if self.is_explicit_pointer(sc, pointee) {
                seeds.push(pointee);
            }
        }
        for &(ptr_ty, _var_id, sc) in &self.variables {
            if let Some(&(_psc, pointee)) = self.pointers.get(&ptr_ty)
                && self.is_explicit_pointer(sc, pointee)
            {
                seeds.push(pointee);
            }
        }
        self.expand_closure(seeds)
    }

    pub(super) fn non_explicit_type_closure(&self, explicit: &BTreeSet<u32>) -> BTreeSet<u32> {
        let mut seeds = Vec::new();
        for &(sc, pointee) in self.pointers.values() {
            if self.is_non_explicit_pointer(sc, pointee) {
                seeds.push(pointee);
            }
        }
        for &(ptr_ty, _var_id, sc) in &self.variables {
            if let Some(&(_psc, pointee)) = self.pointers.get(&ptr_ty)
                && self.is_non_explicit_pointer(sc, pointee)
            {
                seeds.push(pointee);
            }
        }
        for cdef in self.const_defs.values() {
            let ty = match cdef {
                ConstDef::Null { ty } | ConstDef::Undef { ty } | ConstDef::Composite { ty, .. } => {
                    *ty
                }
            };
            if !explicit.contains(&ty) {
                seeds.push(ty);
            }
        }
        self.expand_closure(seeds)
    }
}
