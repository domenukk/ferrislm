//! Packed `bf16x2` (`PackedBf16x2`) + `accumulate` SPIR-V 1.6 `VK_KHR_cooperative_matrix` QMM
//! kernel builder, structural validator, and zero-stall `&dyn Binding` recorder (`L188.D`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, BindingType, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId,
    KernelSpec,
};

use super::{
    COOP_MATRIX_ENTRY_POINT, COOP_MATRIX_PUSH_CONSTANT_BYTES, COOP_MATRIX_TILE_K,
    COOP_MATRIX_TILE_M, COOP_MATRIX_TILE_N, CoopMatrixQmmProvider, ID_QMM, NIBBLE_MASK,
    OP_BRANCH_CONDITIONAL, OP_COOPERATIVE_MATRIX_LOAD_KHR, OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
    OP_COOPERATIVE_MATRIX_STORE_KHR, OP_ENTRY_POINT, OP_LOOP_MERGE, OP_TYPE_COOPERATIVE_MATRIX_KHR,
    SPIRV_GENERATOR_ID, SPIRV_MAGIC, SPIRV_VERSION_1_6, is_supported_coop_matrix_subgroup_size,
    push_spv,
};

/// Kernel identifier for `PackedBf16x2` + `accumulate` cooperative-matrix 4-bit QMM (`L188.D`).
pub const ID_QMM_PACKED: KernelId = KernelId::new("qmm_4bit_packed");

/// Bit 31 flag in push constant `params.n` enabling `C += A * W^T` accumulation (`L188.D`).
pub const COOP_MATRIX_ACCUM_FLAG_BIT: u32 = 0x8000_0000;
const COOP_MATRIX_N_MASK: u32 = 0x7FFF_FFFF;
const BF16_HI_MASK: u32 = 0xFFFF_0000;

const COOP_MATRIX_TILE_M_U32: u32 = 16;
const COOP_MATRIX_TILE_N_U32: u32 = 16;

const COOP_MATRIX_PACKED_BINDINGS: [BindingType; 4] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_F_CONVERT: u32 = 115;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_I_MUL: u32 = 132;
const OP_F_MUL: u32 = 133;
const OP_U_DIV: u32 = 134;
const OP_U_MOD: u32 = 137;
const OP_LOGICAL_AND: u32 = 167;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_LESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_PHI: u32 = 245;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_RETURN: u32 = 253;

const SPIRV_PACKED_ID_BOUND: u32 = 158;
const SPIRV_CAP_FLOAT16: u32 = 9;
const SPIRV_CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
const SPIRV_CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;
const SPIRV_MEM_MODEL_VULKAN: u32 = 3;
const SPIRV_EXEC_MODEL_GLCOMPUTE: u32 = 5;
const SPIRV_EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SPIRV_DEC_BLOCK: u32 = 2;
const SPIRV_DEC_ARRAY_STRIDE: u32 = 6;
const SPIRV_DEC_BUILTIN: u32 = 11;
const SPIRV_DEC_NON_WRITABLE: u32 = 24;
const SPIRV_DEC_BINDING: u32 = 33;
const SPIRV_DEC_DESCRIPTOR_SET: u32 = 34;
const SPIRV_DEC_OFFSET: u32 = 35;
const SPIRV_SC_INPUT: u32 = 1;
const SPIRV_SC_WORKGROUP: u32 = 4;
const SPIRV_SC_PUSH_CONSTANT: u32 = 9;
const SPIRV_SC_STORAGE_BUFFER: u32 = 12;

const REQUIRED_PACKED_BINDING_MASK: u32 = 0b1111;
const REQUIRED_PACKED_PUSH_MASK: u32 = 0b1111;
const REQUIRED_PACKED_FLAGS: u32 = 0x3FFF;

const ERR_PACKED_CACHE_POISONED: &str = "coop_matrix_qmm packed kernel cache poisoned";
const ERR_PACKED_UNSUPPORTED: &str =
    "VK_KHR_cooperative_matrix packed QMM not supported on compute device";
const ERR_PACKED_BAD_DIMS: &str = "invalid dimensions for cooperative matrix packed QMM";

macro_rules! emit_spv {
    ($w:expr; $( ($op:expr $(, $arg:expr)*) ),+ $(,)?) => {{
        $( push_spv($w, $op, &[$($arg),*]); )+
    }};
}

fn emit_packed_spirv_header_and_types(w: &mut Vec<u32>, sg_size: u32, coop_load_steps: u32) {
    emit_spv!(w;
        (OP_CAPABILITY, 1),
        (OP_CAPABILITY, SPIRV_CAP_FLOAT16),
        (OP_CAPABILITY, SPIRV_CAP_VULKAN_MEMORY_MODEL),
        (OP_CAPABILITY, SPIRV_CAP_COOPERATIVE_MATRIX_KHR),
        (OP_EXTENSION, u32::from_le_bytes(*b"SPV_"), u32::from_le_bytes(*b"KHR_"), u32::from_le_bytes(*b"coop"), u32::from_le_bytes(*b"erat"), u32::from_le_bytes(*b"ive_"), u32::from_le_bytes(*b"matr"), u32::from_le_bytes([b'i', b'x', 0, 0])),
        (OP_MEMORY_MODEL, 0, SPIRV_MEM_MODEL_VULKAN),
        (OP_ENTRY_POINT, SPIRV_EXEC_MODEL_GLCOMPUTE, 54, u32::from_le_bytes(*b"main"), 0, 44, 45, 46, 47, 48, 50, 51, 52, 53),
        (OP_EXECUTION_MODE, 54, SPIRV_EXEC_MODE_LOCAL_SIZE, sg_size, 1, 1),
        (OP_DECORATE, 44, SPIRV_DEC_BUILTIN, 26),
        (OP_DECORATE, 45, SPIRV_DEC_BUILTIN, 27),
        (OP_DECORATE, 24, SPIRV_DEC_ARRAY_STRIDE, 4),
        (OP_DECORATE, 25, SPIRV_DEC_ARRAY_STRIDE, 4),
        (OP_DECORATE, 31, SPIRV_DEC_BLOCK),
        (OP_MEMBER_DECORATE, 31, 0, SPIRV_DEC_OFFSET, 0),
        (OP_MEMBER_DECORATE, 31, 1, SPIRV_DEC_OFFSET, 4),
        (OP_MEMBER_DECORATE, 31, 2, SPIRV_DEC_OFFSET, 8),
        (OP_MEMBER_DECORATE, 31, 3, SPIRV_DEC_OFFSET, 12),
        (OP_DECORATE, 26, SPIRV_DEC_BLOCK),
        (OP_MEMBER_DECORATE, 26, 0, SPIRV_DEC_OFFSET, 0),
        (OP_DECORATE, 46, SPIRV_DEC_DESCRIPTOR_SET, 0),
        (OP_DECORATE, 46, SPIRV_DEC_BINDING, 0),
        (OP_DECORATE, 46, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 27, SPIRV_DEC_BLOCK),
        (OP_MEMBER_DECORATE, 27, 0, SPIRV_DEC_OFFSET, 0),
        (OP_DECORATE, 47, SPIRV_DEC_DESCRIPTOR_SET, 0),
        (OP_DECORATE, 47, SPIRV_DEC_BINDING, 1),
        (OP_DECORATE, 47, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 28, SPIRV_DEC_BLOCK),
        (OP_MEMBER_DECORATE, 28, 0, SPIRV_DEC_OFFSET, 0),
        (OP_DECORATE, 48, SPIRV_DEC_DESCRIPTOR_SET, 0),
        (OP_DECORATE, 48, SPIRV_DEC_BINDING, 2),
        (OP_DECORATE, 48, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 30, SPIRV_DEC_BLOCK),
        (OP_MEMBER_DECORATE, 30, 0, SPIRV_DEC_OFFSET, 0),
        (OP_DECORATE, 50, SPIRV_DEC_DESCRIPTOR_SET, 0),
        (OP_DECORATE, 50, SPIRV_DEC_BINDING, 3),
        (OP_TYPE_VOID, 1),
        (OP_TYPE_FUNCTION, 2, 1),
        (OP_TYPE_BOOL, 3),
        (OP_TYPE_INT, 4, 32, 0),
        (OP_TYPE_FLOAT, 5, 16),
        (OP_TYPE_FLOAT, 6, 32),
        (OP_TYPE_VECTOR, 7, 4, 3),
        (OP_CONSTANT, 4, 8, 0),
        (OP_CONSTANT, 4, 9, 1),
        (OP_CONSTANT, 4, 10, 2),
        (OP_CONSTANT, 4, 11, 3),
        (OP_CONSTANT, 4, 12, 4),
        (OP_CONSTANT, 4, 13, 8),
        (OP_CONSTANT, 4, 14, NIBBLE_MASK),
        (OP_CONSTANT, 4, 15, 16),
        (OP_CONSTANT, 4, 16, sg_size),
        (OP_CONSTANT, 4, 17, 256),
        (OP_CONSTANT, 4, 18, 264),
        (OP_CONSTANT, 4, 137, coop_load_steps),
        (OP_CONSTANT, 4, 138, COOP_MATRIX_N_MASK),
        (OP_CONSTANT, 4, 139, COOP_MATRIX_ACCUM_FLAG_BIT),
        (OP_CONSTANT, 4, 140, BF16_HI_MASK),
        (OP_TYPE_COOPERATIVE_MATRIX_KHR, 19, 5, 11, 15, 15, 8),
        (OP_TYPE_COOPERATIVE_MATRIX_KHR, 20, 5, 11, 15, 15, 9),
        (OP_TYPE_COOPERATIVE_MATRIX_KHR, 21, 6, 11, 15, 15, 10),
        (OP_CONSTANT_NULL, 21, 22),
        (OP_TYPE_ARRAY, 23, 5, 17),
        (OP_TYPE_RUNTIME_ARRAY, 24, 6),
        (OP_TYPE_RUNTIME_ARRAY, 25, 4),
        (OP_TYPE_STRUCT, 26, 24),
        (OP_TYPE_STRUCT, 27, 25),
        (OP_TYPE_STRUCT, 28, 25),
        (OP_TYPE_STRUCT, 30, 24),
        (OP_TYPE_STRUCT, 31, 4, 4, 4, 4),
        (OP_TYPE_POINTER, 32, SPIRV_SC_INPUT, 7),
        (OP_TYPE_POINTER, 33, SPIRV_SC_STORAGE_BUFFER, 26),
        (OP_TYPE_POINTER, 34, SPIRV_SC_STORAGE_BUFFER, 27),
        (OP_TYPE_POINTER, 35, SPIRV_SC_STORAGE_BUFFER, 28),
        (OP_TYPE_POINTER, 37, SPIRV_SC_STORAGE_BUFFER, 30),
        (OP_TYPE_POINTER, 38, SPIRV_SC_STORAGE_BUFFER, 6),
        (OP_TYPE_POINTER, 39, SPIRV_SC_STORAGE_BUFFER, 4),
        (OP_TYPE_POINTER, 40, SPIRV_SC_PUSH_CONSTANT, 31),
        (OP_TYPE_POINTER, 41, SPIRV_SC_PUSH_CONSTANT, 4),
        (OP_TYPE_POINTER, 42, SPIRV_SC_WORKGROUP, 23),
        (OP_TYPE_POINTER, 43, SPIRV_SC_WORKGROUP, 5),
        (OP_VARIABLE, 32, 44, SPIRV_SC_INPUT),
        (OP_VARIABLE, 32, 45, SPIRV_SC_INPUT),
        (OP_VARIABLE, 33, 46, SPIRV_SC_STORAGE_BUFFER),
        (OP_VARIABLE, 34, 47, SPIRV_SC_STORAGE_BUFFER),
        (OP_VARIABLE, 35, 48, SPIRV_SC_STORAGE_BUFFER),
        (OP_VARIABLE, 37, 50, SPIRV_SC_STORAGE_BUFFER),
        (OP_VARIABLE, 40, 51, SPIRV_SC_PUSH_CONSTANT),
        (OP_VARIABLE, 42, 52, SPIRV_SC_WORKGROUP),
        (OP_VARIABLE, 42, 53, SPIRV_SC_WORKGROUP),
    );
}

fn emit_packed_spirv_function_body(w: &mut Vec<u32>) {
    emit_spv!(w;
        (OP_FUNCTION, 1, 54, 0, 2),
        (OP_LABEL, 55),
        (OP_LOAD, 7, 67, 44),
        (OP_COMPOSITE_EXTRACT, 4, 68, 67, 0),
        (OP_COMPOSITE_EXTRACT, 4, 69, 67, 1),
        (OP_LOAD, 7, 70, 45),
        (OP_COMPOSITE_EXTRACT, 4, 71, 70, 0),
        (OP_ACCESS_CHAIN, 41, 72, 51, 8),
        (OP_ACCESS_CHAIN, 41, 73, 51, 9),
        (OP_ACCESS_CHAIN, 41, 74, 51, 10),
        (OP_ACCESS_CHAIN, 41, 75, 51, 11),
        (OP_LOAD, 4, 76, 72),
        (OP_LOAD, 4, 77, 73),
        (OP_LOAD, 4, 78, 74),
        (OP_LOAD, 4, 79, 75),
        (OP_BITWISE_AND, 4, 141, 77, 138),
        (OP_BITWISE_AND, 4, 142, 77, 139),
        (OP_I_NOT_EQUAL, 3, 143, 142, 8),
        (OP_I_MUL, 4, 80, 69, 15),
        (OP_I_MUL, 4, 81, 68, 15),
        (OP_U_DIV, 4, 82, 78, 13),
        (OP_U_DIV, 4, 83, 78, 79),
        (OP_U_LESS_THAN, 3, 84, 80, 76),
        (OP_U_LESS_THAN, 3, 85, 81, 141),
        (OP_LOGICAL_AND, 3, 86, 84, 85),
        (OP_SELECTION_MERGE, 66, 0),
        (OP_BRANCH_CONDITIONAL, 86, 56, 66),
        (OP_LABEL, 56),
        (OP_I_MUL, 4, 134, 80, 141),
        (OP_I_ADD, 4, 135, 134, 81),
        (OP_ACCESS_CHAIN, 38, 136, 50, 8, 135),
        (OP_SELECTION_MERGE, 146, 0),
        (OP_BRANCH_CONDITIONAL, 143, 144, 145),
        (OP_LABEL, 144),
        (OP_COOPERATIVE_MATRIX_LOAD_KHR, 21, 147, 136, 8, 141),
        (OP_BRANCH, 146),
        (OP_LABEL, 145),
        (OP_BRANCH, 146),
        (OP_LABEL, 146),
        (OP_PHI, 21, 148, 147, 144, 22, 145),
        (OP_BRANCH, 57),
        (OP_LABEL, 57),
        (OP_PHI, 4, 87, 8, 146, 90, 64),
        (OP_PHI, 21, 88, 148, 146, 91, 64),
        (OP_U_LESS_THAN, 3, 89, 87, 78),
        (OP_LOOP_MERGE, 65, 64, 0),
        (OP_BRANCH_CONDITIONAL, 89, 58, 65),
        (OP_LABEL, 58),
        (OP_BRANCH, 59),
        (OP_LABEL, 59),
        (OP_BRANCH, 60),
        (OP_LABEL, 60),
        (OP_PHI, 4, 92, 8, 59, 129, 62),
        (OP_U_LESS_THAN, 3, 93, 92, 137),
        (OP_LOOP_MERGE, 63, 62, 0),
        (OP_BRANCH_CONDITIONAL, 93, 61, 63),
        (OP_LABEL, 61),
        (OP_I_MUL, 4, 94, 92, 16),
        (OP_I_ADD, 4, 95, 71, 94),
        (OP_U_DIV, 4, 96, 95, 15),
        (OP_U_MOD, 4, 97, 95, 15),
        (OP_I_ADD, 4, 98, 80, 96),
        (OP_I_ADD, 4, 99, 87, 97),
        (OP_I_MUL, 4, 100, 98, 78),
        (OP_I_ADD, 4, 101, 100, 99),
        (OP_ACCESS_CHAIN, 38, 102, 46, 8, 101),
        (OP_LOAD, 6, 103, 102),
        (OP_F_CONVERT, 5, 104, 103),
        (OP_ACCESS_CHAIN, 43, 105, 52, 95),
        (OP_STORE, 105, 104),
        (OP_I_ADD, 4, 106, 87, 96),
        (OP_I_ADD, 4, 107, 81, 97),
        (OP_U_DIV, 4, 108, 106, 79),
        (OP_I_MUL, 4, 109, 107, 83),
        (OP_I_ADD, 4, 110, 109, 108),
        (OP_ACCESS_CHAIN, 39, 111, 48, 8, 110),
        (OP_LOAD, 4, 112, 111),
        (OP_SHIFT_LEFT_LOGICAL, 4, 150, 112, 15),
        (OP_BITCAST, 6, 151, 150),
        (OP_BITWISE_AND, 4, 152, 112, 140),
        (OP_BITCAST, 6, 153, 152),
        (OP_U_DIV, 4, 115, 106, 13),
        (OP_I_MUL, 4, 116, 107, 82),
        (OP_I_ADD, 4, 117, 116, 115),
        (OP_ACCESS_CHAIN, 39, 118, 47, 8, 117),
        (OP_LOAD, 4, 119, 118),
        (OP_U_MOD, 4, 120, 106, 13),
        (OP_I_MUL, 4, 121, 120, 12),
        (OP_SHIFT_RIGHT_LOGICAL, 4, 122, 119, 121),
        (OP_BITWISE_AND, 4, 123, 122, 14),
        (OP_CONVERT_U_TO_F, 6, 124, 123),
        (OP_F_MUL, 6, 125, 124, 151),
        (OP_F_ADD, 6, 126, 125, 153),
        (OP_F_CONVERT, 5, 127, 126),
        (OP_ACCESS_CHAIN, 43, 128, 53, 95),
        (OP_STORE, 128, 127),
        (OP_BRANCH, 62),
        (OP_LABEL, 62),
        (OP_I_ADD, 4, 129, 92, 9),
        (OP_BRANCH, 60),
        (OP_LABEL, 63),
        (OP_CONTROL_BARRIER, 10, 10, 18),
        (OP_ACCESS_CHAIN, 43, 130, 52, 8),
        (OP_ACCESS_CHAIN, 43, 131, 53, 8),
        (OP_COOPERATIVE_MATRIX_LOAD_KHR, 19, 132, 130, 8, 15),
        (OP_COOPERATIVE_MATRIX_LOAD_KHR, 20, 133, 131, 8, 15),
        (OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, 21, 91, 132, 133, 88),
        (OP_CONTROL_BARRIER, 10, 10, 18),
        (OP_BRANCH, 64),
        (OP_LABEL, 64),
        (OP_I_ADD, 4, 90, 87, 15),
        (OP_BRANCH, 57),
        (OP_LABEL, 65),
        (OP_COOPERATIVE_MATRIX_STORE_KHR, 136, 88, 8, 141),
        (OP_BRANCH, 66),
        (OP_LABEL, 66),
        (OP_RETURN),
        (OP_FUNCTION_END),
    );
}

/// Builds a SPIR-V 1.6 `VK_KHR_cooperative_matrix` 4-bit QMM shader reading `bf16x2` `packed_sb`
/// (`4` descriptor bindings) and honoring bit 31 of `params.n` as an `accumulate` (`C += A * W^T`)
/// flag (`L188.D`).
#[must_use]
pub fn build_coop_matrix_qmm_packed_spirv_words(sg_size: u32) -> Vec<u32> {
    let coop_load_steps = match sg_size {
        16 => 16u32,
        32 => 8u32,
        64 => 4u32,
        _ => 0u32,
    };
    let mut w = Vec::with_capacity(580);
    w.extend([
        SPIRV_MAGIC,
        SPIRV_VERSION_1_6,
        SPIRV_GENERATOR_ID,
        SPIRV_PACKED_ID_BOUND,
        0,
    ]);
    emit_packed_spirv_header_and_types(&mut w, sg_size, coop_load_steps);
    emit_packed_spirv_function_body(&mut w);
    w
}

/// Validates that `words` is a complete 4-binding `PackedBf16x2` + `accumulate` SPIR-V 1.6
/// cooperative matrix module matching `expected_sg_size` (`16`, `32`, or `64`) (`L188.D`).
///
/// # Errors
/// Returns a descriptive error string if `expected_sg_size` is unsupported or any required SPIR-V section is malformed.
pub fn validate_coop_matrix_packed_spirv_words(
    words: &[u32],
    expected_sg_size: u32,
) -> std::result::Result<(), String> {
    if !is_supported_coop_matrix_subgroup_size(expected_sg_size) {
        return Err(format!(
            "unsupported cooperative matrix subgroup size {expected_sg_size}"
        ));
    }
    let &[magic, version, _gen, bound, _schema, ref body @ ..] = words else {
        return Err("packed SPIR-V binary shorter than header".to_owned());
    };
    if magic != SPIRV_MAGIC || version != SPIRV_VERSION_1_6 || bound == 0 {
        return Err(format!(
            "invalid packed SPIR-V header: 0x{magic:08x}/0x{version:08x}/{bound}"
        ));
    }
    let (mut flags, mut bind_m, mut acc_m, mut push_m) = (0u32, 0u32, 0u32, 0u32);
    let (mut bind_vars, mut load_ids) = ([0u32; 4], Vec::new());
    let (mut local_size, mut mma_ops, mut bitcast_count, mut idx) = (None, None, 0u32, 0usize);
    let mut coop_ab_ok = 0u32;
    let (mut f16_type_id, mut zero_id, mut one_id) = (0u32, 0u32, 0u32);
    while let Some(&header) = body.get(idx) {
        let wc = usize::try_from(header >> 16)
            .map_err(|err| format!("packed SPIR-V wc overflow at {idx}: {err}"))?;
        let Some(inst) = body
            .get(idx..idx.saturating_add(wc))
            .filter(|s| !s.is_empty())
        else {
            return Err(format!("malformed packed SPIR-V instruction at {idx}"));
        };
        match (header & 0xFFFF, inst) {
            (OP_CAPABILITY, &[_, SPIRV_CAP_COOPERATIVE_MATRIX_KHR, ..]) => flags |= 1,
            (OP_CAPABILITY, &[_, SPIRV_CAP_VULKAN_MEMORY_MODEL, ..]) => flags |= 2048,
            (OP_EXTENSION, &[_, v, ..]) if wc >= 8 && v == u32::from_le_bytes(*b"SPV_") => {
                flags |= 2;
            }
            (OP_MEMORY_MODEL, &[_, 0, SPIRV_MEM_MODEL_VULKAN, ..]) => flags |= 4096,
            (OP_ENTRY_POINT, &[_, SPIRV_EXEC_MODEL_GLCOMPUTE, ..]) if wc >= 4 => flags |= 4,
            (OP_EXECUTION_MODE, &[_, _, SPIRV_EXEC_MODE_LOCAL_SIZE, lx, ly, lz, ..]) if wc >= 6 => {
                flags |= 8;
                local_size = Some((lx, ly, lz));
            }
            (OP_DECORATE, &[_, v, SPIRV_DEC_BINDING, bi, ..]) if bi < 4 => {
                let si = usize::try_from(bi).map_err(|e| e.to_string())?;
                if let Some(slot) = bind_vars.get_mut(si) {
                    *slot = v;
                    bind_m |= 1u32 << bi;
                }
            }
            (OP_MEMBER_DECORATE, &[_, _, mi, SPIRV_DEC_OFFSET, ..]) if mi < 4 => {
                push_m |= 1u32 << mi;
            }
            (OP_TYPE_FLOAT, &[_, id, 16, ..]) => f16_type_id = id,
            (OP_CONSTANT, &[_, _, id, val, ..]) => {
                if val == 0 && zero_id == 0 {
                    zero_id = id;
                }
                if val == 1 && one_id == 0 {
                    one_id = id;
                }
            }
            (OP_BITCAST, _) => bitcast_count = bitcast_count.saturating_add(1),
            (OP_ACCESS_CHAIN, &[_, _, _, base, ..]) => {
                for (bi, &v) in bind_vars.iter().enumerate() {
                    if v != 0 && base == v {
                        acc_m |= 1u32 << bi;
                    }
                }
            }
            (OP_TYPE_COOPERATIVE_MATRIX_KHR, &[_, _, comp, _, _, _, use_id, ..]) => {
                flags |= 16;
                if f16_type_id != 0
                    && comp == f16_type_id
                    && (use_id == zero_id || use_id == one_id)
                {
                    coop_ab_ok += 1;
                }
            }
            (OP_COOPERATIVE_MATRIX_LOAD_KHR, &[_, _, id, ..]) => {
                flags |= 32;
                load_ids.push(id);
            }
            (OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, &[_, _, _, a, b, ..]) => {
                flags |= 64;
                mma_ops = Some((a, b));
            }
            (OP_COOPERATIVE_MATRIX_STORE_KHR, _) => flags |= 128,
            (OP_FUNCTION_END, _) => flags |= 256,
            (OP_LOOP_MERGE, _) => flags |= 512,
            (OP_BRANCH_CONDITIONAL, _) => flags |= 1024,
            _ => {}
        }
        idx = idx.saturating_add(wc);
    }
    if coop_ab_ok == 2 {
        flags |= 8192;
    }
    if local_size != Some((expected_sg_size, 1, 1)) {
        return Err(format!(
            "packed LocalSize {local_size:?} does not match ({expected_sg_size}, 1, 1)"
        ));
    }
    if bitcast_count < 2 || load_ids.len() < 3 {
        return Err(format!(
            "packed SPIR-V missing bf16x2 bitcasts ({bitcast_count}) or accum coop load ({})",
            load_ids.len()
        ));
    }
    if flags != REQUIRED_PACKED_FLAGS
        || bind_m != REQUIRED_PACKED_BINDING_MASK
        || acc_m != REQUIRED_PACKED_BINDING_MASK
        || push_m != REQUIRED_PACKED_PUSH_MASK
    {
        return Err(format!(
            "incomplete packed SPIR-V (flags=0x{flags:04x}, bind=0b{bind_m:04b}, acc=0b{acc_m:04b})"
        ));
    }
    let Some((ma, mb)) = mma_ops else {
        return Err("missing packed MMA operands".to_owned());
    };
    if !load_ids.contains(&ma) || !load_ids.contains(&mb) {
        return Err("packed MMA A/B operands must come from OpCooperativeMatrixLoadKHR".to_owned());
    }
    Ok(())
}

struct CachedPackedCoopKernel {
    device: Weak<dyn ComputeDevice>,
    sg_size: u32,
    kernel: Arc<dyn ComputeKernel>,
}

fn get_or_compile_coop_matrix_packed_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedPackedCoopKernel>>> = OnceLock::new();
    if !CoopMatrixQmmProvider::is_hardware_supported(device.as_ref()) {
        return Err(Error::Compute(ERR_PACKED_UNSUPPORTED.to_owned()));
    }
    let sg_size = device.caps().subgroup.subgroup_size;
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut entries = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_PACKED_CACHE_POISONED}: {e}")))?;
        entries.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = entries.iter().find_map(|e| {
            (e.sg_size == sg_size && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
                .then(|| Arc::clone(&e.kernel))
        }) {
            return Ok(hit);
        }
    }

    let words = build_coop_matrix_qmm_packed_spirv_words(sg_size);
    validate_coop_matrix_packed_spirv_words(&words, sg_size).map_err(Error::Compute)?;
    let spec = KernelSpec::from_spirv(
        ID_QMM_PACKED,
        &words,
        &COOP_MATRIX_PACKED_BINDINGS,
        [sg_size, 1, 1],
    )
    .with_entry_point(COOP_MATRIX_ENTRY_POINT)
    .with_push_constant_size(COOP_MATRIX_PUSH_CONSTANT_BYTES);
    let compiled = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile coop_matrix packed QMM: {e}")))?;

    let mut entries = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_PACKED_CACHE_POISONED}: {e}")))?;
    entries.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = entries.iter().find_map(|e| {
        (e.sg_size == sg_size && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
            .then(|| Arc::clone(&e.kernel))
    }) {
        return Ok(hit);
    }
    entries.push(CachedPackedCoopKernel {
        device: Arc::downgrade(device),
        sg_size,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Checks whether `(m, n, k, group_size)` satisfies the `16x16x16` cooperative matrix alignment
/// contract for `record_coop_matrix_packed_bindings` (`L188.D`).
#[must_use]
pub fn can_record_coop_matrix_packed(
    device: &dyn ComputeDevice,
    (m, n, k, group_size): (usize, usize, usize, usize),
) -> bool {
    CoopMatrixQmmProvider::is_hardware_supported(device)
        && m > 0
        && n > 0
        && k > 0
        && group_size > 0
        && m.is_multiple_of(COOP_MATRIX_TILE_M)
        && n.is_multiple_of(COOP_MATRIX_TILE_N)
        && k.is_multiple_of(COOP_MATRIX_TILE_K)
        && k.is_multiple_of(group_size)
}

/// Records `VK_KHR_cooperative_matrix` 4-bit QMM over `PackedBf16x2` `&dyn Binding`s (supporting
/// `BindingSlice`s and `accumulate = true` via bit 31 of `params.n`) directly onto `stream` (`L188.D`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment requirements are not met or recording fails.
pub fn record_coop_matrix_packed_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 4],
    (m, n, k, group_size): (usize, usize, usize, usize),
    accumulate: bool,
) -> Result<()> {
    if !can_record_coop_matrix_packed(device.as_ref(), (m, n, k, group_size)) {
        return Err(Error::InvalidShape(format!(
            "{ERR_PACKED_BAD_DIMS}: ({m}, {n}, {k}, {group_size})"
        )));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
    let m_u32 = to_u32(m)?;
    let n_u32 = to_u32(n)?;
    let k_u32 = to_u32(k)?;
    let gs_u32 = to_u32(group_size)?;
    let n_encoded = if accumulate {
        n_u32 | COOP_MATRIX_ACCUM_FLAG_BIT
    } else {
        n_u32
    };
    let params = [m_u32, n_encoded, k_u32, gs_u32];
    let grid = Dispatch::xy(
        gpu_compute::workgroups_for(n_u32, COOP_MATRIX_TILE_N_U32),
        gpu_compute::workgroups_for(m_u32, COOP_MATRIX_TILE_M_U32),
    );
    let kernel = get_or_compile_coop_matrix_packed_kernel(device)?;
    stream
        .dispatch_with(
            kernel.as_ref(),
            grid,
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}

/// Records `VK_KHR_cooperative_matrix` 4-bit QMM over `SeparateF32` `&dyn Binding`s (`beta = 0`)
/// directly onto `stream` (`L188.D`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment requirements are not met or recording fails.
pub fn record_coop_matrix_separate_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 5],
    (m, n, k, group_size): (usize, usize, usize, usize),
) -> Result<()> {
    if !can_record_coop_matrix_packed(device.as_ref(), (m, n, k, group_size)) {
        return Err(Error::InvalidShape(format!(
            "{ERR_PACKED_BAD_DIMS}: ({m}, {n}, {k}, {group_size})"
        )));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
    let m_u32 = to_u32(m)?;
    let n_u32 = to_u32(n)?;
    let k_u32 = to_u32(k)?;
    let gs_u32 = to_u32(group_size)?;
    let params = [m_u32, n_u32, k_u32, gs_u32];
    let grid = Dispatch::xy(
        gpu_compute::workgroups_for(n_u32, COOP_MATRIX_TILE_N_U32),
        gpu_compute::workgroups_for(m_u32, COOP_MATRIX_TILE_M_U32),
    );
    let kernel = super::get_or_compile_coop_matrix_kernel(device)?;
    debug_assert_eq!(kernel.id(), ID_QMM);
    stream
        .dispatch_with(
            kernel.as_ref(),
            grid,
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}
