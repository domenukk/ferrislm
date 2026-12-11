// verification-level: V5
//! Integration tests for specialization constants.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::vulkan::{BindingType, Context, Dispatch, SpecializationConstant};

// SPIR-V module with one storage buffer (binding 0), workgroup_size(1, 1, 1),
// and an OpSpecConstant (SpecId 0) with default value 42.
// The kernel writes the constant value into data[0].
const SPEC_SPIRV: &[u32] = &[
    119_734_787,
    65_536,
    28,
    18,
    0,
    131_089,
    1,
    720_906,
    1_599_492_179,
    1_599_227_979,
    1_919_906_931,
    1_600_481_121,
    1_717_990_754,
    1_935_635_045,
    1_634_889_588,
    1_667_196_263,
    1_936_941_420,
    0,
    393_227,
    1,
    1_280_527_431,
    1_685_353_262,
    808_793_134,
    0,
    196_622,
    0,
    1,
    327_695,
    5,
    9,
    1_852_399_981,
    0,
    393_232,
    9,
    17,
    1,
    1,
    1,
    262_215,
    4,
    6,
    4,
    262_215,
    5,
    34,
    0,
    262_215,
    5,
    33,
    0,
    196_679,
    6,
    2,
    327_752,
    6,
    0,
    35,
    0,
    262_215,
    14,
    1,
    0,
    131_091,
    2,
    262_165,
    3,
    32,
    0,
    196_637,
    4,
    3,
    196_638,
    6,
    4,
    262_176,
    7,
    12,
    6,
    262_203,
    7,
    5,
    12,
    196_641,
    10,
    2,
    262_176,
    11,
    12,
    4,
    262_187,
    3,
    12,
    0,
    262_194,
    3,
    14,
    42,
    262_176,
    16,
    12,
    3,
    327_734,
    2,
    9,
    0,
    10,
    131_320,
    8,
    327_745,
    11,
    13,
    5,
    12,
    131_321,
    15,
    131_320,
    15,
    327_745,
    16,
    17,
    13,
    12,
    196_670,
    17,
    14,
    65_789,
    65_592,
];

#[test]
fn specialization_constant_pipeline_override() -> Result<(), gpu_compute::vulkan::Error> {
    let ctx = Context::builder().build()?;

    // 1. Compile with default constant value (no spec constant passed)
    let default_kernel = ctx
        .kernel_builder()
        .spirv(SPEC_SPIRV)
        .bindings([BindingType::Storage])
        .workgroup_size([1, 1, 1])
        .build()?;

    let buf = ctx.storage_from(&[0u32])?;

    default_kernel.dispatch(Dispatch::new(1, 1, 1), &[&buf])?;

    let out: Vec<u32> = buf.read()?;
    assert_eq!(out.as_slice(), [42], "default spec constant should be 42");

    // 2. Compile with builder spec constant override (spec_constant(0, 999u32))
    let spec_kernel = ctx
        .kernel_builder()
        .spirv(SPEC_SPIRV)
        .bindings([BindingType::Storage])
        .workgroup_size([1, 1, 1])
        .spec_constant(0, 999_u32)
        .build()?;

    spec_kernel.dispatch(Dispatch::new(1, 1, 1), &[&buf])?;

    let out2: Vec<u32> = buf.read()?;
    assert_eq!(
        out2.as_slice(),
        [999],
        "overridden spec constant should be 999"
    );

    // 3. Specialize kernel dynamically using .specialize(...)
    let respec_kernel = default_kernel.specialize(&[SpecializationConstant::u32(0, 7777)])?;

    respec_kernel.dispatch(Dispatch::new(1, 1, 1), &[&buf])?;

    let out3: Vec<u32> = buf.read()?;
    assert_eq!(
        out3.as_slice(),
        [7777],
        "dynamic specialized constant should be 7777"
    );

    Ok(())
}
