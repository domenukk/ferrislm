//! Command buffer binding, push constant, and dispatch limits validation.

use crate::vulkan::{Binding, BindingType, Dispatch, Error, Kernel, Result, context::Inner};

pub(crate) const ERR_DRIVER_ALLOCATED_ZERO_SETS: &str =
    "driver allocated 0 descriptor sets for single layout";

pub(crate) fn validate_bindings_and_push_constants(
    ctx: &Inner,
    kernel: &Kernel,
    bindings: &[&dyn Binding],
    push_constants: &[u8],
) -> Result<()> {
    if bindings.len() != kernel.binding_count() {
        return Err(Error::BindingCount {
            expected: kernel.binding_count(),
            actual: bindings.len(),
        });
    }

    for b in bindings {
        let actual = b.binding_type();
        let req_align = match actual {
            BindingType::Storage | BindingType::StorageReadOnly => {
                ctx.info.min_storage_buffer_offset_alignment
            }
            BindingType::Uniform => ctx.info.min_uniform_buffer_offset_alignment,
            BindingType::StorageImage2D
            | BindingType::SampledImage2D
            | BindingType::SampledImage3D
            | BindingType::Sampler => 1,
        };
        if req_align > 0 && b.offset_bytes() % req_align != 0 {
            return Err(Error::MisalignedBufferOffset {
                offset: b.offset_bytes(),
                alignment: req_align,
                kind: actual,
            });
        }
    }

    let push_len = u32::try_from(push_constants.len()).unwrap_or_else(|err| {
        tracing::trace!(error = %err, "Push constants length exceeds u32");
        u32::MAX
    });
    if push_len != kernel.push_constant_size() {
        return Err(Error::PushConstantSize {
            kernel: kernel.id().as_str().to_owned(),
            expected: kernel.push_constant_size(),
            actual: push_len,
        });
    }

    Ok(())
}

pub(crate) fn validate_dispatch_limits(ctx: &Inner, dispatch: Dispatch) -> Result<()> {
    let limits = ctx.info.max_workgroup_count;
    let axes = [
        ('x', dispatch.x, limits[0]),
        ('y', dispatch.y, limits[1]),
        ('z', dispatch.z, limits[2]),
    ];
    for (axis, requested, limit) in axes {
        if requested > limit {
            return Err(Error::WorkgroupCountLimit {
                axis,
                requested,
                limit,
            });
        }
    }
    Ok(())
}
