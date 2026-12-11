// verification-level: V5
//! Buffer allocation, host access and bounds checking.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use core::mem::size_of;

use bytemuck::{Pod, Zeroable};
use gpu_compute::vulkan::{BindingType, Context, Error, ShaderType};

/// Compares floats by bit pattern.
///
/// These tests assert that host memory survives a round trip through device
/// memory unchanged, so a bit-exact comparison is the precise statement of
/// intent -- no arithmetic is performed on the values, and a tolerance would
/// hide exactly the corruption the tests exist to catch.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
struct Particle {
    position: [f32; 4],
    velocity: [f32; 4],
    id: u32,
    _padding: [u32; 3],
}

#[test]
fn round_trips_f32_data() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let data: Vec<f32> = (0..1024_u16).map(|i| f32::from(i) * 0.25).collect();

    let buffer = ctx.storage_from(&data)?;
    assert_eq!(buffer.len(), data.len());
    let expected_bytes = u64::try_from(data.len() * size_of::<f32>())?;
    assert_eq!(buffer.size_bytes(), expected_bytes);
    assert_eq!(buffer.binding_type(), BindingType::Storage);
    assert!(!buffer.is_empty());

    assert_eq!(bits(&buffer.read()?), bits(&data));
    Ok(())
}

#[test]
fn round_trips_arbitrary_pod_structs() -> Result<(), Error> {
    let ctx = Context::new()?;
    let particles: Vec<Particle> = (0..64_u16)
        .map(|i| Particle {
            position: [f32::from(i), 1.0, 2.0, 3.0],
            velocity: [0.5, 0.25, 0.0, 0.0],
            id: u32::from(i),
            _padding: [0; 3],
        })
        .collect();

    let buffer = ctx.storage_from(&particles)?;
    assert_eq!(buffer.read()?, particles);
    Ok(())
}

#[test]
fn round_trips_integer_types() -> Result<(), Error> {
    let ctx = Context::new()?;

    let unsigned: Vec<u32> = (0..256).collect();
    let signed: Vec<i32> = (-128..128).collect();

    assert_eq!(ctx.storage_from(&unsigned)?.read()?, unsigned);
    assert_eq!(ctx.storage_from(&signed)?.read()?, signed);
    Ok(())
}

#[test]
fn allocates_zero_filled_buffers() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage::<u32>(512)?;
    assert_eq!(buffer.read()?, vec![0_u32; 512]);
    Ok(())
}

#[test]
fn supports_empty_buffers_without_erroring() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage::<f32>(0)?;

    assert!(buffer.is_empty());
    assert_eq!(buffer.len(), 0);
    assert_eq!(buffer.size_bytes(), 0);
    assert_eq!(buffer.read()?.len(), 0);
    buffer.write(&[])?;
    Ok(())
}

#[test]
fn writes_and_reads_at_an_offset() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage::<u32>(8)?;

    buffer.write_at(4, &[10, 20, 30, 40])?;
    assert_eq!(buffer.read()?, [0, 0, 0, 0, 10, 20, 30, 40]);

    let mut window = [0_u32; 2];
    buffer.read_into_at(5, &mut window)?;
    assert_eq!(window, [20, 30]);
    Ok(())
}

#[test]
fn read_into_avoids_reallocating() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage_from(&[1.0_f32, 2.0, 3.0])?;

    let mut out = vec![0.0_f32; 3];
    buffer.read_into(&mut out)?;
    assert_eq!(bits(&out), bits(&[1.0, 2.0, 3.0]));

    // A shorter destination reads a prefix rather than failing.
    let mut prefix = vec![0.0_f32; 2];
    buffer.read_into(&mut prefix)?;
    assert_eq!(bits(&prefix), bits(&[1.0, 2.0]));
    Ok(())
}

#[test]
fn rejects_writes_past_the_end() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage::<f32>(4)?;

    let err = buffer.write(&[0.0_f32; 8]);
    assert!(
        matches!(
            err,
            Err(Error::OutOfBounds {
                offset: 0,
                requested: 8,
                len: 4
            })
        ),
        "unexpected error: {err:?}"
    );

    let err = buffer.write_at(3, &[0.0_f32; 2]);
    assert!(
        matches!(
            err,
            Err(Error::OutOfBounds {
                offset: 3,
                requested: 2,
                len: 4
            })
        ),
        "unexpected error: {err:?}"
    );
    Ok(())
}

#[test]
fn rejects_reads_past_the_end() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.storage::<f32>(4)?;

    let mut out = [0.0_f32; 8];
    let err = buffer.read_into(&mut out);
    assert!(
        matches!(
            err,
            Err(Error::OutOfBounds {
                requested: 8,
                len: 4,
                ..
            })
        ),
        "unexpected error: {err:?}"
    );
    Ok(())
}

#[test]
fn uniform_buffers_report_their_binding_type() -> Result<(), Error> {
    let ctx = Context::new()?;
    let buffer = ctx.uniform_from(&[1.0_f32, 2.0, 3.0, 4.0])?;

    assert_eq!(buffer.binding_type(), BindingType::Uniform);
    assert_eq!(bits(&buffer.read()?), bits(&[1.0, 2.0, 3.0, 4.0]));
    Ok(())
}

#[test]
fn handles_a_multi_megabyte_allocation() -> Result<(), Error> {
    let ctx = Context::new()?;
    let len = 4 * 1024 * 1024; // 16 MiB of f32
    let buffer = ctx.storage::<f32>(len)?;

    let offset = len.checked_sub(3).ok_or(Error::OutOfBounds {
        offset: 0,
        requested: 3,
        len,
    })?;
    buffer.write_at(offset, &[1.0, 2.0, 3.0])?;
    let mut tail = [0.0_f32; 3];
    buffer.read_into_at(offset, &mut tail)?;
    assert_eq!(bits(&tail), bits(&[1.0, 2.0, 3.0]));
    Ok(())
}

#[test]
fn outlives_the_context_it_was_created_from() -> Result<(), Error> {
    let buffer = {
        let ctx = Context::new()?;
        ctx.storage_from(&[7.0_f32; 16])?
        // `ctx` is dropped here; the buffer must keep the device alive.
    };

    assert_eq!(bits(&buffer.read()?), bits(&[7.0_f32; 16]));
    assert_ne!(buffer.raw(), ash::vk::Buffer::null());
    Ok(())
}

#[test]
fn alloc_init_chunks_round_trips_multi_chunk_and_empty_buffers()
-> Result<(), Box<dyn std::error::Error>> {
    use gpu_compute::{BufferDesc, ComputeDevice as _};

    const TOTAL_BYTES: usize = 10_000;
    const CHUNK_BYTES: usize = 4096;
    let ctx = Context::new()?;

    let mut expected = vec![0u8; TOTAL_BYTES];
    for (idx, byte) in expected.iter_mut().enumerate() {
        *byte = u8::try_from((idx.wrapping_mul(31).wrapping_add(7)) & 0xFF)?;
    }

    let desc =
        BufferDesc::storage(u64::try_from(TOTAL_BYTES)?).with_label("alloc_init_chunks_test");
    let mut visited_offsets = Vec::new();
    let buf = ctx.alloc_init_chunks(&desc, CHUNK_BYTES, &mut |offset, dst| {
        visited_offsets.push((offset, dst.len()));
        dst.copy_from_slice(&expected[offset..offset + dst.len()]);
    })?;

    assert_eq!(visited_offsets, vec![(0, 4096), (4096, 4096), (8192, 1808)]);
    let mut actual = vec![0u8; TOTAL_BYTES];
    buf.read_bytes(0, &mut actual)?;
    assert_eq!(actual, expected);

    let empty_desc = BufferDesc::storage(0);
    let mut empty_calls = 0usize;
    let empty_buf = ctx.alloc_init_chunks(&empty_desc, CHUNK_BYTES, &mut |offset, dst| {
        assert_eq!(offset, 0);
        let empty: [u8; 0] = [];
        assert_eq!(dst, empty);
        empty_calls += 1;
    })?;
    assert_eq!(empty_calls, 1);
    assert_eq!(empty_buf.size_bytes(), 0);
    Ok(())
}
