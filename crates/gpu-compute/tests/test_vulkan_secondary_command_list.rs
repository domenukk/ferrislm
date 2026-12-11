// verification-level: V5
//! [`SecondaryCommandList`](gpu_compute::vulkan::command::SecondaryCommandList) recording and
//! replay must be bit-identical to recording the same dispatches into a primary command list.
//!
//! Decode replay (`flm-engine`, `L172.A.1`) re-executes one recorded secondary buffer per token,
//! so these tests cover the three shapes it relies on: push constants per dispatch, several
//! dispatches of one pipeline with different bindings, and barrier-ordered producer/consumer
//! chains, each executed more than once.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use bytemuck::{Pod, Zeroable};
use gpu_compute::vulkan::{Binding, Context, ShaderType, command::SecondaryCommandList};

include!(concat!(env!("OUT_DIR"), "/test_shader.rs"));

const LEN: u16 = 300;
const REPLAYS: usize = 3;

/// `saxpy.tmpl.wgsl`'s push constant block.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Saxpy {
    alpha: f32,
    beta: f32,
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

fn saxpy(x: &[f32], p: Saxpy) -> Vec<f32> {
    x.iter().map(|v| p.alpha * v + p.beta).collect()
}

#[test]
fn secondary_replay_matches_expected_push_constants_and_barriers()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let kernel = ctx.kernel(&test_shader::saxpy::Params::builder().build().expand()?)?;
    let x: Vec<f32> = (0..LEN).map(f32::from).collect();
    let n = u32::from(LEN);
    let x_buf = ctx.storage_from(&x)?;
    let fan_out = [
        ctx.storage::<f32>(x.len())?,
        ctx.storage::<f32>(x.len())?,
        ctx.storage::<f32>(x.len())?,
    ];
    let chained = ctx.storage::<f32>(x.len())?;
    let fan_params = [
        Saxpy {
            alpha: 2.0,
            beta: 1.0,
        },
        Saxpy {
            alpha: -0.5,
            beta: 3.0,
        },
        Saxpy {
            alpha: 4.0,
            beta: -2.0,
        },
    ];
    let chain_params = Saxpy {
        alpha: 3.0,
        beta: -1.0,
    };

    let mut sec = SecondaryCommandList::new(&ctx)?;
    // Same pipeline three times, different bindings and push constants, no barrier in between.
    for (out, p) in fan_out.iter().zip(fan_params) {
        let binds: [&dyn Binding; 2] = [&x_buf, out];
        sec.dispatch_with_push_constants(
            &kernel,
            kernel.linear(n),
            &binds,
            bytemuck::bytes_of(&p),
        )?;
    }
    sec.barrier_compute()?;
    // Consumer of the first fan-out result.
    let binds: [&dyn Binding; 2] = [&fan_out[0], &chained];
    sec.dispatch_with_push_constants(
        &kernel,
        kernel.linear(n),
        &binds,
        bytemuck::bytes_of(&chain_params),
    )?;
    sec.end()?;
    assert_eq!(sec.recorded_dispatches(), 4);

    let want_fan: Vec<Vec<f32>> = fan_params.iter().map(|&p| saxpy(&x, p)).collect();
    let want_chain = saxpy(&want_fan[0], chain_params);
    for replay in 0..REPLAYS {
        for out in fan_out.iter().chain([&chained]) {
            out.write(&vec![f32::NAN; x.len()])?;
        }
        let mut cmd = ctx.command_list()?;
        cmd.execute_secondary(&sec)?;
        cmd.submit()?.wait()?;
        for (i, (out, want)) in fan_out.iter().zip(&want_fan).enumerate() {
            assert_eq!(
                bits(&out.read()?),
                bits(want),
                "replay {replay}: fan-out {i}"
            );
        }
        assert_eq!(
            bits(&chained.read()?),
            bits(&want_chain),
            "replay {replay}: chained"
        );
    }
    Ok(())
}

/// A long barrier-ordered ping-pong chain over a large buffer: any barrier the secondary buffer
/// drops lets a consumer read a stale or half-written producer output.
#[test]
fn secondary_replay_long_barrier_chain_is_ordered() -> Result<(), Box<dyn std::error::Error>> {
    const CHAIN_LEN: usize = 48;
    const BIG_LEN: u32 = 1 << 20;
    let ctx = Context::new()?;
    let kernel = ctx.kernel(&test_shader::saxpy::Params::builder().build().expand()?)?;
    let len = usize::try_from(BIG_LEN)?;
    let x: Vec<f32> = (0..BIG_LEN)
        .map(|i| u16::try_from(i % 97).map(f32::from))
        .collect::<Result<_, _>>()?;
    let bufs = [ctx.storage_from(&x)?, ctx.storage::<f32>(len)?];
    let step = Saxpy {
        alpha: 1.0,
        beta: 1.0,
    };

    let mut sec = SecondaryCommandList::new(&ctx)?;
    for i in 0..CHAIN_LEN {
        let (src, dst) = if i % 2 == 0 {
            (&bufs[0], &bufs[1])
        } else {
            (&bufs[1], &bufs[0])
        };
        let binds: [&dyn Binding; 2] = [src, dst];
        sec.dispatch_with_push_constants(
            &kernel,
            kernel.linear(BIG_LEN),
            &binds,
            bytemuck::bytes_of(&step),
        )?;
        sec.barrier_compute()?;
    }
    sec.end()?;

    let chain_len_f32 = f32::from(u16::try_from(CHAIN_LEN)?);
    let want: Vec<f32> = x.iter().map(|v| v + chain_len_f32).collect();
    for replay in 0..REPLAYS {
        bufs[0].write(&x)?;
        bufs[1].write(&vec![f32::NAN; len])?;
        let mut cmd = ctx.command_list()?;
        cmd.execute_secondary(&sec)?;
        cmd.submit()?.wait()?;
        // CHAIN_LEN is even, so the final write lands in `bufs[0]`.
        assert_eq!(bits(&bufs[0].read()?), bits(&want), "replay {replay}");
    }
    Ok(())
}
