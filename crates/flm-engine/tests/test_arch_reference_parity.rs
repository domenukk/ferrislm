// verification-level: V5
//! Logit parity of whole architectures against reference implementations.
//!
//! `fixtures/arch_reference/generate.py` runs the original `PyTorch` `modeling_*.py` on a tiny seeded
//! config and stores tensor shapes plus per-position logits. `Dory 2.0` has no public modeling code;
//! its fixture comes from `llama.cpp` through `generate_dory2.py`. Weights are a pure function of
//! tensor name and element index, so these tests rebuild the same checkpoint, load it through the
//! production loader and compare engine logits on every available device.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, io::Write, path::Path, sync::Arc};

use flm_common::{Error, Result};
use flm_engine::{SamplingOptions, SessionState, decode::decode_step, prefill};
use flm_model::{loader::load_model_from_dir, model::Model};
use flm_ops::CpuDevice;
use flm_quant::q8_act::with_exact_f32_activations;
use flm_testkit::gpu::{serial_guard, skip_without_vulkan};
use gpu_compute::ComputeDevice;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SPLITMIX_MUL_A: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX_MUL_B: u64 = 0x94d0_49bb_1331_11eb;
/// Hash bits dropped to keep a 4-bit level.
const LEVEL_SHIFT: u32 = 60;
const MAX_LEVEL: u8 = 15;
/// Quantization group of the loader; each one holds both extreme levels, so 4 bits are exact.
const GROUP_SIZE: usize = 64;
const F32_BYTES: usize = size_of::<f32>();
/// Relative L2 error allowed between engine and reference logits at each position.
const MAX_REL_L2: f32 = 2e-5;
/// Same bound after a prefill of more than 8 tokens through the batched GPU graph, whose integer
/// matrix products round activations to 8 bits by design (a plain `Llama` is off by 7e-3).
const MAX_REL_L2_BATCHED_GPU_PREFILL: f32 = 1e-2;
/// Bound against `llama.cpp`, which is itself up to 9e-4 away from a double-precision evaluation of
/// the same graph.
const MAX_REL_L2_LLAMA_CPP: f32 = 2e-3;
const CPU: &str = "cpu";
/// Prompt split points: prefill the head, then decode the rest token by token.
const PREFILL_LENS: [usize; 3] = [1, 5, 12];

#[derive(Debug, Deserialize)]
struct Fixture {
    config: serde_json::Value,
    prompt: Vec<u32>,
    tensors: BTreeMap<String, Vec<usize>>,
    logits: Vec<Vec<f32>>,
}

#[derive(Debug, Serialize)]
struct TensorHeader<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

fn config_err(err: impl std::fmt::Display) -> Error {
    Error::Config(err.to_string())
}

fn parse<T: DeserializeOwned>(json: &str) -> Result<T> {
    serde_json::from_str(json).map_err(config_err)
}

/// Mirror of `fill` in `generate.py`.
fn fill(name: &str, len: usize) -> Vec<f32> {
    let seed = name.bytes().fold(FNV_OFFSET, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
    });
    let offset = if name.contains("norm") { 1.0 } else { 0.0 };
    let mut state = seed;
    (0..len)
        .map(|index| {
            state = state.wrapping_add(SPLITMIX_GAMMA);
            let z = (state ^ (state >> 30)).wrapping_mul(SPLITMIX_MUL_A);
            let z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL_B);
            let [hashed, ..] = ((z ^ (z >> 31)) >> LEVEL_SHIFT).to_le_bytes();
            let level = match index % GROUP_SIZE {
                0 => 0,
                1 => MAX_LEVEL,
                _ => hashed,
            };
            f32::from(level) / 32.0 - 0.25 + offset
        })
        .collect()
}

fn write_checkpoint(fixture: &Fixture, dir: &Path) -> Result<()> {
    let mut header = BTreeMap::new();
    let mut data = Vec::new();
    for (name, shape) in &fixture.tensors {
        let start = data.len();
        for v in fill(name, shape.iter().product()) {
            data.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!((data.len() - start) % F32_BYTES, 0);
        header.insert(
            name.as_str(),
            TensorHeader {
                dtype: "F32",
                shape,
                data_offsets: [start, data.len()],
            },
        );
    }
    let header = serde_json::to_vec(&header).map_err(config_err)?;
    let header_len = u64::try_from(header.len()).map_err(config_err)?;
    let mut file = header_len.to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), file)?;
    std::fs::write(dir.join("config.json"), fixture.config.to_string())?;
    Ok(())
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let diff: f32 = got.iter().zip(want).map(|(g, w)| (g - w).powi(2)).sum();
    let norm: f32 = want.iter().map(|w| w.powi(2)).sum();
    (diff / norm).sqrt()
}

/// Prefill `split` tokens, decode the rest with teacher forcing, and return the worst error.
fn worst_error(model: &Model, fixture: &Fixture, split: usize) -> Result<f32> {
    let mut state = SessionState::for_model(model);
    state.set_sampling_options(SamplingOptions::greedy());
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    let (head, tail) = fixture.prompt.split_at(split);
    prefill(model, head, &mut state, None, &mut logits)?;
    let mut references = fixture.logits.iter().skip(head.len().saturating_sub(1));
    let mut next = || {
        references
            .next()
            .ok_or_else(|| Error::Config("fixture lacks reference logits".to_owned()))
    };
    let mut worst = rel_l2(&logits, next()?);
    for &token in tail {
        state.set_cpu_logits_required(true);
        decode_step(model, token, &mut state, &mut logits)?;
        worst = worst.max(rel_l2(&logits, next()?));
    }
    Ok(worst)
}

fn devices() -> Vec<(&'static str, Arc<dyn ComputeDevice>)> {
    let mut found: Vec<(&'static str, Arc<dyn ComputeDevice>)> =
        vec![(CPU, Arc::new(CpuDevice::new()))];
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => found.push(("vulkan", Arc::new(ctx))),
        Err(err) => skip_without_vulkan(&err.to_string()),
    }
    found
}

fn load(fixture: &Fixture, device: Arc<dyn ComputeDevice>) -> Result<Model> {
    let dir = tempfile::tempdir()?;
    write_checkpoint(fixture, dir.path())?;
    load_model_from_dir(device, dir.path())
}

fn assert_matches_reference(fixture_json: &str) -> Result<()> {
    assert_within(fixture_json, MAX_REL_L2)
}

fn assert_within(fixture_json: &str, exact_bound: f32) -> Result<()> {
    let _gpu = serial_guard();
    let fixture: Fixture = parse(fixture_json)?;
    for (name, device) in devices() {
        let model = load(&fixture, device)?;
        for split in PREFILL_LENS {
            // The host kernels round activations to 8 bits by default; compare the exact path.
            let worst = with_exact_f32_activations(|| worst_error(&model, &fixture, split))?;
            let bound = if name == CPU || model.requires_per_token_gpu_prefill() {
                exact_bound
            } else {
                MAX_REL_L2_BATCHED_GPU_PREFILL
            };
            writeln!(
                std::io::stderr(),
                "{name}: prefill {split}: worst relative L2 {worst:e}"
            )?;
            assert!(worst < bound, "{name}, prefill {split}: {worst} >= {bound}");
        }
    }
    Ok(())
}

#[test]
fn nanbeige_matches_reference() -> Result<()> {
    assert_matches_reference(include_str!("fixtures/arch_reference/nanbeige.json"))
}

#[test]
fn nanbeige_without_norm_between_loops_matches_reference() -> Result<()> {
    assert_matches_reference(include_str!(
        "fixtures/arch_reference/nanbeige_skip_norm.json"
    ))
}

#[test]
fn muse_glimmer_matches_reference() -> Result<()> {
    assert_matches_reference(include_str!("fixtures/arch_reference/muse_glimmer.json"))
}

#[test]
fn nanbeige_single_pass_matches_reference() -> Result<()> {
    assert_matches_reference(include_str!(
        "fixtures/arch_reference/nanbeige_single_pass.json"
    ))
}

#[test]
fn nemotron_h_matches_reference() -> Result<()> {
    assert_matches_reference(include_str!("fixtures/arch_reference/nemotron_h.json"))
}

#[test]
fn dory2_matches_reference() -> Result<()> {
    assert_within(
        include_str!("fixtures/arch_reference/dory2.json"),
        MAX_REL_L2_LLAMA_CPP,
    )
}
