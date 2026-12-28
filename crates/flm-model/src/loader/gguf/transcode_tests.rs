//! Tests of the block types that are transcoded at load, and of the order of loader diagnostics.

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::sampling::f64_to_f32_lossy;
use flm_quant::{GgufTranscode, dequant_gguf_tensor};
use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, build_gguf_v3_bytes};

use super::{admission::TranscodePlan, *};

const TENSOR: &str = "blk.0.ffn_up.weight";
const IN_FEATURES: usize = 512;
const OUT_FEATURES: usize = 12;

/// Every type that has a decoder but no kernel, with the byte offset of its `f16` block scale.
///
/// `IQ1_M` has no scale field of its own (`None`), see [`noise_blocks`].
const TRANSCODED: [(GT, Option<usize>); 9] = [
    (GT::Iq1S, Some(0)),
    (GT::Iq1M, None),
    (GT::Iq2Xxs, Some(0)),
    (GT::Iq2Xs, Some(0)),
    (GT::Iq2S, Some(0)),
    (GT::Iq3Xxs, Some(0)),
    (GT::Iq3S, Some(0)),
    (GT::Tq1_0, Some(flm_quant::TQ1_0_SCALE_OFFSET)),
    (GT::Tq2_0, Some(flm_quant::TQ2_0_SCALE_OFFSET)),
];

/// Uniform sample from `0.0..1.0`.
pub(super) fn unit_f32(rng: &mut impl Rand) -> f32 {
    f64_to_f32_lossy(rng.next_float(), 0.0)
}

/// Random codes with block scales near 0.01, as in a real checkpoint.
fn noise_blocks(ggml_type: GT, scale_offset: Option<usize>) -> Vec<u8> {
    seeded_blocks(ggml_type, scale_offset, 0x51, IN_FEATURES * OUT_FEATURES)
}

/// Random blocks of a type in [`TRANSCODED`] holding `weights` weights.
pub(super) fn noise_blocks_for(ggml_type: GT, seed: u64, weights: usize) -> Vec<u8> {
    let (_, scale_offset) = TRANSCODED
        .into_iter()
        .find(|(candidate, _)| *candidate == ggml_type)
        .expect("a transcoded type");
    seeded_blocks(ggml_type, scale_offset, seed, weights)
}

fn seeded_blocks(ggml_type: GT, scale_offset: Option<usize>, seed: u64, weights: usize) -> Vec<u8> {
    const IQ1_M_SCALE_WORDS: usize = 48;
    let (elems, _, bytes) = ggml_type.block_traits();
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let len = weights.div_euclid(elems) * bytes;
    let mut raw: Vec<u8> = std::iter::repeat_with(|| rng.next().to_le_bytes()[0])
        .take(len)
        .collect();
    for (index, block) in raw.chunks_exact_mut(bytes).enumerate() {
        let scale = 0x2100_u16 + u16::try_from((index * 7) % 0x400).expect("below 0x400");
        if let Some(offset) = scale_offset {
            block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
        } else {
            for word in 0..4 {
                let nibble = u8::try_from((scale >> (4 * word)) & 0xF).expect("four bits");
                let high = &mut block[IQ1_M_SCALE_WORDS + 2 * word + 1];
                *high = (*high & 0x0F) | (nibble << 4);
            }
        }
    }
    raw
}

fn single_tensor_store(ggml_type: GT, raw: &[u8]) -> Result<Arc<Store>> {
    let dims = [IN_FEATURES, OUT_FEATURES].map(|d| u64::try_from(d).expect("fits u64"));
    let bytes = build_gguf_v3_bytes(
        &[(META_ARCH, MV::String("qwen3".to_owned()))],
        &[(TENSOR, dims.as_slice(), ggml_type, raw)],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    Ok(Arc::new(Store::from_vec(bytes)?))
}

fn reference_product(weights: &[f32], x: &[f32]) -> Vec<f32> {
    weights
        .as_chunks::<IN_FEATURES>()
        .0
        .iter()
        .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
        .collect()
}

fn input() -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(0x52);
    std::iter::repeat_with(|| unit_f32(&mut rng) - 0.5)
        .take(IN_FEATURES)
        .collect()
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn transcoded_weights_equal_the_decoded_blocks() -> Result<()> {
    let x = input();
    for (ggml_type, scale_offset) in TRANSCODED {
        let raw = noise_blocks(ggml_type, scale_offset);
        let mut decoded = vec![0.0_f32; IN_FEATURES * OUT_FEATURES];
        dequant_gguf_tensor(ggml_type, &raw, &mut decoded)?;
        let largest = decoded.iter().map(|v| v.abs()).fold(0.0, f32::max);

        let store = single_tensor_store(ggml_type, &raw)?;
        let lin = load_quant_lin(&store, TENSOR, (IN_FEATURES, OUT_FEATURES), None, None)?;
        let tile = lin
            .repacked_tile_4x8()
            .ok_or_else(|| Error::Tensor(format!("{ggml_type:?}: no tile")))?;
        let mut row = vec![0.0_f32; IN_FEATURES];
        for (index, expected) in decoded.as_chunks::<IN_FEATURES>().0.iter().enumerate() {
            tile.dequant_row(index, &mut row)?;
            let error = max_difference(&row, expected);
            assert!(
                error <= 4.0 * f32::EPSILON * largest,
                "{ggml_type:?} row {index}: off by {error} at magnitude {largest}"
            );
        }

        let mut y = vec![0.0_f32; OUT_FEATURES];
        lin.forward(&x, &mut y);
        let error = max_difference(&y, &reference_product(&decoded, &x));
        assert!(error < 2e-3, "{ggml_type:?}: product off by {error}");
    }
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn transcoded_and_q2_k_products_match_on_the_gpu() -> Result<()> {
    const Q2_K_SCALE_OFFSET: usize = 80;
    let device: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(context) => Arc::new(context),
        Err(err) => {
            tracing::warn!(error = %err, "skipping: no Vulkan device");
            return Ok(());
        }
    };
    let registry = flm_ops::KernelRegistry::new(Arc::clone(&device))?;
    let x = input();
    for (ggml_type, scale_offset) in TRANSCODED
        .into_iter()
        .chain([(GT::Q2K, Some(Q2_K_SCALE_OFFSET))])
    {
        let mut raw = noise_blocks(ggml_type, scale_offset);
        if ggml_type == GT::Q2K {
            let (_, _, bytes) = ggml_type.block_traits();
            for block in raw.chunks_exact_mut(bytes) {
                block[Q2_K_SCALE_OFFSET + 2..].copy_from_slice(&0x2100_u16.to_le_bytes());
            }
        }
        let mut decoded = vec![0.0_f32; IN_FEATURES * OUT_FEATURES];
        dequant_gguf_tensor(ggml_type, &raw, &mut decoded)?;
        let store = single_tensor_store(ggml_type, &raw)?;
        let lin = load_quant_lin(
            &store,
            TENSOR,
            (IN_FEATURES, OUT_FEATURES),
            Some(&device),
            None,
        )?;
        let mut y = vec![0.0_f32; OUT_FEATURES];
        let plan = lin.forward_gpu(&registry, &x, 1, &mut y)?;
        let error = max_difference(&y, &reference_product(&decoded, &x));
        assert!(
            error < 2e-3,
            "{ggml_type:?}: GPU product off by {error} ({plan:?})"
        );
    }
    Ok(())
}

#[test]
fn admission_charges_what_transcoding_allocates() -> Result<()> {
    for (ggml_type, scale_offset) in TRANSCODED {
        let raw = noise_blocks(ggml_type, scale_offset);
        let store = single_tensor_store(ggml_type, &raw)?;
        let transcode = GgufTranscode::for_type(ggml_type)
            .ok_or_else(|| Error::Tensor(format!("{ggml_type:?}: no transcode")))?;
        let lin = load_quant_lin(&store, TENSOR, (IN_FEATURES, OUT_FEATURES), None, None)?;
        let allocated = match lin.repacked_tile_4x8() {
            Some(RepackedTiles::Affine8(mat)) => {
                size_of_val(mat.w_q.as_slice())
                    + size_of_val(mat.scales.as_slice())
                    + size_of_val(mat.biases.as_slice())
                    + size_of_val(mat.scales_f16.as_slice())
                    + size_of_val(mat.biases_f16.as_slice())
            }
            Some(tile) => tile.host_heap_bytes(),
            None => return Err(Error::Tensor(format!("{ggml_type:?}: no tile"))),
        };
        assert_eq!(
            transcode.resident_bytes(IN_FEATURES * OUT_FEATURES)?,
            allocated,
            "{ggml_type:?}"
        );

        let plan = TranscodePlan::for_store(&store, ActiveLayerMask::All)?;
        let needed = u64::try_from(allocated).map_err(terr)?;
        plan.admit_heap(needed)?;
        assert!(
            matches!(
                plan.admit_heap(needed - 1),
                Err(Error::FeasibilityFloorExceeded { required_bytes, .. }) if required_bytes == needed
            ),
            "{ggml_type:?}: a heap one byte too small must be refused"
        );
    }
    Ok(())
}

#[test]
fn unknown_architecture_is_reported_before_unsupported_block_types() -> Result<()> {
    let payload = vec![0_u8; 8 * size_of::<f64>()];
    let store = |arch: &str| {
        Store::from_vec(build_gguf_v3_bytes(
            &[(META_ARCH, MV::String(arch.to_owned()))],
            &[(TENSOR, &[8], GT::F64, &payload)],
            GGUF_DEFAULT_ALIGNMENT,
        )?)
    };
    let error = |arch: &str| -> Result<String> {
        match resolve_spec(&store(arch)?, None) {
            Ok(_) => Err(Error::Config(format!("{arch} must not resolve"))),
            Err(err) => Ok(err.to_string()),
        }
    };
    let unknown = error("not-an-architecture")?;
    assert!(unknown.contains("not-an-architecture"), "{unknown}");
    assert!(!unknown.contains(ERR_UNSUPPORTED_BLOCK), "{unknown}");
    let known = error("qwen3")?;
    assert!(known.contains(ERR_UNSUPPORTED_BLOCK), "{known}");
    Ok(())
}
