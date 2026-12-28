// verification-level: V5
//! Bit-for-bit comparison of the GGUF block decoders with `ggml`.
//!
//! The expected digests were produced by compiling `ggml/src/ggml-quants.c` from
//! <https://github.com/ggml-org/llama.cpp> at `96585a55b40f7262bffabb0093e13ed3de24f4e7` unchanged and
//! hashing the output of its `dequantize_row_*` functions for the blocks [`reference_blocks`] builds.
//! Those 4096 blocks per type use every entry of every codebook, so one wrong table value changes the
//! digest. The input digests prove that both sides decoded the same bytes.

use std::fmt::Write as _;

use flm_common::{Error, Result};
use flm_quant::{GgufTranscode, dequant_gguf_tensor, repack_ternary_gguf};
use flm_safetensors::GgufTensorType as GT;
use sha2::{Digest, Sha256};

const BLOCKS: usize = 4096;
const BLOCK_ELEMS: usize = 256;
/// Smallest `f16` scale the blocks use, and how many bit patterns above it.
const MIN_SCALE_BITS: u16 = 0x2000;
const SCALE_RANGE: usize = 0x1800;

/// Where a block type stores its `f16` scales.
#[derive(Clone, Copy)]
enum Scale {
    At(usize),
    /// `Q2_K` stores a scale and a minimum.
    WithMin(usize, usize),
    /// `IQ1_M` spreads the scale over the top four bits of four 16-bit words.
    Spread(usize),
}

struct Reference {
    ggml_type: GT,
    scale: Scale,
    input_sha256: &'static str,
    output_sha256: &'static str,
}

const REFERENCES: [Reference; 10] = [
    Reference {
        ggml_type: GT::Q2K,
        scale: Scale::WithMin(80, 82),
        input_sha256: "29f8dd179a2129b82d196e543197316129e3d2699671edf93417ad73c92f6c63",
        output_sha256: "7dd885760d20f443d754fb91fb45bb15fe0a71fd6aee8f30e00c2e26bdfdd525",
    },
    Reference {
        ggml_type: GT::Iq3Xxs,
        scale: Scale::At(0),
        input_sha256: "6597a3b639da53c8342c16c336736c6fc9e3490856f465429cad9608bedff2e8",
        output_sha256: "aef088ca8c2f915058f04c2a2928ea9630e57ebaaf52cc94a073e468666e62a7",
    },
    Reference {
        ggml_type: GT::Iq3S,
        scale: Scale::At(0),
        input_sha256: "ad218e9fe09cd7c35ddc04e0cc5ad1d808408630925256c13fb27994efa827a2",
        output_sha256: "b2a35cc0655df8c89be1ae59250b328c668974bfe8151ed4ce480b1e693be2cb",
    },
    Reference {
        ggml_type: GT::Iq2Xxs,
        scale: Scale::At(0),
        input_sha256: "a10bd6d0503d5f9238acd1ef9dc1e87f0537ab951e9b21510d18bb1b1a2c2f1f",
        output_sha256: "8356180a96cc9bcec93b37956b89c1c2f149c1d159be7420cbb6085d2ed16042",
    },
    Reference {
        ggml_type: GT::Iq2Xs,
        scale: Scale::At(0),
        input_sha256: "c4d66b5f3f86dd21171d0a400ed5f2c9847b71e4a48b50e26c77d0c7bb846bb5",
        output_sha256: "6f1e4a6e5c01e9ad9461af408e155f59fa7f15fea67fb5cc749a582e96106131",
    },
    Reference {
        ggml_type: GT::Iq2S,
        scale: Scale::At(0),
        input_sha256: "902d67dbb75ae332ccde0deef154b1e1c747a4f89d39361fd997e5a6950f5ff4",
        output_sha256: "87b1b5e61534fa09ec3c4dd0c5705cfcb67219e1cb062ff9cd169a60235703a4",
    },
    Reference {
        ggml_type: GT::Iq1S,
        scale: Scale::At(0),
        input_sha256: "36210187defcf3d6b79cf54094887b399647d0d394678c4b4224cf4a2ddfaa56",
        output_sha256: "c0ead4f2290bd2ff8684586554dc4c259fed3f0ed9347eb5a0664b9be697ef4f",
    },
    Reference {
        ggml_type: GT::Iq1M,
        scale: Scale::Spread(48),
        input_sha256: "9fb637eb71b693a9bf0dececa6f778f0c89ada776296249736febe3c54a55031",
        output_sha256: "06ac39f8be0ad84313e7be26d121cba2b6fab1e640e2c0ea28e39a3cb78fe9ff",
    },
    Reference {
        ggml_type: GT::Tq1_0,
        scale: Scale::At(52),
        input_sha256: "722b55963da7238b288258d7b8b6b852fd4277d37a70edfcc2658c060d187ce6",
        output_sha256: "73073eea67e6269a528d3a86d35c361d624ac2b416fa9f7cc0260ae750a5b61c",
    },
    Reference {
        ggml_type: GT::Tq2_0,
        scale: Scale::At(64),
        input_sha256: "05ea4eabd76982bc8f629df32c0ebe66ed112362391c869a826949eb0d159f44",
        output_sha256: "f77ef03785da7f6298206a2bae734f0b2da165863975ac9828c2c47818312f19",
    },
];

fn quant_err(err: impl std::fmt::Display) -> Error {
    Error::Quant(err.to_string())
}

/// Finite `f16` scale of block `index`.
fn scale_bytes(index: usize, stride: usize) -> Result<[u8; 2]> {
    let step = u16::try_from((index * stride) % SCALE_RANGE).map_err(quant_err)?;
    Ok((MIN_SCALE_BITS + step).to_le_bytes())
}

fn put_bytes(block: &mut [u8], offset: usize, bytes: [u8; 2]) -> Result<()> {
    block
        .get_mut(offset..offset + bytes.len())
        .ok_or_else(|| Error::Quant(format!("no scale at byte {offset}")))?
        .copy_from_slice(&bytes);
    Ok(())
}

/// The same bytes the `ggml` harness decoded: multiplicative noise with finite block scales.
fn reference_blocks(ggml_type: GT, scale: Scale) -> Result<Vec<u8>> {
    let (_, _, block_bytes) = ggml_type.block_traits();
    let mut raw = Vec::with_capacity(block_bytes * BLOCKS);
    for index in 0..block_bytes * BLOCKS {
        let fast = u32::try_from(index + 1).map_err(quant_err)?;
        let slow = u32::try_from(index >> 4).map_err(quant_err)?;
        let [fast_top, ..] = fast.wrapping_mul(0x9E37_79B1).to_be_bytes();
        let [slow_top, ..] = slow.wrapping_mul(0x85EB_CA77).to_be_bytes();
        raw.push(fast_top ^ (slow_top >> 1));
    }
    for (index, block) in raw.chunks_exact_mut(block_bytes).enumerate() {
        let bytes = scale_bytes(index, 37)?;
        match scale {
            Scale::At(offset) => put_bytes(block, offset, bytes)?,
            Scale::WithMin(offset, min_offset) => {
                put_bytes(block, offset, bytes)?;
                put_bytes(block, min_offset, scale_bytes(index, 53)?)?;
            }
            Scale::Spread(offset) => {
                let [low, high] = bytes;
                let nibbles = [low & 0x0F, low >> 4, high & 0x0F, high >> 4];
                let (_, words) = block.split_at_mut(offset);
                for ([_, top], nibble) in words.as_chunks_mut::<2>().0.iter_mut().zip(nibbles) {
                    *top = (*top & 0x0F) | (nibble << 4);
                }
            }
        }
    }
    Ok(raw)
}

fn sha256_hex(bytes: &[u8]) -> Result<String> {
    let mut hex = String::new();
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").map_err(quant_err)?;
    }
    Ok(hex)
}

fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn decode(ggml_type: GT, raw: &[u8]) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; BLOCKS * BLOCK_ELEMS];
    dequant_gguf_tensor(ggml_type, raw, &mut out)?;
    Ok(out)
}

#[test]
fn decoders_match_ggml_bit_for_bit() -> Result<()> {
    for reference in &REFERENCES {
        let raw = reference_blocks(reference.ggml_type, reference.scale)?;
        assert_eq!(
            sha256_hex(&raw)?,
            reference.input_sha256,
            "{:?}: input differs from what ggml decoded",
            reference.ggml_type
        );
        let decoded = decode(reference.ggml_type, &raw)?;
        assert_eq!(
            sha256_hex(&le_bytes(&decoded))?,
            reference.output_sha256,
            "{:?}: decoded values differ from ggml",
            reference.ggml_type
        );
    }
    Ok(())
}

#[test]
fn ternary_repacks_decode_to_the_same_bits() -> Result<()> {
    for reference in &REFERENCES {
        let Some(transcode @ GgufTranscode::Repack(target)) =
            GgufTranscode::for_type(reference.ggml_type)
        else {
            continue;
        };
        let raw = reference_blocks(reference.ggml_type, reference.scale)?;
        let (packed_type, packed) = repack_ternary_gguf(reference.ggml_type, &raw)?;
        assert_eq!(packed_type, target);
        assert_eq!(
            packed.len(),
            transcode.resident_bytes(BLOCKS * BLOCK_ELEMS)?,
            "{:?}: admitted size differs from the allocation",
            reference.ggml_type
        );
        assert_eq!(
            sha256_hex(&le_bytes(&decode(packed_type, &packed)?))?,
            reference.output_sha256,
            "{:?}: repacking to {packed_type:?} changed a weight",
            reference.ggml_type
        );
    }
    Ok(())
}
